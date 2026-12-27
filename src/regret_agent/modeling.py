"""Propose, check, execute and critique simulation programs."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import prompts, runner
from .config import Budget
from .llm import LLM, BudgetExceeded, LLMError, explain, parse_json
from .log import Log
from .sandbox import MODEL_IMPORTS, CodeRejected, SandboxError, check_code, run_python
from .schemas import (
    Critique,
    Evidence,
    EvidenceRegistry,
    Hypothesis,
    ModelProposal,
    ModelRevision,
    ModelSpec,
    Parameter,
    SimulationResult,
)

SCALES = [m * 10.0**k for m in (1, 12, 1 / 12) for k in (-9, -6, -3, -2, 0, 2, 3, 6, 9)]


class ModelFailed(Exception):
    pass


@dataclass
class Attempt:
    version: int
    proposal: ModelProposal
    result: SimulationResult
    folder: Path
    critique: Critique | None = None
    answers: dict[str, int] = field(default_factory=dict)  # parameter -> index of the answer the person chose


# --- Static validation ------------------------------------------------------


def _supports(param: Parameter, value: float) -> bool:
    """Is a cited number consistent with the parameter's distribution, up to unit scaling?"""
    d = param.distribution
    if d.family == "bernoulli":
        d_values = (d.args["prob"], d.args["prob"])
    else:
        d_values = tuple(runner.from_uniform(d.model_dump(), np.array([0.01, 0.99])))
    low, high = min(d_values), max(d_values)
    slack = 0.02 * max(abs(low), abs(high))
    return any(low - slack <= value * s <= high + slack for s in SCALES) if value else low <= 0 <= high


def validate_proposal(proposal: ModelProposal, hypothesis: Hypothesis, registry: EvidenceRegistry) -> list[str]:
    spec, evidence = proposal.spec, registry.verified()
    problems = []
    if sum(p.ask is not None for p in spec.parameters) > prompts.MAX_QUESTIONS:
        problems.append(f"at most {prompts.MAX_QUESTIONS} parameters may have 'ask'; keep those that matter most")
    if len(spec.parameters) > prompts.MAX_PARAMETERS:
        problems.append(
            f"{len(spec.parameters)} parameters, at most {prompts.MAX_PARAMETERS} allowed; merge or drop the assumptions "
            "that matter least"
        )
    for p in spec.parameters:
        cited = [evidence.get(e) for e in p.evidence_ids]
        for e, item in zip(p.evidence_ids, cited, strict=True):
            if item is None:
                problems.append(f"{p.name}: evidence '{e}' does not exist or was rejected")
        cited = [c for c in cited if c]
        if p.kind == "evidence":
            values = [c.value for c in cited if c.kind == "scalar"]
            if not values:
                problems.append(f"{p.name}: kind 'evidence' needs a verified scalar; fit datasets in estimate()")
            elif not any(_supports(p, v) for v in values):
                problems.append(
                    f"{p.name}: no cited value {values} lies within its distribution; call it an assumption"
                )
        if p.kind == "estimated":
            if not any(c.kind == "dataset" and c.id in spec.datasets for c in cited):
                problems.append(f"{p.name}: kind 'estimated' must cite a dataset that is listed in spec.datasets")
        if p.kind == "assumption" and p.distribution.family == "fixed":
            problems.append(f"{p.name}: an assumption cannot be fixed; give it a range")
        if p.ask:
            grid = runner.from_uniform(p.distribution.model_dump(), np.linspace(0.0005, 0.9995, 1000))
            shares = np.bincount(np.searchsorted(p.ask.cuts, grid, side="right"), minlength=len(p.ask.choices)) / 1000
            if shares.min() < 0.03:
                problems.append(f"{p.name}: every answer in 'ask' must cover at least 3% of the range; got {shares}")
        if p.kind in ("assumption", "personal") and p.uncertainty != "epistemic":
            problems.append(f"{p.name}: kind '{p.kind}' must be epistemic; draw random shocks in simulate()")
    wanted, got = {i.name for i in hypothesis.personal_inputs}, {
        p.name for p in spec.parameters if p.kind == "personal"
    }  # fmt: skip
    problems += [f"personal input {n} is missing from the parameters" for n in sorted(wanted - got)]
    problems += [f"{n} is marked personal but is not a personal input of the hypothesis" for n in sorted(got - wanted)]
    problems += [
        f"dataset '{d}' does not exist or was rejected"
        for d in spec.datasets
        if d not in evidence or evidence[d].kind != "dataset"
    ]
    known = {p.name for p in spec.parameters} | set(spec.metrics) | {"outcome", "condition"} | set(spec.datasets)
    known |= {x.name for x in (*hypothesis.tracks, *hypothesis.events)}
    if "timeline" in spec.datasets or "timeline" in evidence:
        problems.append("'timeline' is reserved for the simulated times and cannot name a dataset")
    known |= {v.name for v in hypothesis.variables} | set(hypothesis.counterfactual.settings)
    for edge in spec.dependencies:
        problems += [f"dependency names unknown quantity '{x}'" for x in (edge.cause, edge.effect) if x not in known]
    scenarios = {s.name for s in hypothesis.scenarios}
    problems += [f"check refers to unknown scenario {c.scenario}" for c in spec.checks if c.scenario not in scenarios]
    needed = {"simulate"} | ({"estimate"} if any(p.kind == "estimated" for p in spec.parameters) else set())
    try:
        check_code(proposal.code, MODEL_IMPORTS, needed, literals=True)
    except CodeRejected as exc:
        problems.append(f"code: {exc}")
    return problems


# --- Execution --------------------------------------------------------------


def build_job(proposal: ModelProposal, hypothesis: Hypothesis, registry: EvidenceRegistry, budget: Budget) -> dict:
    spec, evidence = proposal.spec, registry.verified()
    supplied = {i.name: i.value for i in hypothesis.personal_inputs if i.value is not None}
    parameters = []
    for p in spec.parameters:
        dist = p.distribution.model_dump() if p.distribution else None
        if p.name in supplied:
            dist = {"family": "fixed", "args": {"value": supplied[p.name]}}
        parameters.append({"name": p.name, "kind": p.kind, "uncertainty": p.uncertainty, "distribution": dist,
                           "ask": p.ask.cuts if p.ask else None})  # fmt: skip
    return {
        "model": "model.py",
        "data": {d: evidence[d].path for d in spec.datasets},
        "parameters": parameters,
        "correlations": [
            c.model_dump(exclude={"rationale"})
            for c in spec.correlations
            if c.a not in supplied and c.b not in supplied
        ],
        "scenarios": {s.name: s.settings for s in hypothesis.scenarios},
        "primary": hypothesis.counterfactual.name,
        "timeline": hypothesis.timeline.points if hypothesis.timeline else [],
        "tracks": [t.name for t in hypothesis.tracks],
        "events": [e.name for e in hypothesis.events],
        "metrics": list(spec.metrics),
        "checks": [c.model_dump(exclude={"basis"}) for c in spec.checks],
        "seed": budget.seed,
        "n": budget.simulations,
        "outer": budget.outer,
        "inner": budget.inner,
        "sweep": budget.sweep,
        "keep": 5000,
        "keep_lives": 1000,
    }


def renew(job: dict, folder: Path, budget: Budget) -> None:
    """Use the present runner on a saved model: an older one may know nothing of facts, and draws rougher ranges."""
    job["outer"], job["inner"] = budget.outer, budget.inner
    shutil.copy(runner.__file__, folder / "runner.py")


def execute(folder: Path, budget: Budget, out: str = "result.json") -> SimulationResult:
    run_python("runner.py", ["job.json", out], folder, timeout=budget.simulation_seconds, unsafe=budget.unsafe)
    return SimulationResult.model_validate_json((folder / out).read_text())


def materialise(proposal: ModelProposal, job: dict, root: Path, folder: Path) -> None:
    """Write a self-contained folder that can be re-run without the engine."""
    (folder / "data").mkdir(parents=True, exist_ok=True)
    (folder / "model.py").write_text(proposal.code)
    shutil.copy(runner.__file__, folder / "runner.py")
    (folder / "spec.json").write_text(proposal.spec.model_dump_json(indent=1))
    (folder / "job.json").write_text(json.dumps(job, indent=1))
    (folder / "changes.json").write_text(json.dumps(proposal.changes, indent=1))
    for path in job["data"].values():
        shutil.copy(root / path, folder / path)


def narrow(job: dict, answers: dict[str, int]) -> None:
    """Cut the parameters the person answered about to the range their answer stands for."""
    for p in job["parameters"]:
        if p["name"] in answers:
            cuts, k = [None, *p["ask"], None], answers[p["name"]]
            p["distribution"]["within"], p["ask"] = [cuts[k], cuts[k + 1]], None


def compare_with(job: dict, hypothesis: Hypothesis) -> None:
    """Have the simulation keep the lives that went like the person's real one."""
    if not hypothesis.facts:
        return
    end = hypothesis.timeline.end
    job["facts"] = {
        "scenario": hypothesis.lived,
        "now": min(hypothesis.as_of_year or end, end),
        "facts": [f.model_dump(exclude={"stated_as"}) for f in hypothesis.facts],
    }


def open_questions(attempt: Attempt, least: float) -> list[Parameter]:
    """Questions whose answer would move the probability by at least `least`, most important first."""
    swing = {
        a.parameter: max(c.probability for c in a.choices) - min(c.probability for c in a.choices)
        for a in attempt.result.answers
    }
    asked = [p for p in attempt.proposal.spec.parameters if swing.get(p.name, 0) >= least]
    return sorted(asked, key=lambda p: -swing[p.name])


def load_attempts(root: Path) -> list[Attempt]:
    """Every finished model version of a saved experiment."""
    attempts = []
    for home in sorted((root / "model").glob("v*"), key=lambda p: int(p.name[1:])):
        if not (home / "result.json").exists():
            continue
        spec, critique = json.loads((home / "spec.json").read_text()), home / "critique.json"
        proposal = {"spec": spec, "code": (home / "model.py").read_text(), "changes": _changes(root, home, spec)}
        attempts.append(
            Attempt(
                int(home.name[1:]),
                ModelProposal.model_validate(proposal),
                SimulationResult.model_validate_json((home / "result.json").read_text()),
                home,
                Critique.model_validate_json(critique.read_text()) if critique.exists() else None,
            )
        )
    return attempts


def _changes(root: Path, home: Path, spec: dict) -> list[str]:
    if (home / "changes.json").exists():
        return json.loads((home / "changes.json").read_text())
    for path in (root / "llm_calls").glob("*-model.json"):  # experiments from before changes.json existed
        try:
            reply = ModelProposal.model_validate(parse_json(json.loads(path.read_text())["response"]))
        except ValueError:
            continue
        if reply.spec.model_dump(mode="json") == ModelSpec.model_validate(spec).model_dump(mode="json"):
            return reply.changes
    return []


# --- LLM steps --------------------------------------------------------------


def describe_evidence(registry: EvidenceRegistry) -> str:
    def line(e: Evidence) -> str:
        where = f"{e.geography}; source: {e.source.title[:90]} <{e.source.url}>"
        if e.kind == "scalar":
            return f"- {e.id} (scalar): {e.description} = {e.value:g} {e.unit}; {e.period}; {where}"
        return (
            f"- {e.id} (dataset, {e.rows} rows): {e.description}; {where}\n  columns: {json.dumps(e.columns)}; "
            f"time column: {e.time_column}\n  summary: {json.dumps(e.summary)}"
        )

    found = "\n".join(line(e) for e in registry.verified().values()) or "(no verified evidence)"
    tasks = "\n".join(
        f"- {o.task.id} [{o.task.priority}, {o.status}]: {o.summary} Gaps: {'; '.join(o.gaps) or 'none'}"
        for o in registry.outcomes
    )
    return f"Verified evidence:\n{found}\n\nResearch outcomes:\n{tasks}"


def blind(result: SimulationResult) -> str:
    """Diagnostics for the critic, without any probability level."""
    last = len(result.timeline) - 1
    moments = sorted({0, last // 2, last}) if result.timeline else []
    return json.dumps(
        {
            "metrics": {s: {k: v.model_dump() for k, v in r.metrics.items()} for s, r in result.scenarios.items()},
            "tracks_at_start_middle_end": {
                s: {
                    t: {result.timeline[k]: [round(q[x][k], 4) for x in ("q05", "q50", "q95")] for k in moments}
                    for t, q in r.tracks.items()
                }
                for s, r in result.scenarios.items()
            },
            "events_almost_certain_or_impossible": {
                s: [e for e, v in r.events.items() if not 0.01 < v.probability < 0.99]
                for s, r in result.scenarios.items()
            },
            "condition_rate": {s: r.condition_rate for s, r in result.scenarios.items()},
            "outcome_is_almost_certain_or_impossible": {
                s: not 0.02 < r.probability < 0.98 for s, r in result.scenarios.items()
            },
            "effect_of_each_parameter_10th_to_90th_percentile": [
                {"parameter": s.parameter, "kind": s.kind, "probability_change": round(s.p_at_high - s.p_at_low, 3)}
                for s in result.sensitivity
            ],
            "width_of_90pct_range_of_probability": {
                "all_unknowns": round(result.probability_interval_all.width, 3),
                "personal_inputs_held": round(result.probability_interval_world.width, 3),
            },
            "effect_of_each_personal_answer": [
                {"parameter": a.parameter, "change_from_first": [
                    round(c.probability - a.choices[0].probability, 3) for c in a.choices]}
                for a in result.answers
            ],
            "failed_plausibility_checks": result.failed_checks,
            "declared_but_unused_parameters": result.unused_parameters,
        }
    )


def propose(hypothesis: Hypothesis, registry: EvidenceRegistry, llm: LLM, root: Path, budget: Budget, log: Log,
            version: int, previous: Attempt | None) -> Attempt:  # fmt: skip
    """Ask for a model and repair it until it passes validation and runs."""
    base = f"Hypothesis:\n{json.dumps(hypothesis.without_facts())}\n\n{describe_evidence(registry)}"
    if previous:
        base += (
            f"\n\nDiagnostics of version {previous.version}:\n{blind(previous.result)}\n\nReview:\n{previous.critique.model_dump_json()}\n\n"
            "Revise the model to resolve the review. Do not widen a plausibility check merely to make it pass. "
            "Also correct anything that breaks the rules you were given."
        )
    reserve = int(budget.tokens * budget.review_token_share) if previous else 0
    proposal, problem, changes = previous.proposal if previous else None, "", []
    for attempt in range(budget.model_repairs + 1):
        if proposal is None:
            proposal = llm.complete("model", prompts.MODEL, base, ModelProposal)
            problems = validate_proposal(proposal, hypothesis, registry)
        else:
            rejected = f"\n\nThe current model was rejected:\n{problem}\n\nFix this." if problem else ""
            prompt = (
                f"{base}\n\nCurrent spec:\n{proposal.spec.model_dump_json()}\n\nCurrent code:\n{proposal.code}{rejected}"
            )
            revision = llm.complete("revise", prompts.REVISE, prompt, ModelRevision, reserve)
            try:
                proposal = revision.apply(proposal)
                changes += proposal.changes
                proposal.changes = list(changes)
                problems = validate_proposal(proposal, hypothesis, registry)
            except ValueError as exc:
                problems = [f"the revision could not be applied, so nothing changed:\n{explain(exc)}"]
        if not problems:
            folder = root / "model" / f"v{version}"
            materialise(proposal, build_job(proposal, hypothesis, registry, budget), root, folder)
            try:
                result = execute(folder, budget)
                log.event("model_ran", version=version, failed_checks=len(result.failed_checks))
                return Attempt(version, proposal, result, folder)
            except SandboxError as exc:
                problems = [f"the program failed when run:\n{exc}"]
        problem = "\n".join(f"- {p}" for p in problems)
        log.event("model_rejected", version=version, attempt=attempt, problems=problem[-600:])
    raise ModelFailed(problem)


def review(hypothesis: Hypothesis, registry: EvidenceRegistry, attempt: Attempt, llm: LLM, more_research: bool,
           history: list[Attempt]) -> Critique:  # fmt: skip
    past = "\n".join(f"v{a.version}: {a.critique.model_dump_json()}" for a in history if a.critique) or "none"
    note = "" if more_research else "\nNo research budget is left, so do not request follow-up research."
    prompt = (
        f"Hypothesis:\n{json.dumps(hypothesis.without_facts())}\n\n{describe_evidence(registry)}\n\n"
        f"Model, version {attempt.version}:\n{attempt.proposal.spec.model_dump_json()}\n\nCode:\n{attempt.proposal.code}\n\n"
        f"Diagnostics:\n{blind(attempt.result)}\n\nEarlier reviews:\n{past}{note}"
    )
    return llm.complete("critic", prompts.CRITIC, prompt, Critique)


__all__ = ["Attempt", "BudgetExceeded", "LLMError", "ModelFailed", "execute", "propose", "review", "validate_proposal"]
