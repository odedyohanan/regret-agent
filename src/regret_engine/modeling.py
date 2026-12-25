"""Propose, check, execute and critique simulation programs."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import prompts, runner
from .config import Budget
from .llm import LLM, BudgetExceeded, LLMError
from .log import Log
from .sandbox import MODEL_IMPORTS, CodeRejected, SandboxError, check_code, run_python
from .schemas import (
    Critique,
    Evidence,
    EvidenceRegistry,
    Hypothesis,
    ModelProposal,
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
        parameters.append({"name": p.name, "kind": p.kind, "uncertainty": p.uncertainty, "distribution": dist})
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
        "metrics": list(spec.metrics),
        "checks": [c.model_dump(exclude={"basis"}) for c in spec.checks],
        "seed": budget.seed,
        "n": budget.simulations,
        "outer": budget.outer,
        "inner": budget.inner,
        "keep": 5000,
    }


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
    for path in job["data"].values():
        shutil.copy(root / path, folder / path)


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
    return json.dumps(
        {
            "metrics": {s: {k: v.model_dump() for k, v in r.metrics.items()} for s, r in result.scenarios.items()},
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
            "failed_plausibility_checks": result.failed_checks,
            "declared_but_unused_parameters": result.unused_parameters,
        }
    )


def propose(hypothesis: Hypothesis, registry: EvidenceRegistry, llm: LLM, root: Path, budget: Budget, log: Log,
            version: int, previous: Attempt | None) -> Attempt:  # fmt: skip
    """Ask for a model and repair it until it passes validation and runs."""
    base = f"Hypothesis:\n{hypothesis.model_dump_json()}\n\n{describe_evidence(registry)}"
    if previous:
        base += (
            f"\n\nCurrent model, version {previous.version}:\n{previous.proposal.model_dump_json()}\n\n"
            f"Diagnostics:\n{blind(previous.result)}\n\nReview:\n{previous.critique.model_dump_json()}\n\n"
            "Revise the model to resolve the review. Return the complete spec and code, and list the changes. Do not "
            "widen a plausibility check merely to make it pass."
        )
    prompt, problem = base, ""
    for attempt in range(budget.model_repairs + 1):
        proposal = llm.complete("model", prompts.MODEL, prompt, ModelProposal)
        problems = validate_proposal(proposal, hypothesis, registry)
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
        prompt = (
            f"{base}\n\nYour last proposal was:\n{proposal.model_dump_json()}\n\nIt was rejected:\n{problem}\n\n"
            "Return a complete corrected proposal."
        )
    raise ModelFailed(problem)


def review(hypothesis: Hypothesis, registry: EvidenceRegistry, attempt: Attempt, llm: LLM, more_research: bool,
           history: list[Attempt]) -> Critique:  # fmt: skip
    past = "\n".join(f"v{a.version}: {a.critique.model_dump_json()}" for a in history if a.critique) or "none"
    note = "" if more_research else "\nNo research budget is left, so do not request follow-up research."
    prompt = (
        f"Hypothesis:\n{hypothesis.model_dump_json()}\n\n{describe_evidence(registry)}\n\n"
        f"Model, version {attempt.version}:\n{attempt.proposal.spec.model_dump_json()}\n\nCode:\n{attempt.proposal.code}\n\n"
        f"Diagnostics:\n{blind(attempt.result)}\n\nEarlier reviews:\n{past}{note}"
    )
    return llm.complete("critic", prompts.CRITIC, prompt, Critique)


__all__ = ["Attempt", "BudgetExceeded", "LLMError", "ModelFailed", "execute", "propose", "review", "validate_proposal"]
