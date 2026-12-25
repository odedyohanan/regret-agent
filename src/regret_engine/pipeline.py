"""Hypothesis to report, as one sequence of plain function calls."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from datetime import date
from pathlib import Path

from pydantic import BaseModel

from . import prompts
from .config import Budget
from .llm import LLM, BudgetExceeded, LLMError, Provider
from .log import Log
from .modeling import Attempt, ModelFailed, propose, review
from .report import write_report
from .research import ResearchAgent, run_research
from .schemas import EvidenceRegistry, Hypothesis, ResearchPlan, Verdict
from .web import DocumentStore


def decimal_year(day: date) -> float:
    start = date(day.year, 1, 1)
    return day.year + (day - start).days / (date(day.year + 1, 1, 1) - start).days


def save(path: Path, value: BaseModel | dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value.model_dump_json(indent=1) if isinstance(value, BaseModel) else json.dumps(value, indent=1)
    path.write_text(text)


def frame(question: str, context: str, inputs: dict[str, float], as_of: date, llm: LLM) -> Hypothesis:
    stated = "\n".join(f"{k} = {v:g}" for k, v in inputs.items()) or "none"
    prompt = (
        f"Question: {question}\nAs-of date: {as_of.isoformat()} (decimal year {decimal_year(as_of):.2f})\n"
        f"What the user says about themselves: {context or 'nothing'}\n"
        f"Inputs supplied by name (use these exact names): {stated}"
    )
    hypothesis = llm.complete("frame", prompts.FRAME, prompt, Hypothesis)
    for item in hypothesis.personal_inputs:
        if item.name in inputs:
            item.value, item.stated_as = inputs[item.name], "supplied as a named input"
        elif item.value is not None and not (context and item.stated_as):
            item.value = item.stated_as = None  # the model may not invent personal facts
    return hypothesis


def make_plan(hypothesis: Hypothesis, llm: LLM, limit: int) -> ResearchPlan:
    public = hypothesis.model_dump(exclude={"personal_inputs": {"__all__": {"value", "stated_as"}}})
    prompt = f"Hypothesis:\n{json.dumps(public)}\n\nWrite at most {limit} research tasks, most important first."
    plan = llm.complete("plan", prompts.PLAN, prompt, ResearchPlan)
    plan.tasks = plan.tasks[:limit]
    return plan


def judge(hypothesis: Hypothesis, registry: EvidenceRegistry, final: Attempt | None, budget: Budget) -> Verdict:
    """Decide whether the result deserves a headline number. Fixed rules, no LLM."""
    if final is None:
        return Verdict(status="insufficient_evidence", reasons=["No model could be built that passed validation."])
    result, blocking = final.result, []
    critical = [o for o in registry.outcomes if o.task.priority == "critical"]
    failed = [o.task.id for o in critical if o.status == "failed"]
    if critical and len(failed) > len(critical) / 2:
        blocking.append(f"Most critical research questions found no verifiable evidence: {', '.join(failed)}.")
    if final.critique is None:
        blocking.append("The final model was never reviewed.")
    else:
        if final.critique.decision == "insufficient":
            blocking.append(f"The reviewer judged the evidence insufficient: {final.critique.main_diagnosis}")
        blocking += [f"Unresolved fatal issue: {i.problem}" for i in final.critique.issues if i.severity == "fatal"]
    if result.failed_checks:
        blocking.append(f"The model fails its own plausibility checks: {'; '.join(result.failed_checks)}.")
    world = result.probability_interval_world
    if world.width > budget.max_world_width:
        blocking.append(
            f"Even for one fixed person the probability could be anywhere from {world.low:.0%} to {world.high:.0%}."
        )
    drift = abs(result.second_seed_probability - result.scenarios[result.primary].probability)
    if drift > 0.02:
        blocking.append(f"The result has not converged: another random seed moves it by {drift:.1%}.")
    if blocking:
        return Verdict(status="insufficient_evidence", reasons=blocking)
    reasons = []
    for curve in result.personal_curves:
        low, high = min(curve.probabilities), max(curve.probabilities)
        if high - low >= budget.personal_effect:
            reasons.append(
                f"Depends on {curve.parameter}, which was not given: {low:.0%} to {high:.0%} across its range."
            )
    if result.probability_interval_all.width - world.width >= budget.personal_effect:
        reasons.append("The personal inputs that were not given jointly widen the range considerably.")
    if reasons:
        return Verdict(status="conditional_estimate", reasons=reasons)
    return Verdict(status="estimate", reasons=["All reliability rules passed."])


def run_experiment(
    question: str,
    root: Path,
    provider: Provider,
    budget: Budget,
    context: str = "",
    inputs: dict[str, float] | None = None,
    as_of: date | None = None,
    ask: Callable[[Hypothesis], None] | None = None,
    store: DocumentStore | None = None,
    quiet: bool = False,
    researcher: str = "loop",
    agent_model: str | None = None,
) -> Verdict:
    root.mkdir(parents=True, exist_ok=True)
    as_of, inputs = as_of or date.today(), inputs or {}
    log = Log(root / "log.jsonl", quiet)
    llm = LLM(provider, budget.tokens, log, root / "llm_calls")
    store = store or DocumentStore(root / "documents", unsafe=budget.unsafe)
    save(root / "request.json", {"question": question, "context": context, "inputs": inputs,
                                 "as_of": as_of.isoformat(), "provider": provider.name,
                                 "researcher": researcher, "budget": budget.model_dump()})  # fmt: skip
    log.event("start", question=question, provider=provider.name)

    hypothesis = frame(question, context, inputs, as_of, llm)
    if ask:
        ask(hypothesis)
    save(root / "hypothesis.json", hypothesis)
    missing = [i.name for i in hypothesis.personal_inputs if i.value is None]
    log.event("framed", scenarios=len(hypothesis.scenarios), missing_inputs=", ".join(missing) or "none")

    plan = make_plan(hypothesis, llm, budget.max_tasks)
    save(root / "research_plan.json", plan)
    log.event("planned", tasks=", ".join(t.id for t in plan.tasks))

    registry = EvidenceRegistry()

    def make_agent(task):
        common = (task, llm, store, root, decimal_year(as_of), budget.research_steps, log, budget.research_token_share)
        if researcher == "agent-sdk":
            from .sdk_research import SdkResearchAgent

            return SdkResearchAgent(*common, turns=budget.agent_turns, model=agent_model)
        return ResearchAgent(*common)

    def research(tasks):
        run_research([make_agent(t) for t in tasks], registry, budget.workers)
        save(root / "evidence.json", registry)

    research(plan.tasks)

    attempts: list[Attempt] = []
    rounds_left, notes = budget.research_rounds - 1, []
    try:
        for version in range(1, budget.model_rounds + 1):
            attempts.append(
                propose(hypothesis, registry, llm, root, budget, log, version, attempts[-1] if attempts else None)
            )
            current = attempts[-1]
            current.critique = review(hypothesis, registry, current, llm, rounds_left > 0, attempts[:-1])
            save(current.folder / "critique.json", current.critique)
            log.event(
                "reviewed", version=version, decision=current.critique.decision, issues=len(current.critique.issues)
            )
            if current.critique.decision != "revise":
                break
            done = {o.task.id for o in registry.outcomes}
            extra = [t for t in current.critique.follow_up_research if t.id not in done]
            if extra and rounds_left > 0 and version < budget.model_rounds:
                rounds_left -= 1
                research(extra)
    except (ModelFailed, BudgetExceeded, LLMError) as exc:
        notes.append(f"Modelling stopped early: {exc}")
        log.event("modelling_stopped", reason=str(exc)[:500])

    final = attempts[-1] if attempts else None
    if final:
        shutil.copytree(final.folder, root / "simulation", dirs_exist_ok=True)
        save(root / "sensitivity.json", {
            "sensitivity": [s.model_dump() | {"swing": s.swing} for s in final.result.sensitivity],
            "personal_curves": [c.model_dump() for c in final.result.personal_curves],
        })  # fmt: skip
    verdict = judge(hypothesis, registry, final, budget)
    save(root / "verdict.json", verdict)
    usage = {"calls": llm.calls, "tokens": llm.used, "estimated": llm.estimated_usage, "provider": provider.name}
    write_report(root, hypothesis, registry, attempts, verdict, usage, notes)
    log.event("done", verdict=verdict.status, tokens=llm.used, report=str(root / "report.md"))
    return verdict
