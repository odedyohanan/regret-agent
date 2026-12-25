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
from .modeling import (
    Attempt,
    ModelFailed,
    compare_with,
    execute,
    load_attempts,
    narrow,
    open_questions,
    propose,
    renew,
    review,
)
from .report import write_report
from .research import ResearchAgent, run_research
from .sandbox import SandboxError
from .schemas import (
    EvidenceRegistry,
    Fact,
    FramedHypothesis,
    Hypothesis,
    InterviewTurn,
    Parameter,
    ResearchPlan,
    SimulationResult,
    Verdict,
)
from .web import DocumentStore


def decimal_year(day: date) -> float:
    start = date(day.year, 1, 1)
    return day.year + (day - start).days / (date(day.year + 1, 1, 1) - start).days


def save(path: Path, value: BaseModel | dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value.model_dump_json(indent=1) if isinstance(value, BaseModel) else json.dumps(value, indent=1)
    path.write_text(text)


def interview(question: str, context: str, as_of: date, llm: LLM, answer: Callable[[InterviewTurn], list[str]],
              rounds: int) -> str:  # fmt: skip
    """Let the LLM ask the user what it needs. Returns the context with the conversation added."""
    for left in range(rounds, 0, -1):
        prompt = (
            f"Question: {question}\nAs-of date: {as_of.isoformat()}\nSo far they said:\n{context or 'nothing'}\n\n"
            f"Turns left, this one included: {left}"
        )
        turn = llm.complete("interview", prompts.INTERVIEW, prompt, InterviewTurn)
        if not turn.questions:
            break
        replies = answer(turn)
        if not any(replies):
            break  # they would rather not go on
        for asked, reply in zip(turn.questions, replies, strict=True):
            context += f"\nAsked: {asked.question}\nAnswer: {reply or '(skipped)'}"
    return context.strip()


def _said(quote: str | None, context: str) -> bool:
    def plain(text):
        return " ".join(text.lower().split()).strip(" .\"'")

    return bool(quote and plain(quote)) and plain(quote) in plain(context)


def frame(question: str, context: str, inputs: dict[str, float], as_of: date, llm: LLM) -> Hypothesis:
    stated = "\n".join(f"{k} = {v:g}" for k, v in inputs.items()) or "none"
    prompt = (
        f"Question: {question}\nAs-of date: {as_of.isoformat()} (decimal year {decimal_year(as_of):.2f})\n"
        f"What the user says about themselves: {context or 'nothing'}\n"
        f"Inputs supplied by name (use these exact names): {stated}"
    )
    hypothesis = llm.complete("frame", prompts.FRAME, prompt, FramedHypothesis)
    hypothesis.as_of = as_of.isoformat()
    for item in hypothesis.personal_inputs:
        if item.name in inputs:
            item.value, item.stated_as = inputs[item.name], "supplied as a named input"
        elif item.value is not None and not _said(item.stated_as, f"{question} {context}"):
            item.value = item.stated_as = None  # the model may not invent personal facts
    now = hypothesis.as_of_year
    hypothesis.facts = [
        f for f in hypothesis.facts
        if _said(f.stated_as, f"{question} {context}") and (f.time is None or f.time <= now)
    ]  # fmt: skip
    return hypothesis


def state(hypothesis: Hypothesis, facts: list[Fact]) -> Hypothesis:
    """Add facts, each replacing an earlier one about the same thing. Raises ValueError if one does not fit."""
    if hypothesis.lived is None:
        raise ValueError("it is not clear which scenario really happened, so facts cannot be compared with one")
    events = {e.name for e in hypothesis.events}

    def about(f):
        return f.name, None if f.name in events else f.time

    merged = {about(f): f for f in [*hypothesis.facts, *facts]}
    now = hypothesis.as_of_year
    if late := [f.name for f in facts if f.time is not None and now is not None and f.time > now + 1e-6]:
        raise ValueError(f"these have not happened yet at the as-of date: {', '.join(late)}")
    return type(hypothesis).model_validate(hypothesis.model_dump() | {"facts": [f.model_dump() for f in merged.values()]})


def make_plan(hypothesis: Hypothesis, llm: LLM, limit: int) -> ResearchPlan:
    public = hypothesis.model_dump(exclude={"facts": True, "personal_inputs": {"__all__": {"value", "stated_as"}}})
    prompt = f"Hypothesis:\n{json.dumps(public)}\n\nWrite at most {limit} research tasks, most important first."
    plan = llm.complete("plan", prompts.PLAN, prompt, ResearchPlan)
    plan.tasks = plan.tasks[:limit]
    return plan


def with_close_call(verdict: Verdict, result: SimulationResult, budget: Budget) -> Verdict:
    """Say so if the verdict hangs on a range that is only just narrow enough, or only just too wide."""
    width, limit = result.shown.probability_interval_world.width, budget.max_world_width
    passed = verdict.status != "insufficient_evidence"
    # If something else blocks the estimate too, a slightly narrower range would not have changed the verdict.
    if abs(width - limit) > budget.close_call or not (passed or (width > limit and len(verdict.reasons) == 1)):
        return verdict
    other = "there would be no estimate" if passed else "there would be an estimate"
    text = (
        f"The verdict depends on how wide the 90% range is for one fixed person: {100 * width:.1f} points, where the limit "
        f"is {100 * limit:.0f}. That is so close that another random seed or a slightly different assumption could tip it, "
        f"and then {other}. Do not read this verdict as a firm one."
    )
    return verdict.model_copy(update={"close_call": text})


def judge(hypothesis: Hypothesis, registry: EvidenceRegistry, final: Attempt | None, budget: Budget) -> Verdict:
    """Decide whether the result deserves a headline number. Fixed rules, no LLM."""
    if final is None:
        return Verdict(status="insufficient_evidence", reasons=["No model could be built that passed validation."])
    result, blocking = final.result.shown, []
    if final.result.calibration and final.result.calibration.problem:
        blocking.append(f"The simulation does not fit the real life. {final.result.calibration.problem}")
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
    drift = abs(final.result.second_seed_probability - final.result.scenarios[result.primary].probability)
    if drift > 0.02:
        blocking.append(f"The result has not converged: another random seed moves it by {drift:.1%}.")
    if blocking:
        return with_close_call(Verdict(status="insufficient_evidence", reasons=blocking), final.result, budget)
    reasons = []
    for curve in result.personal_curves:
        low, high = min(curve.probabilities), max(curve.probabilities)
        if high - low >= budget.personal_effect:
            reasons.append(
                f"Depends on {curve.parameter}, which was not given: {low:.0%} to {high:.0%} across its range."
            )
    questions = {p.name: p.ask.question for p in final.proposal.spec.parameters if p.ask}
    for a in result.answers:
        known = [c.probability for c in a.choices if c.probability is not None]
        low, high = min(known, default=0), max(known, default=0)
        if high - low >= budget.personal_effect:
            reasons.append(f"Depends on your answer to “{questions[a.parameter]}”: {low:.0%} to {high:.0%}.")
    if result.probability_interval_all.width - world.width >= budget.personal_effect:
        reasons.append("The personal inputs that were not given jointly widen the range considerably.")
    if reasons:
        verdict = Verdict(status="conditional_estimate", reasons=reasons)
    else:
        verdict = Verdict(status="estimate", reasons=["All reliability rules passed."])
    return with_close_call(verdict, final.result, budget)


def reopen(source: Path, root: Path) -> None:
    """Start a new experiment from the framing, evidence and models of an earlier one, which stays untouched."""
    for name in ("hypothesis.json", "research_plan.json", "evidence.json"):
        shutil.copy(source / name, root / name)
    for name in ("data", "documents", "extraction", "model"):
        if (source / name).exists():
            shutil.copytree(source / name, root / name)


def make_personal(final: Attempt, hypothesis: Hypothesis, root: Path, budget: Budget, choose, log: Log) -> str | None:
    """Simulate again with what only the person knows: answers to the deciding questions, and how their life really went.

    Returns the reason if that was not possible; the result then stays as it was."""
    questions = open_questions(final, budget.ask_effect) if choose else []
    final.answers = {k: v for k, v in choose(questions).items() if v is not None} if questions else {}
    if not final.answers and not hypothesis.facts:
        return
    folder = root / "simulation"
    job = json.loads((folder / "job.json").read_text())
    narrow(job, final.answers)
    compare_with(job, hypothesis)
    renew(job, folder, budget)
    save(folder / "job.json", job)
    try:
        final.result = execute(folder, budget)
    except SandboxError as exc:  # never lose a finished run over this last step
        final.answers = {}
        shutil.copytree(final.folder, folder, dirs_exist_ok=True)
        log.event("personal_facts_not_used", reason=str(exc)[:500])
        return f"Your facts and answers could not be used: {str(exc)[:200]}"
    if final.answers:
        save(root / "answers.json", final.answers)
        log.event("answered", questions=", ".join(final.answers))
    if c := final.result.calibration:
        log.event("compared_with_real_life", facts=len(c.facts), alike=round(c.effective), tried=c.tried)


def run_experiment(
    question: str,
    root: Path,
    provider: Provider,
    budget: Budget,
    context: str = "",
    inputs: dict[str, float] | None = None,
    as_of: date | None = None,
    ask: Callable[[Hypothesis], None] | None = None,
    answer: Callable[[InterviewTurn], list[str]] | None = None,
    choose: Callable[[list[Parameter]], dict[str, int | None]] | None = None,
    facts: list[Fact] | None = None,
    reuse: Path | None = None,
    store: DocumentStore | None = None,
    quiet: bool = False,
    researcher: str = "loop",
    agent_model: str | None = None,
) -> Verdict:
    root.mkdir(parents=True, exist_ok=True)
    if reuse:
        reopen(reuse, root)  # before the document store opens its folder
        answer = ask = None
    as_of, inputs = as_of or date.today(), inputs or {}
    log = Log(root / "log.jsonl", quiet)
    llm = LLM(provider, budget.tokens, log, root / "llm_calls")
    store = store or DocumentStore(root / "documents", unsafe=budget.unsafe)
    log.event("start", question=question, provider=provider.name)
    if answer:
        context = interview(question, context, as_of, llm, answer, budget.interview_rounds)
    save(root / "request.json", {"question": question, "context": context, "inputs": inputs,
                                 "as_of": as_of.isoformat(), "provider": provider.name,
                                 "researcher": researcher, "budget": budget.model_dump()})  # fmt: skip

    if reuse:
        hypothesis = Hypothesis.model_validate_json((root / "hypothesis.json").read_text())
    else:
        hypothesis = frame(question, context, inputs, as_of, llm)
    if ask:
        ask(hypothesis)
    if facts:
        hypothesis = state(hypothesis, facts)
    save(root / "hypothesis.json", hypothesis)
    missing = [i.name for i in hypothesis.personal_inputs if i.value is None]
    log.event("framed", scenarios=len(hypothesis.scenarios), missing_inputs=", ".join(missing) or "none")

    if reuse:
        registry = EvidenceRegistry.model_validate_json((root / "evidence.json").read_text())
        log.event("reused", source=str(reuse), evidence=len(registry.items))
    else:
        plan = make_plan(hypothesis, llm, budget.max_tasks)
        save(root / "research_plan.json", plan)
        log.event("planned", tasks=", ".join(t.id for t in plan.tasks))
        registry = EvidenceRegistry()

    def make_agent(task, allowance):
        common = (task, llm.slice(allowance), store, root, decimal_year(as_of), budget.research_steps, log)
        if researcher == "agent-sdk":
            from .sdk_research import SdkResearchAgent

            return SdkResearchAgent(*common, turns=budget.agent_turns, model=agent_model)
        return ResearchAgent(*common)

    def research(tasks, share):
        allowance = int(budget.tokens * budget.research_token_share * share / len(tasks))
        run_research([make_agent(t, allowance) for t in tasks], registry, budget.workers)
        save(root / "evidence.json", registry)

    first = 0.7 if budget.research_rounds > 1 else 1.0
    if not reuse:
        research(plan.tasks, first)

    attempts: list[Attempt] = load_attempts(root)
    start = attempts[-1].version if attempts else 0
    rounds_left, notes = budget.research_rounds - 1, []
    try:
        if attempts and attempts[-1].critique is None:
            attempts[-1].critique = review(hypothesis, registry, attempts[-1], llm, False, attempts[:-1])
            save(attempts[-1].folder / "critique.json", attempts[-1].critique)
        for version in range(start + 1, start + budget.model_rounds + 1):
            attempts.append(
                propose(hypothesis, registry, llm, root, budget, log, version, attempts[-1] if attempts else None)
            )
            current = attempts[-1]
            current.critique = review(hypothesis, registry, current, llm, rounds_left > 0, attempts[:-1])
            save(current.folder / "critique.json", current.critique)
            log.event(
                "reviewed", version=version, decision=current.critique.decision, issues=len(current.critique.issues)
            )
            settled = current.critique.decision == "accept" and not current.result.failed_checks
            if settled or current.critique.decision == "insufficient":
                break
            done = {o.task.id for o in registry.outcomes}
            extra = [t for t in current.critique.follow_up_research if t.id not in done]
            if extra and rounds_left > 0 and version < start + budget.model_rounds:
                rounds_left -= 1
                research(extra, (1 - first) / (budget.research_rounds - 1))
    except (ModelFailed, BudgetExceeded, LLMError) as exc:
        notes.append(f"Modelling stopped early: {exc}")
        log.event("modelling_stopped", reason=str(exc)[:500])

    final = attempts[-1] if attempts else None
    if final:
        shutil.copytree(final.folder, root / "simulation", dirs_exist_ok=True)
        if trouble := make_personal(final, hypothesis, root, budget, choose, log):
            notes.append(trouble)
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
