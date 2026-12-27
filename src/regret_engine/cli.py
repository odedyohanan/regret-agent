"""Command line interface."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import tempfile
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from .config import Budget
from .lives import number
from .llm import BudgetExceeded, LLMError, explain, make_provider
from .modeling import compare_with, execute, load_attempts, narrow, renew
from .pipeline import run_experiment, state, with_close_call
from .report import write_report
from .sandbox import SandboxError, SandboxUnavailable
from .schemas import (
    Calibration,
    EvidenceRegistry,
    Fact,
    Hypothesis,
    InterviewTurn,
    ModelSpec,
    Parameter,
    SimulationResult,
    Verdict,
)


def _pair(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    try:
        if not sep:
            raise ValueError
        return name.strip(), float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected name=number, got {text!r}") from None


def _stated(text: str) -> tuple[str, float | None, str]:
    left, sep, value = text.partition("=")
    name, at, when = left.partition("@")
    try:
        if not sep or not value.strip():
            raise ValueError
        return name.strip(), float(when) if at else None, value.strip()
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected name=value or name@year=value, got {text!r}") from None


def _fact(hypothesis: Hypothesis, name: str, time: float | None, text: str) -> Fact:
    """A track's value (today unless a year is given), or whether or in which year an event happened."""
    now = hypothesis.as_of_year
    if hypothesis.timeline is None or now is None or now <= hypothesis.timeline.start:
        raise ValueError("this experiment has no real past to compare with")
    start, now = hypothesis.timeline.start, min(now, hypothesis.timeline.end)

    def moment(year):  # a bare year means some time in it, within the part of it that has been lived
        if year != int(year):
            return year
        middle = min(year + 0.5, now) if year == int(now) else year + 0.5
        return max(middle, start) if year == int(start) else middle

    said = {"name": name, "stated_as": "stated by the user"}
    if name in {e.name for e in hypothesis.events} and time is None:
        if text.lower() in ("yes", "no"):
            return Fact(**said, happened=text.lower() == "yes")
        return Fact(**said, happened=True, time=moment(float(text)))
    return Fact(**said, time=now if time is None else moment(time), value=float(text))


def _with_facts(hypothesis: Hypothesis, stated: list[tuple[str, float | None, str]]) -> list[Fact]:
    facts = []
    for name, time, text in stated:
        try:
            facts.append(_fact(hypothesis, name, time, text))
        except ValueError as exc:
            reason = "expected a number, or yes, no or a year for an event" if "convert" in str(exc) else exc
            raise ValueError(f"{name}={text}: {reason}") from None
    try:
        state(hypothesis, facts)
    except ValidationError as exc:
        raise ValueError(explain(exc)) from None
    return facts


def _answer(turn: InterviewTurn) -> list[str]:
    print("\nPress Enter to skip a question.", file=sys.stderr)
    replies = []
    for item in turn.questions:
        print(f"\n{item.question}\n  ({item.why})\n> ", end="", file=sys.stderr, flush=True)
        replies.append(input().strip())
    return replies


def _ask(hypothesis: Hypothesis) -> None:
    if any(item.value is None for item in hypothesis.personal_inputs):
        print("\nA few numbers would sharpen the answer. Press Enter to leave one unknown.\n", file=sys.stderr)
    for item in hypothesis.personal_inputs:
        while item.value is None:
            print(
                f"{item.description} [{item.unit}]\n  {item.why_it_matters}\n  {item.name} = ", end="", file=sys.stderr, flush=True
            )
            answer = input().strip()
            if not answer:
                break
            try:
                item.value, item.stated_as = float(answer), "answered when asked"
            except ValueError:
                print("  Please enter a number.", file=sys.stderr)
    now = hypothesis.as_of_year
    if not hypothesis.real or not now or now <= hypothesis.timeline.start:
        return
    known = {f.name for f in hypothesis.facts}
    open_ = [x for x in (*hypothesis.tracks, *hypothesis.events) if x.name not in known]
    if open_:
        print("\nHow has it really gone so far? Simulated lives will be compared with it. Press Enter to skip.", file=sys.stderr)
    for item in open_:
        how = f"{item.unit}, today" if hasattr(item, "unit") else "yes, no, or the year it happened"
        while True:
            print(f"\n{item.description} [{how}]\n  {item.name} = ", end="", file=sys.stderr, flush=True)
            answer = input().strip()
            if not answer:
                break
            try:
                hypothesis.facts = state(hypothesis, _with_facts(hypothesis, [(item.name, None, answer)])).facts
                break
            except ValueError as exc:
                print(f"  {exc}", file=sys.stderr)


def _choose(parameters: list[Parameter]) -> dict[str, int | None]:
    print("\nThe result turns on something only you know. Press Enter if you cannot say.", file=sys.stderr)
    chosen = {}
    for p in parameters:
        print(f"\n{p.ask.question}", file=sys.stderr)
        for k, choice in enumerate(p.ask.choices, 1):
            print(f"  {k}. {choice.answer}", file=sys.stderr)
        while True:
            print("> ", end="", file=sys.stderr, flush=True)
            reply = input().strip()
            if not reply or (reply.isdigit() and 1 <= int(reply) <= len(p.ask.choices)):
                chosen[p.name] = int(reply) - 1 if reply else None
                break
            print("  Please enter the number of an answer.", file=sys.stderr)
    return chosen


def _answers(folder: Path, given: list[tuple[str, float]], job: dict) -> dict[str, int]:
    """Check answers given as name=number, counted from 1, against the questions still open in this job."""
    choices = {p["name"]: len(p["ask"]) + 1 for p in job["parameters"] if p.get("ask")}
    for name, k in given:
        if name not in choices or k != int(k) or not 1 <= k <= choices[name]:
            spec = ModelSpec.model_validate_json((folder / "spec.json").read_text())
            options = [
                f"\n{p.name}: {p.ask.question}"
                + "".join(f"\n  {p.name}={i}  {c.answer}" for i, c in enumerate(p.ask.choices, 1))
                for p in spec.parameters
                if p.name in choices
            ]
            raise ValueError(f"no open question matches {name}={k:g}. Open questions:{''.join(options) or ' none'}")
    return {name: int(k) - 1 for name, k in given}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="regret-engine", description="Simulate the lives you might have had, or might yet have.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run.add_argument("question", nargs="?", help="not needed with --reuse")
    run.add_argument("--context", default="", help="what you want to say about yourself, in your own words")
    run.add_argument("--input", type=_pair, action="append", default=[], metavar="NAME=NUMBER")
    run.add_argument("--interactive", action=argparse.BooleanOptionalAction, default=sys.stdin.isatty(),
                     help="have the engine interview you first; on by default in a terminal")  # fmt: skip
    run.add_argument("--as-of", type=date.fromisoformat, default=date.today(), metavar="YYYY-MM-DD")
    run.add_argument("--out", type=Path, help="experiment folder (default: experiments/<question>)")
    run.add_argument("--provider", choices=["anthropic", "openai", "claude-cli", "bridge"], default="anthropic")
    run.add_argument("--model")
    run.add_argument("--bridge-dir", type=Path)
    run.add_argument("--reuse", type=Path, metavar="FOLDER",
                     help="keep the framing and evidence of an earlier experiment and improve its model")  # fmt: skip
    run.add_argument("--fact", type=_stated, action="append", default=[], metavar="NAME[@YEAR]=VALUE",
                     help="with --reuse: how your real life went; see the same option of rerun")  # fmt: skip
    run.add_argument("--researcher", choices=["auto", "loop", "agent-sdk"], default="auto",
                     help="who does the research: the built-in loop (any provider) or Claude Agent SDK sessions; "
                          "auto picks agent-sdk with the claude-cli provider")  # fmt: skip
    run.add_argument("--agent-model", help="Claude model for agent-sdk research (default: claude-sonnet-5-6)")
    limits = run.add_argument_group("budgets")
    for name, spec in Budget.model_fields.items():
        if name != "unsafe":
            limits.add_argument(f"--{name.replace('_', '-')}", type=spec.annotation, default=spec.default, help=" ")
    run.add_argument("--unsafe-no-sandbox", action="store_true", help="run generated code without isolation")

    rerun = commands.add_parser("rerun", help="run a finished experiment's simulation again and compare")
    rerun.add_argument("folder", type=Path)
    rerun.add_argument("--seed", type=int, help="use another seed instead of checking for an identical result")
    rerun.add_argument("--input", type=_pair, action="append", default=[], metavar="NAME=NUMBER",
                       help="fix a personal input to see its effect; needs no model calls")  # fmt: skip
    rerun.add_argument("--answer", type=_pair, action="append", default=[], metavar="NAME=CHOICE",
                       help="answer one of the report's questions about you, by the number of the answer")  # fmt: skip
    rerun.add_argument("--fact", type=_stated, action="append", default=[], metavar="NAME[@YEAR]=VALUE",
                       help="how your real life went: a track's value (today unless you give a year), or yes, no or the "
                            "year for an event; keeps only simulated lives that went alike")  # fmt: skip
    rerun.add_argument("--unsafe-no-sandbox", action="store_true")
    report = commands.add_parser("report", help="rebuild a finished experiment's report from its saved artifacts")
    report.add_argument("folder", type=Path)
    return parser


def _rerun(args) -> int:
    source = args.folder / "simulation"
    if not (source / "job.json").exists():
        print(f"{args.folder} has no simulation to run", file=sys.stderr)
        return 1
    before = SimulationResult.model_validate_json((source / "result.json").read_text())
    job, facts = json.loads((source / "job.json").read_text()), dict(args.input)
    personal = {p["name"] for p in job["parameters"] if p["kind"] == "personal"}
    if unknown := sorted(set(facts) - personal):
        print(
            f"not a personal input: {', '.join(unknown)}. Choose from: {', '.join(sorted(personal))}", file=sys.stderr
        )
        return 1
    for p in job["parameters"]:
        if p["name"] in facts:
            p["distribution"] = {"family": "fixed", "args": {"value": facts[p["name"]]}}
    job["correlations"] = [c for c in job["correlations"] if c["a"] not in facts and c["b"] not in facts]
    try:
        answers = _answers(source, args.answer, job)
        if args.fact:
            hypothesis = Hypothesis.model_validate_json((args.folder / "hypothesis.json").read_text())
            compare_with(job, state(hypothesis, _with_facts(hypothesis, args.fact)))
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    narrow(job, answers)
    if args.seed is not None:
        job["seed"] = args.seed
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "simulation"
        shutil.copytree(source, folder)
        budget = Budget(unsafe=args.unsafe_no_sandbox)
        if args.fact:
            renew(job, folder, budget)
        (folder / "job.json").write_text(json.dumps(job))
        after = execute(folder, budget, out="again.json")
    if after.calibration:
        print(_likeness(after.calibration))
        if after.calibration.problem:
            return 0
    for name, old in before.shown.scenarios.items():
        print(f"{name}: {old.probability:.4f} before, {after.shown.scenarios[name].probability:.4f} now")
    if facts or answers or args.fact:
        low, high = after.shown.probability_interval_all.low, after.shown.probability_interval_all.high
        print(f"90% range for {after.primary}: {low:.0%} to {high:.0%}")
    if args.seed is None and not facts and not answers and not args.fact:
        same = before == after
        print("identical" if same else "DIFFERENT")
        return 0 if same else 1
    return 0


def _likeness(c: Calibration) -> str:
    lines = []
    for f in c.facts:
        if f.happened is None:
            lines.append(f"{f.name} at {f.time:.1f}: really {f.value:,.10g}, simulated {number(f.low)} to {number(f.high)}")
        else:
            lines.append(f"{f.name}: really {'yes' if f.happened else 'no'}, as in {f.share:.0%} of simulated lives")
    lines.append(c.problem or f"about {c.effective:,.0f} of {c.tried:,} simulated lives went like the real one")
    return "\n".join(lines)


def _show_where(folder: Path) -> None:
    """The page to play with comes first; experiments from before life paths have none."""
    if (folder / "lives.html").exists():
        print(f"See the lives: {folder / 'lives.html'}")
    print(f"Full report: {folder / 'report.md'}")


def _report(folder: Path) -> int:
    """Rebuild report.md from saved artifacts."""

    def load(name, schema):
        return schema.model_validate_json((folder / name).read_text())

    attempts = load_attempts(folder)
    if attempts and (folder / "answers.json").exists():
        attempts[-1].answers = json.loads((folder / "answers.json").read_text())
    if attempts:
        attempts[-1].result = load("simulation/result.json", SimulationResult)
    request, verdict = json.loads((folder / "request.json").read_text()), load("verdict.json", Verdict)
    if attempts:  # verdicts saved by older versions do not mention it
        verdict = with_close_call(verdict, attempts[-1].result, Budget(**request["budget"]))
    events = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    calls = [e for e in events if e["event"] == "llm_call"]  # the log is complete; saved research calls may be left out
    saved = [json.loads(p.read_text()) for p in (folder / "llm_calls").glob("*.json")]
    usage = {"calls": len(calls), "tokens": sum(e["tokens"] for e in calls),
             "estimated": any(c["tokens_estimated"] for c in saved), "provider": request["provider"]}  # fmt: skip
    notes = [f"Modelling stopped early: {e['reason']}" for e in events if e["event"] == "modelling_stopped"]
    notes += [f"Your facts and answers could not be used: {e['reason'][:200]}" for e in events
              if e["event"] == "personal_facts_not_used"]  # fmt: skip
    write_report(folder, load("hypothesis.json", Hypothesis), load("evidence.json", EvidenceRegistry), attempts,
                 verdict, usage, notes)  # fmt: skip
    _show_where(folder)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "rerun":
            return _rerun(args)
        if args.command == "report":
            return _report(args.folder)
        budget = Budget(
            unsafe=args.unsafe_no_sandbox, **{k: getattr(args, k) for k in Budget.model_fields if k != "unsafe"}
        )
        if args.reuse:
            request = json.loads((args.reuse / "request.json").read_text())
            args.question, args.context = request["question"], request["context"]
            args.input, args.as_of = list(request["inputs"].items()), date.fromisoformat(request["as_of"])
        if not args.question or (args.reuse and not args.out):
            print("give a question, or --reuse together with a new --out folder", file=sys.stderr)
            return 1
        if args.fact and not args.reuse:
            print("--fact needs --reuse, because the names come from the framing; in a first run, say it in --context",
                  file=sys.stderr)  # fmt: skip
            return 1
        facts = []
        if args.fact:
            try:
                facts = _with_facts(Hypothesis.model_validate_json((args.reuse / "hypothesis.json").read_text()), args.fact)
            except ValueError as exc:
                print(exc, file=sys.stderr)
                return 1
        slug = re.sub(r"[^a-z0-9]+", "-", args.question.lower()).strip("-")[:60]
        root = args.out or Path("experiments") / slug
        if (root / "report.md").exists():
            print(f"{root} already holds a finished experiment; choose another --out", file=sys.stderr)
            return 1
        researcher = args.researcher
        if researcher == "auto":
            researcher = "agent-sdk" if args.provider == "claude-cli" else "loop"
        if researcher == "agent-sdk" and importlib.util.find_spec("claude_agent_sdk") is None:
            print("the Claude Agent SDK is not installed: run uv sync --extra agent-sdk", file=sys.stderr)
            return 1
        verdict = run_experiment(
            args.question, root, make_provider(args.provider, args.model, args.bridge_dir), budget, args.context,
            dict(args.input), args.as_of, _ask if args.interactive else None, _answer if args.interactive else None,
            choose=_choose if args.interactive else None, facts=facts, reuse=args.reuse,
            researcher=researcher, agent_model=args.agent_model,
        )  # fmt: skip
    except (LLMError, BudgetExceeded, SandboxUnavailable, SandboxError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(verdict.status)
    if verdict.close_call:
        print(f"Close call. {verdict.close_call}")
    _show_where(root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
