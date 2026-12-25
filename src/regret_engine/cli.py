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

from .config import Budget
from .llm import BudgetExceeded, LLMError, make_provider, parse_json
from .modeling import Attempt, execute
from .pipeline import run_experiment
from .report import write_report
from .sandbox import SandboxError, SandboxUnavailable
from .schemas import Critique, EvidenceRegistry, Hypothesis, ModelProposal, SimulationResult, Verdict


def _pair(text: str) -> tuple[str, float]:
    name, sep, value = text.partition("=")
    try:
        if not sep:
            raise ValueError
        return name.strip(), float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected name=number, got {text!r}") from None


def _ask(hypothesis: Hypothesis) -> None:
    print("\nA few facts would sharpen the answer. Press Enter to leave one unknown.\n", file=sys.stderr)
    for item in hypothesis.personal_inputs:
        while item.value is None:
            print(
                f"{item.description} [{item.unit}]\n  {item.why_it_matters}\n  {item.name} = ", end="", file=sys.stderr
            )
            answer = input().strip()
            if not answer:
                break
            try:
                item.value, item.stated_as = float(answer), "answered when asked"
            except ValueError:
                print("  Please enter a number.", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="regret-engine", description="Test a what-if about your past by simulation.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run an experiment", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    run.add_argument("question")
    run.add_argument("--context", default="", help="what you want to say about yourself, in your own words")
    run.add_argument("--input", type=_pair, action="append", default=[], metavar="NAME=NUMBER")
    run.add_argument("--interactive", action="store_true", help="ask for missing personal inputs")
    run.add_argument("--as-of", type=date.fromisoformat, default=date.today(), metavar="YYYY-MM-DD")
    run.add_argument("--out", type=Path, help="experiment folder (default: experiments/<question>)")
    run.add_argument("--provider", choices=["anthropic", "openai", "claude-cli", "bridge"], default="anthropic")
    run.add_argument("--model")
    run.add_argument("--bridge-dir", type=Path)
    run.add_argument("--researcher", choices=["auto", "loop", "agent-sdk"], default="auto",
                     help="who does the research: the built-in loop (any provider) or Claude Agent SDK sessions; "
                          "auto picks agent-sdk with the claude-cli provider")  # fmt: skip
    run.add_argument("--agent-model", help="Claude model for agent-sdk research (default: claude-opus-5-6)")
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
    if args.seed is not None:
        job["seed"] = args.seed
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp) / "simulation"
        shutil.copytree(source, folder)
        (folder / "job.json").write_text(json.dumps(job))
        after = execute(folder, Budget(unsafe=args.unsafe_no_sandbox), out="again.json")
    for name, old in before.scenarios.items():
        print(f"{name}: {old.probability:.4f} before, {after.scenarios[name].probability:.4f} now")
    if facts:
        low, high = after.probability_interval_all.low, after.probability_interval_all.high
        print(f"90% range for {after.primary}: {low:.0%} to {high:.0%}")
    if args.seed is None and not facts:
        same = before == after
        print("identical" if same else "DIFFERENT")
        return 0 if same else 1
    return 0


def _report(folder: Path) -> int:
    """Rebuild report.md from saved artifacts."""

    def load(name, schema):
        return schema.model_validate_json((folder / name).read_text())

    attempts = []
    for home in sorted((folder / "model").glob("v*"), key=lambda p: int(p.name[1:])):
        if not (home / "result.json").exists():
            continue
        critique = home / "critique.json"
        spec = json.loads((home / "spec.json").read_text())
        proposal = {"spec": spec, "code": (home / "model.py").read_text(), "changes": _changes(folder, spec)}
        attempts.append(
            Attempt(
                int(home.name[1:]),
                ModelProposal.model_validate(proposal),
                SimulationResult.model_validate_json((home / "result.json").read_text()),
                home,
                Critique.model_validate_json(critique.read_text()) if critique.exists() else None,
            )
        )
    calls = [json.loads(p.read_text()) for p in (folder / "llm_calls").glob("*.json")]
    usage = {"calls": len(calls), "tokens": sum(c["tokens"] for c in calls),
             "estimated": any(c["tokens_estimated"] for c in calls), "provider": calls[0]["provider"]}  # fmt: skip
    events = [json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()]
    notes = [f"Modelling stopped early: {e['reason']}" for e in events if e["event"] == "modelling_stopped"]
    write_report(folder, load("hypothesis.json", Hypothesis), load("evidence.json", EvidenceRegistry), attempts,
                 load("verdict.json", Verdict), usage, notes)  # fmt: skip
    print(folder / "report.md")
    return 0


def _changes(folder: Path, spec: dict) -> list[str]:
    for path in (folder / "llm_calls").glob("*-model.json"):
        try:
            reply = ModelProposal.model_validate(parse_json(json.loads(path.read_text())["response"]))
        except ValueError:
            continue
        if reply.spec.model_dump(mode="json") == spec:
            return reply.changes
    return []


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
            dict(args.input), args.as_of, _ask if args.interactive else None,
            researcher=researcher, agent_model=args.agent_model,
        )  # fmt: skip
    except (LLMError, BudgetExceeded, SandboxUnavailable, SandboxError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{verdict.status}: {root / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
