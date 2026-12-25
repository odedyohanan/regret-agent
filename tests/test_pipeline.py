"""End-to-end runs with a scripted model and synthetic data, on two unrelated subjects."""

import json
from datetime import date

import numpy as np
import pytest

from regret_engine import modeling
from regret_engine.cli import main
from regret_engine.llm import LLM, BudgetExceeded, FileBridgeProvider, LLMError, Reply
from regret_engine.pipeline import run_experiment
from regret_engine.schemas import Critique, EvidenceRegistry

from .conftest import ACCEPT, Scripted, hypothesis, personal, plan, research


def param(name, kind, family=None, evidence=(), uncertainty="epistemic", **args):
    return {
        "name": name,
        "description": name,
        "unit": "u",
        "kind": kind,
        "uncertainty": uncertainty,
        "distribution": {"family": family, "args": args} if family else None,
        "evidence_ids": list(evidence),
        "rationale": "r",
    }


def growth_model():
    """Compound growth with a rate fitted to the synthetic series."""
    code = """
import numpy as np
def estimate(rng, n, data):
    r = data["rate_series"]["rate"] / 100
    return {"mean_rate": rng.choice(r, (n, len(r))).mean(1)}
def simulate(rng, n, p, data, scenario):
    years = p["end"] - scenario["start"]
    shock = rng.normal(0, 1, n) * p["noise"] * np.sqrt(years)
    ratio = np.exp(p["mean_rate"] * years + shock) * p["effort"]
    return {"outcome": ratio >= p["target"], "ratio": ratio}
"""
    return {
        "spec": {
            "title": "growth",
            "approach": "compound growth",
            "parameters": [
                param("end", "definition", "fixed", value=2024),
                param("target", "definition", "fixed", value=1.4),
                param("effort", "personal", "uniform", low=0.5, high=1.5),
                param("noise", "assumption", "uniform", low=0.05, high=0.15),
                param("mean_rate", "estimated", evidence=["rate_series"]),
            ],
            "dependencies": [
                {"cause": "mean_rate", "effect": "ratio", "how": "growth"},
                {"cause": "ratio", "effect": "outcome", "how": "threshold"},
            ],
            "datasets": ["rate_series"],
            "metrics": {"ratio": "final over initial"},
            "checks": [{"metric": "ratio", "scenario": "changed", "low": 1, "high": 3, "basis": "b"}],
            "limitations": ["l"],
        },
        "code": code,
    }


def attrition_model():
    """Discrete survival: a different structure, with a population condition and no fitted data."""
    code = """
import numpy as np
def simulate(rng, n, p, data, scenario):
    left = np.zeros(n)
    present = np.ones(n, dtype=bool)
    for _ in range(int(scenario["seasons"])):
        present &= rng.random(n) >= p["leave_share"] / 100
        left += present
    joined = rng.random(n) < p["join"]
    return {"outcome": present, "condition": joined, "seasons_stayed": left}
"""
    return {
        "spec": {
            "title": "attrition",
            "approach": "geometric survival",
            "parameters": [
                param("leave_share", "evidence", "triangular", ["leave_share"], low=15, mode=17.5, high=20),
                param("join", "assumption", "uniform", low=0.4, high=0.8),
            ],
            "dependencies": [{"cause": "leave_share", "effect": "seasons_stayed", "how": "hazard"}],
            "metrics": {"seasons_stayed": "count"},
            "checks": [{"metric": "seasons_stayed", "scenario": "changed", "low": 0, "high": 3, "basis": "b"}],
            "limitations": [],
        },
        "code": code,
    }


def run(tmp_path, store, budget, provider, **kw):
    root = tmp_path / "exp"
    return root, run_experiment(
        "synthetic?", root, provider, budget, as_of=date(2024, 1, 1), store=store, quiet=True, **kw
    )


def growth(**kw):
    frame = hypothesis([personal("effort")], {"start": 2018}, {"start": 2021})
    return Scripted(
        **{"frame": frame, "plan": plan(), "research": research(), "model": growth_model(), "critic": ACCEPT, **kw}
    )


def test_unknown_personal_input_gives_a_conditional_answer(tmp_path, store, budget):
    provider = growth()
    root, verdict = run(tmp_path, store, budget, provider)
    assert verdict.status == "conditional_estimate" and "effort" in verdict.reasons[0]
    for name in (
        "request.json",
        "hypothesis.json",
        "research_plan.json",
        "evidence.json",
        "sensitivity.json",
        "report.md",
        "log.jsonl",
        "data/rates__rate_series.csv",
        "simulation/model.py",
        "simulation/spec.json",
        "simulation/result.json",
        "figures/probability.png",
        "figures/personal.png",
    ):
        assert (root / name).exists(), name
    report = (root / "report.md").read_text()
    assert "Synthetic test data" in report and "**not given**" in report and "{" not in report.split("## Evidence")[0]
    critic = next(p for role, p in provider.prompts if role == "critic")
    p = json.loads((root / "simulation/result.json").read_text())["scenarios"]["changed"]["probability"]
    assert f"{p:.4f}"[:6] not in critic and '"probability"' not in critic.split("Reply with one JSON")[0]


def test_supplied_input_is_used_exactly_and_kept_out_of_research(tmp_path, store, budget):
    provider = growth()
    root, verdict = run(tmp_path, store, budget, provider, inputs={"effort": 1.2345})
    assert verdict.status == "estimate"
    job = json.loads((root / "simulation/job.json").read_text())
    assert {"family": "fixed", "args": {"value": 1.2345}} in [p["distribution"] for p in job["parameters"]]
    assert not any("1.2345" in p for role, p in provider.prompts if role in ("plan", "research"))
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    years, x = 6, np.random.default_rng(1)
    rate = x.choice([0.0956, 0.0987, 0.0761, 0.0749], (200_000, 4)).mean(1)
    noise = x.uniform(0.05, 0.15, 200_000) * x.normal(size=200_000) * years**0.5
    expected = (np.exp(rate * years + noise) * 1.2345 >= 1.4).mean()
    assert abs(result.scenarios["changed"].probability - expected) < 0.025


def test_second_domain_uses_a_different_model_structure(tmp_path, store, budget):
    provider = Scripted(
        frame=hypothesis([], {"seasons": 2}, {"seasons": 5}),
        plan=plan(),
        research=research(),
        model=attrition_model(),
        critic=ACCEPT,
    )
    root, verdict = run(tmp_path, store, budget, provider)
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    assert verdict.status == "estimate"
    assert abs(result.scenarios["changed"].probability - 0.825**2) < 0.04
    assert abs(result.scenarios["actual"].probability - 0.825**5) < 0.04
    assert abs(result.scenarios["changed"].condition_rate - 0.6) < 0.03


def test_rerun_is_identical(tmp_path, store, budget, capsys):
    root, _ = run(tmp_path, store, budget, growth())
    assert main(["rerun", str(root)]) == 0 and "identical" in capsys.readouterr().out
    assert main(["rerun", str(root), "--seed", "5"]) == 0


def test_rerun_with_a_personal_fact_matches_a_run_given_that_fact(tmp_path, store, budget, capsys):
    unknown, _ = run(tmp_path, store, budget, growth())
    assert main(["rerun", str(unknown), "--input", "effort=1.1"]) == 0
    printed = capsys.readouterr().out
    job = json.loads((unknown / "simulation/job.json").read_text())
    assert next(p for p in job["parameters"] if p["name"] == "effort")["distribution"]["family"] == "uniform"
    run(tmp_path, store, budget, growth(), inputs={"effort": 1.1})
    given = json.loads((unknown / "simulation/result.json").read_text())["scenarios"]["changed"]["probability"]
    assert f"{given:.4f} now" in printed and "90% range" in printed
    assert main(["rerun", str(unknown), "--input", "noise=1"]) == 1


def test_report_can_be_rebuilt_from_artifacts(tmp_path, store, budget):
    root, _ = run(tmp_path, store, budget, growth())
    original = (root / "report.md").read_text()
    (root / "report.md").unlink()
    assert main(["report", str(root)]) == 0 and (root / "report.md").read_text() == original


def test_invented_personal_value_is_dropped(tmp_path, store, budget):
    frame = hypothesis([personal("effort", 1.1)], {"start": 2018}, {"start": 2021})
    root, _ = run(tmp_path, store, budget, growth(frame=frame))
    assert json.loads((root / "hypothesis.json").read_text())["personal_inputs"][0]["value"] is None


def test_no_evidence_leads_to_refusal(tmp_path, store, budget):
    nothing = {"reasoning": "", "actions": [{"action": "finish", "summary": "nothing found", "gaps": ["rates"]}]}
    root, verdict = run(tmp_path, store, budget, growth(research=nothing))
    assert verdict.status == "insufficient_evidence"
    assert "No model could be built" in verdict.reasons[0] and (root / "report.md").exists()


def test_wide_ignorance_leads_to_refusal_without_a_headline(tmp_path, store, budget):
    model = growth_model()
    model["spec"]["parameters"][3] = param("noise", "assumption", "uniform", low=0.0, high=0.001)
    model["spec"]["parameters"].append(param("mystery", "assumption", "uniform", low=0.2, high=3))
    model["code"] = model["code"].replace('* p["effort"]', '* p["effort"] * p["mystery"]')
    root, verdict = run(tmp_path, store, budget, growth(model=model), inputs={"effort": 1})
    assert verdict.status == "insufficient_evidence" and "one fixed person" in " ".join(verdict.reasons)
    assert "No headline probability" in (root / "report.md").read_text()


def test_critique_drives_revision_and_follow_up_research(tmp_path, store, budget):
    issue = {"severity": "major", "location": "x", "problem": "p", "fix": "f"}
    task = {**plan()["tasks"][0], "id": "more"}
    first = {"main_diagnosis": "bad", "issues": [issue], "decision": "revise", "follow_up_research": [task]}
    provider = growth(critic=[first, ACCEPT])
    root, verdict = run(tmp_path, store, budget, provider)
    assert (root / "model/v2/result.json").exists() and not (root / "model/v3").exists()
    ids = {e["id"] for e in json.loads((root / "evidence.json").read_text())["items"]}
    assert "rate_series__more" in ids
    assert "Current model, version 1" in [p for r, p in provider.prompts if r == "model"][1]


def test_runtime_failure_is_repaired(tmp_path, store, budget):
    broken = growth_model()
    broken["code"] = broken["code"].replace('"ratio": ratio}', '"ratio": ratio / 0}')
    provider = growth(model=[broken, growth_model()])
    _, verdict = run(tmp_path, store, budget, provider)
    assert verdict.status == "conditional_estimate"
    assert "NaN or infinity" in [p for r, p in provider.prompts if r == "model"][1]


def edit(**changes):
    """A proposal with one parameter replaced."""
    proposal = growth_model()
    proposal["spec"]["parameters"][3] = param("noise", **changes)
    return modeling.ModelProposal.model_validate(proposal)


@pytest.mark.parametrize(
    "changes,message",
    [
        (dict(kind="assumption", family="fixed", value=0.1), "cannot be fixed"),
        (dict(kind="assumption", family="uniform", low=0, high=1, uncertainty="aleatory"), "must be epistemic"),
        (dict(kind="evidence", family="fixed", evidence=["ghost"], value=0.1), "does not exist"),
        (dict(kind="evidence", family="fixed", evidence=["leave_share"], value=0.31), "no cited value"),
        (dict(kind="evidence", family="fixed", evidence=["leave_share"], value=0.175), None),
    ],
)
def test_parameter_provenance_is_enforced(tmp_path, store, budget, changes, message):
    root, _ = run(tmp_path, store, budget, growth())
    registry = EvidenceRegistry.model_validate_json((root / "evidence.json").read_text())
    h = modeling.Hypothesis.model_validate_json((root / "hypothesis.json").read_text())
    problems = modeling.validate_proposal(edit(**changes), h, registry)
    assert (message is None and problems == []) or (message and any(message in p for p in problems)), problems


def test_llm_repairs_then_gives_up_and_respects_budget(tmp_path, log):
    good = Scripted(critic=["not json", {"decision": "accept"}, ACCEPT])
    from regret_engine.prompts import CRITIC

    llm = LLM(good, 10_000, log, tmp_path / "calls")
    assert llm.complete("critic", CRITIC, "x", Critique).decision == "accept" and llm.calls == 3
    with pytest.raises(LLMError):
        LLM(Scripted(critic="nope"), 10_000, log, tmp_path / "c2").complete("critic", CRITIC, "x", Critique)
    with pytest.raises(BudgetExceeded):
        LLM(Scripted(critic="nope"), 200, log, tmp_path / "c3").complete("critic", CRITIC, "x", Critique)


def test_file_bridge_reuses_answers(tmp_path):
    bridge = FileBridgeProvider(tmp_path, timeout=1)
    with pytest.raises(LLMError):
        bridge.generate("s", "p")
    request = next((tmp_path / "requests").glob("*.md"))
    (tmp_path / "responses" / f"{request.stem}.json").write_text('{"a": 1}')
    assert bridge.generate("s", "p") == Reply('{"a": 1}')
