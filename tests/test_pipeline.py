"""End-to-end runs with a scripted model and synthetic data, on two unrelated subjects."""

import json
import re
from datetime import date

import numpy as np
import pytest

from regret_engine import modeling
from regret_engine.cli import main
from regret_engine.llm import LLM, BudgetExceeded, FileBridgeProvider, LLMError, Reply
from regret_engine.pipeline import run_experiment
from regret_engine.schemas import Critique, EvidenceRegistry, FramedHypothesis, ModelProposal, ModelRevision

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
    time = data["timeline"]["time"]
    level = 1 + (ratio - 1)[:, None] * (time - time[0]) / (time[-1] - time[0])
    crossed = level >= p["target"][:, None]
    when = np.where(crossed.any(1), time[crossed.argmax(1)], np.inf)
    return {"outcome": ratio >= p["target"], "ratio": ratio, "paths": {"level": level}, "events": {"crossing": when}}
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
    time = data["timeline"]["time"]
    level = np.minimum(left[:, None], time - time[0])
    when = np.where(present, np.inf, time[0] + left)
    return {"outcome": present, "condition": joined, "seasons_stayed": left,
            "paths": {"level": level}, "events": {"crossing": when}}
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


def page_data(root):
    return json.loads(re.search(r"const D = (.*);\n", (root / "lives.html").read_text())[1])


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
        "lives.html",
        "figures/lives.png",
        "figures/probability.png",
        "figures/personal.png",
    ):
        assert (root / name).exists(), name
    report = (root / "report.md").read_text()
    assert "Synthetic test data" in report and "**not given**" in report and "{" not in report.split("## Evidence")[0]
    assert "nan" not in report.lower().split("## model")[0]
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
    data = page_data(root)
    assert data["chance"] is None and data["all"] is None  # the page must not give a number either
    assert verdict.close_call is None


def test_a_close_call_is_shown_wherever_the_verdict_is(tmp_path, store, budget):
    root, verdict = run(tmp_path, store, budget, growth(), inputs={"effort": 1})
    assert verdict.close_call is None and "Close call" not in (root / "report.md").read_text()
    width = loaded_width(root)
    request = json.loads((root / "request.json").read_text())
    request["budget"]["max_world_width"] = width + 0.01  # as if the limit had been just above
    (root / "request.json").write_text(json.dumps(request))
    assert main(["report", str(root)]) == 0
    assert "Close call" in (root / "report.md").read_text() and page_data(root)["close"]


def loaded_width(root):
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    return result.probability_interval_world.width


def test_critique_drives_revision_and_follow_up_research(tmp_path, store, budget):
    issue = {"severity": "major", "location": "x", "problem": "p", "fix": "f"}
    task = {**plan()["tasks"][0], "id": "more"}
    first = {"main_diagnosis": "bad", "issues": [issue], "decision": "revise", "follow_up_research": [task]}
    provider = growth(critic=[first, ACCEPT])
    root, verdict = run(tmp_path, store, budget, provider)
    assert (root / "model/v2/result.json").exists() and not (root / "model/v3").exists()
    ids = {e["id"] for e in json.loads((root / "evidence.json").read_text())["items"]}
    assert "rate_series__more" in ids
    assert "Diagnostics of version 1" in [p for r, p in provider.prompts if r == "revise"][0]


def test_runtime_failure_is_repaired(tmp_path, store, budget):
    broken = growth_model()
    broken["code"] = broken["code"].replace('"ratio": ratio,', '"ratio": ratio / 0,')
    provider = growth(model=[broken, growth_model()])
    _, verdict = run(tmp_path, store, budget, provider)
    assert verdict.status == "conditional_estimate"
    assert "NaN or infinity" in [p for r, p in provider.prompts if r == "revise"][0]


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


def test_lives_agree_with_the_outcome_and_with_theory(tmp_path, store, budget):
    provider = Scripted(frame=hypothesis([], {"seasons": 2}, {"seasons": 5}), plan=plan(), research=research(),
                        model=attrition_model(), critic=ACCEPT)  # fmt: skip
    root, _ = run(tmp_path, store, budget, provider)
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    for scenario, seasons in (("changed", 2), ("actual", 5)):
        r = result.scenarios[scenario]
        event = r.events["crossing"]
        assert abs(event.probability - (1 - r.probability)) < 1e-9  # leaving is the opposite of still being there
        # nothing is uncertain here, so the range is a point, simulated separately: allow three standard errors
        assert event.interval.low - 0.03 <= event.probability <= event.interval.high + 0.03
        # 2018 is the first season, so by 2018 + k at most k + 1 seasons have been survived
        expected = [1 - 0.825 ** min(k + 1, seasons) for k in range(7)]
        assert np.allclose(event.by_time, expected, atol=0.04)
        assert all(len(v) == 7 for v in r.tracks["level"].values())
    page = (root / "lives.html").read_text()
    assert "/*DATA*/null" not in page and '"times":[2018.0' in page


def test_the_page_speaks_plainly(tmp_path, store, budget, capsys):
    frame = hypothesis([personal("effort")], {"start": 2018, "opens_it": 1}, {"start": 2021, "opens_it": 0})
    frame["scenarios"][0]["description"] = "You go. The level_up date is fixed because opens_it is 1."
    frame["scenarios"][1]["title"] = "You stay"
    frame["events"][0].update(told="You cross the line.", untold="You never cross the line.")
    frame["outcome_told"] = "you end higher."
    root, _ = run(tmp_path, store, budget, growth(frame=frame))
    page = page_data(root)
    assert [s["title"] for s in page["scenarios"]] == ["Changed", "You stay"]
    assert page["scenarios"][0]["description"] == "You go."  # how a scenario is coded is no concern of the reader
    assert page["events"][0]["told"] == "You cross the line" and page["told"] == "you end higher"
    assert page["tracks"][0]["title"] == "Level" and page["synthetic"] is True
    assert main(["report", str(root)]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith("lives.html")


@pytest.mark.parametrize(
    "old,new,message",
    [
        ('"events": {"crossing": when}', '"events": {}', "events has"),
        ('{"level": level}', '{"level": level[:, 1:]}', "expected (4000, 7)"),
        ('{"crossing": when}', '{"crossing": when * np.nan}', "use inf for never"),
    ],
)
def test_malformed_lives_are_sent_back(tmp_path, store, budget, old, new, message):
    broken = growth_model()
    assert old in broken["code"]
    broken["code"] = broken["code"].replace(old, new)
    provider = growth(model=[broken, growth_model()])
    _, verdict = run(tmp_path, store, budget, provider)
    assert verdict.status == "conditional_estimate"
    assert message in [p for r, p in provider.prompts if r == "revise"][0]


def test_interview_feeds_the_framing_and_stays_out_of_research(tmp_path, store, budget):
    ask = {"questions": [{"question": "How hard did you try?", "why": "effort"}]}
    frame = hypothesis([personal("effort", 1.1)], {"start": 2018}, {"start": 2021})
    frame["personal_inputs"][0]["stated_as"] = "about 1.1 of normal"
    provider = growth(frame=frame, interview=[ask, {"questions": []}])
    root, verdict = run(tmp_path, store, budget, provider, answer=lambda turn: ["About 1.1 of normal, I think"])
    assert json.loads((root / "hypothesis.json").read_text())["personal_inputs"][0]["value"] == 1.1
    assert verdict.status == "estimate"
    assert "Answer: About 1.1" in next(p for r, p in provider.prompts if r == "frame")
    assert not any("1.1 of normal" in p for r, p in provider.prompts if r in ("plan", "research"))


def test_skipping_every_question_ends_the_interview(tmp_path, store, budget):
    provider = growth(interview={"questions": [{"question": "q", "why": "w"}]})
    run(tmp_path, store, budget, provider, answer=lambda turn: [""])
    assert sum(r == "interview" for r, _ in provider.prompts) == 1


def test_experiments_from_before_life_paths_still_load():
    old = hypothesis([], {"a": 1}, {"a": 2})
    for key in ("timeline", "tracks", "events"):
        del old[key]
    assert modeling.Hypothesis.model_validate(old).tracks == []
    with pytest.raises(ValueError):
        FramedHypothesis.model_validate(old)


def test_revision_edits_only_what_it_names():
    current = ModelProposal.model_validate(growth_model())
    change = {
        "code_edits": [{"old": "rng.normal(0, 1, n)", "new": "rng.standard_normal(n)"}],
        "set_parameters": [param("noise", "assumption", "uniform", low=0.1, high=0.2)],
        "changes": ["c"],
    }
    after = ModelRevision.model_validate(change).apply(current)
    assert "standard_normal" in after.code and after.spec.metrics == current.spec.metrics
    assert [p.name for p in after.spec.parameters] == [p.name for p in current.spec.parameters]
    assert after.spec.parameters[3].distribution.args == {"low": 0.1, "high": 0.2}
    assert "normal(0, 1, n)" in current.code
    for bad in ({"code_edits": [{"old": "p[", "new": ""}]}, {"drop_parameters": ["ghost"]}):
        with pytest.raises(ValueError):
            ModelRevision.model_validate({**bad, "changes": []}).apply(current)


def test_revision_that_does_not_fit_is_sent_back(tmp_path, store, budget):
    broken = growth_model()
    broken["code"] = broken["code"].replace('"ratio": ratio,', '"ratio": ratio / 0,')
    fix = {"code_edits": [{"old": "ratio / 0", "new": "ratio"}], "changes": ["no division"]}
    miss = {"code_edits": [{"old": "not there", "new": ""}], "changes": []}
    provider = growth(model=broken, revise=[miss, fix])
    root, verdict = run(tmp_path, store, budget, provider)
    assert verdict.status == "conditional_estimate"
    asked = [p for r, p in provider.prompts if r == "revise"]
    assert len(asked) == 2 and "occurs 0 times" in asked[1]
    assert json.loads((root / "simulation/changes.json").read_text()) == ["no division"]


def test_too_many_parameters_are_refused(tmp_path, store, budget):
    root, _ = run(tmp_path, store, budget, growth())
    registry = EvidenceRegistry.model_validate_json((root / "evidence.json").read_text())
    h = modeling.Hypothesis.model_validate_json((root / "hypothesis.json").read_text())
    model = growth_model()
    model["spec"]["parameters"] += [param(f"x{k}", "assumption", "uniform", low=0, high=1) for k in range(60)]
    problems = modeling.validate_proposal(ModelProposal.model_validate(model), h, registry)
    assert any("65 parameters" in p for p in problems)


def test_unaffordable_revision_leaves_the_reviewed_model(tmp_path, store, budget):
    issue = {"severity": "major", "location": "x", "problem": "p", "fix": "f"}
    provider = growth(critic={"main_diagnosis": "bad", "issues": [issue], "decision": "revise"})
    tight = budget.model_copy(update={"tokens": 1000, "research_token_share": 0.9, "review_token_share": 0.5})
    root, verdict = run(tmp_path, store, tight, provider)
    assert not (root / "model/v2").exists() and "never reviewed" not in " ".join(verdict.reasons)
    assert "review budget ran out" in (root / "report.md").read_text()


def test_work_is_shared_without_changing_the_answers():
    from regret_engine.runner import spread

    tasks = [lambda k=k: k * k for k in range(11)]
    assert spread(tasks, 4) == spread(tasks, 1) == [k * k for k in range(11)]
    with pytest.raises(ValueError, match="ZeroDivisionError"):
        spread([lambda: 1, lambda: 1 / 0], 2)


def asking_model():
    """The growth model with its effort turned from a personal input into an assumption the person can narrow."""
    model = growth_model()
    model["spec"]["parameters"][2] = param("effort", "assumption", "uniform", low=0.5, high=1.5) | {
        "ask": {
            "question": "How hard do you usually try?",
            "choices": [
                {"answer": "Hardly", "up_to": 0.8},
                {"answer": "Normally", "up_to": 1.2},
                {"answer": "Very", "up_to": None},
            ],
        }
    }
    return model


def asking(**kw):
    return growth(frame=hypothesis([], {"start": 2018}, {"start": 2021}), model=asking_model(), **kw)


def test_unknown_only_the_person_can_settle_is_shown_by_answer(tmp_path, store, budget, capsys):
    root, verdict = run(tmp_path, store, budget, asking())
    assert verdict.status == "conditional_estimate" and "How hard do you usually try?" in verdict.reasons[0]
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    choices = result.answers[0].choices
    assert [round(c.share, 1) for c in choices] == [0.3, 0.4, 0.3]
    assert choices[0].probability < choices[1].probability < choices[2].probability
    # the answers are parts of one assumption, so together they give the overall probability
    whole = sum(c.share * c.probability for c in choices)
    assert abs(whole - result.scenarios["changed"].probability) < 1e-9
    report = (root / "report.md").read_text()
    assert "| 3 | Very |" in report
    # the page combines answers from every saved life, so one answer alone must agree with the engine
    page = page_data(root)
    hit, of = page["all"]["hit"], page["all"]["of"][0]
    for k, choice in enumerate(choices):
        mine = [int(h) for h, a in zip(hit, of, strict=True) if int(a) == k]
        assert abs(np.mean(mine) - choice.probability) < 0.05 and page["questions"][0]["chance"][k][0] == choice.probability
    capsys.readouterr()
    assert main(["rerun", str(root), "--answer", "effort=3"]) == 0
    now = float(capsys.readouterr().out.split("before, ")[1].split()[0])
    assert abs(now - choices[2].probability) < 0.03
    assert main(["rerun", str(root), "--answer", "effort=4"]) == 1 and "effort=2  Normally" in capsys.readouterr().err


def test_answering_narrows_the_result_and_the_report_can_be_rebuilt(tmp_path, store, budget):
    seen = []

    def choose(parameters):
        seen.extend(p.name for p in parameters)
        return {"effort": 2}

    root, verdict = run(tmp_path, store, budget, asking(), choose=choose)
    assert seen == ["effort"] and verdict.status == "estimate"
    result = modeling.SimulationResult.model_validate_json((root / "simulation/result.json").read_text())
    assert result.answers == [] and result.scenarios["changed"].probability > 0.8
    original = (root / "report.md").read_text()
    assert "How hard do you usually try? **Very**" in original
    assert main(["report", str(root)]) == 0 and (root / "report.md").read_text() == original


def test_wide_ignorance_about_the_world_still_refuses_despite_a_question(tmp_path, store, budget):
    model = asking_model()
    model["spec"]["parameters"].append(param("mystery", "assumption", "uniform", low=0.2, high=3))
    model["code"] = model["code"].replace('* p["effort"]', '* p["effort"] * p["mystery"]')
    provider = asking()
    provider.replies["model"] = model
    assert run(tmp_path, store, budget, provider)[1].status == "insufficient_evidence"


def test_questions_only_for_continuous_assumptions_with_real_answers(tmp_path, store, budget):
    ask = asking_model()["spec"]["parameters"][2]["ask"]
    for bad in (param("x", "definition", "fixed", value=1), param("x", "assumption", "bernoulli", prob=0.5)):
        with pytest.raises(ValueError, match="only an assumption"):
            modeling.Parameter.model_validate(bad | {"ask": ask})
    root, _ = run(tmp_path, store, budget, asking())
    registry = EvidenceRegistry.model_validate_json((root / "evidence.json").read_text())
    h = modeling.Hypothesis.model_validate_json((root / "hypothesis.json").read_text())
    model = asking_model()
    model["spec"]["parameters"][2]["ask"]["choices"][0]["up_to"] = 0.1  # below the whole range
    problems = modeling.validate_proposal(ModelProposal.model_validate(model), h, registry)
    assert any("at least 3%" in p for p in problems)


def test_a_new_run_can_reuse_evidence_and_continue_the_model(tmp_path, store, budget):
    first, _ = run(tmp_path, store, budget, growth())
    before = {p: p.read_bytes() for p in first.rglob("*") if p.is_file()}
    provider = growth()
    again = tmp_path / "again"
    run_experiment("synthetic?", again, provider, budget, as_of=date(2024, 1, 1), quiet=True, reuse=first)
    assert (again / "documents").exists() and (again / "report.md").exists()
    assert {r for r, _ in provider.prompts} == {"revise", "critic"}
    assert (again / "model/v2/result.json").exists() and not (first / "model/v2").exists()
    assert before == {p: p.read_bytes() for p in first.rglob("*") if p.is_file()}


def test_accepted_model_that_fails_its_checks_gets_another_round(tmp_path, store, budget):
    failing = growth_model()
    failing["spec"]["checks"][0] |= {"low": 50, "high": 60}
    fixed = {"checks": growth_model()["spec"]["checks"], "changes": ["c"]}
    root, verdict = run(tmp_path, store, budget, growth(model=failing, revise=fixed))
    assert (root / "model/v2").exists() and verdict.status == "conditional_estimate"
