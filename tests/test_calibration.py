"""Real-life facts: simulated lives are kept only if they went alike. Checked against exact answers."""

import json
import re
from datetime import date

import numpy as np
import pytest
from scipy import stats

from regret_engine import runner
from regret_engine.cli import main
from regret_engine.pipeline import run_experiment
from regret_engine.schemas import Fact, FramedHypothesis, SimulationResult

from .conftest import hypothesis, personal
from .test_pipeline import asking, growth, run

# A trait plus luck: the real path shows level = trait + luck at time 1, the other path pays off if the trait is high.
MODEL = """
import numpy as np
def simulate(rng, n, p, data, scenario):
    luck, other = rng.standard_normal(n), rng.standard_normal(n)
    x = p["trait"] + (luck if scenario["real"] else other) * p["scale"]
    when = np.where(x > 0, 0.5, np.inf)
    return {"outcome": x > 0, "x": x, "paths": {"level": x[:, None] * data["timeline"]["time"]}, "events": {"up": when}}
"""
SEEN = 1.0


def job(tmp_path, *facts, **kw):
    (tmp_path / "model.py").write_text(MODEL)

    def parameter(name, dist, ask=None):
        return {"name": name, "kind": "assumption", "uncertainty": "epistemic", "distribution": dist, "ask": ask}

    return {
        "model": "model.py", "data": {}, "correlations": [], "metrics": ["x"], "checks": [],
        "parameters": [parameter("trait", {"family": "normal", "args": {"mean": 0, "sd": 1}}),
                       parameter("scale", {"family": "fixed", "args": {"value": 1}})],
        "scenarios": {"changed": {"real": 0}, "actual": {"real": 1}}, "primary": "changed",
        "timeline": [0, 0.5, 1], "tracks": ["level"], "events": ["up"],
        "seed": 1, "n": 4000, "outer": 200, "inner": 200, "keep": 5000, "keep_lives": 1000,
        "facts": {"scenario": "actual", "now": 1.0, "facts": list(facts)},
    } | kw  # fmt: skip


def level(value, time=1.0):
    return {"name": "level", "time": time, "value": value, "happened": None}


def up(happened, time=None):
    return {"name": "up", "time": time, "value": None, "happened": happened}


def test_matches_the_exact_posterior(tmp_path):
    result, samples = runner.run(job(tmp_path, level(SEEN)), tmp_path)
    c = result["calibration"]
    fact = c["facts"][0]
    # Known in closed form: trait ~ N(0,1), seen = trait + N(0,1) + the allowed gap.
    noise = 1 + fact["tolerance"] ** 2
    mean, sd = SEEN / (1 + noise), np.sqrt(noise / (1 + noise))
    exact = stats.norm.cdf(mean / np.sqrt(1 + sd**2))
    assert c["problem"] is None and abs(c["scenarios"]["changed"]["probability"] - exact) < 0.02
    assert abs(result["scenarios"]["changed"]["probability"] - 0.5) < 0.03  # without the fact
    # For one person the chance is cdf(trait), so its 90% range follows from the 5th and 95th percentile of the trait.
    low, high = stats.norm.cdf(mean + sd * stats.norm.ppf([0.05, 0.95]))
    got = c["probability_interval_all"]
    assert abs(got["low"] - low) < 0.06 and abs(got["high"] - high) < 0.04
    assert abs(fact["share"] - stats.norm.cdf(SEEN / np.sqrt(2))) < 0.02
    assert abs(np.median(samples["like__actual__track:level"][:, -1]) - SEEN) < 0.1


@pytest.mark.parametrize("seen", [-1, 2.5, 4])
def test_the_range_is_right_for_common_and_rare_lives(tmp_path, seen):
    got = runner.run(job(tmp_path, level(seen), inner=500), tmp_path)[0]["calibration"]
    noise = 1 + got["facts"][0]["tolerance"] ** 2
    mean, sd = seen / (1 + noise), np.sqrt(noise / (1 + noise))
    low, high = stats.norm.cdf(mean + sd * stats.norm.ppf([0.05, 0.95]))
    assert abs(got["probability_interval_all"]["low"] - low) < 0.06
    assert abs(got["probability_interval_all"]["high"] - high) < 0.03


def test_the_range_with_the_persons_own_unknowns_held(tmp_path):
    """x = trait + more + luck. With the trait held, only `more` is unknown, and the fact says more about it."""
    j = job(tmp_path, level(SEEN), inner=500)
    (tmp_path / "model.py").write_text(MODEL.replace('p["trait"] +', 'p["trait"] + p["more"] +'))
    j["parameters"].append({**j["parameters"][0], "name": "more"})
    j["parameters"][0]["kind"] = "personal"
    c = runner.run(j, tmp_path)[0]["calibration"]
    noise = 1 + c["facts"][0]["tolerance"] ** 2
    held = SEEN / (2 + noise)
    mean, sd = (SEEN - held) / (1 + noise), np.sqrt(noise / (1 + noise))
    low, high = stats.norm.cdf(held + mean + sd * stats.norm.ppf([0.05, 0.95]))
    world, everything = c["probability_interval_world"], c["probability_interval_all"]
    assert abs(world["low"] - low) < 0.06 and abs(world["high"] - high) < 0.04
    assert world["high"] - world["low"] < everything["high"] - everything["low"]


def test_events_and_dates_count(tmp_path):
    yes = runner.run(job(tmp_path, up(True)), tmp_path)[0]["calibration"]
    no = runner.run(job(tmp_path, up(False)), tmp_path)[0]["calibration"]
    # P(both sums positive) for two variables with correlation 1/2 is 1/3, so 2/3 given one of them
    assert abs(yes["scenarios"]["changed"]["probability"] - 2 / 3) < 0.02
    assert abs(no["scenarios"]["changed"]["probability"] - 1 / 3) < 0.02
    assert yes["scenarios"]["actual"]["probability"] == 1 and no["scenarios"]["actual"]["probability"] == 0
    assert abs(yes["facts"][0]["share"] - 0.5) < 0.02


def test_a_life_the_model_never_produces_is_reported(tmp_path):
    result, samples = runner.run(job(tmp_path, level(40.0)), tmp_path)
    c = result["calibration"]
    assert "went like the real one" in c["problem"] and "scenarios" not in c and not any("like" in k for k in samples)
    assert SimulationResult.model_validate(result).shown.scenarios["changed"].probability < 0.6


def test_simulation_noise_does_not_widen_the_range():
    rng = np.random.default_rng(0)
    true = rng.uniform(0.4, 0.6, 4000)
    noisy = true + rng.normal(0, 0.1, 4000)
    assert abs(runner.steady(noisy, np.full(4000, 0.01)).std() / true.std() - 1) < 0.1
    assert noisy.std() > 1.8 * true.std()


def loaded(root):
    return SimulationResult.model_validate_json((root / "simulation/result.json").read_text())


def test_facts_reach_the_simulation_but_no_model_prompt(tmp_path, store, budget):
    words = "today my level is at 1.23456"
    frame = hypothesis([personal("effort")], {"start": 2018}, {"start": 2021}) | {
        "real": "actual",
        "facts": [{"name": "level", "time": 2023.5, "value": 1.23456, "stated_as": words},
                  {"name": "crossing", "happened": True, "stated_as": "I crossed it"}],
    }  # fmt: skip
    provider = growth(frame=frame)
    root, verdict = run(tmp_path, store, budget, provider, context=f"Well, {words}.")
    assert all("1.23456" not in prompt for role, prompt in provider.prompts if role != "frame")
    saved = json.loads((root / "hypothesis.json").read_text())
    assert [f["name"] for f in saved["facts"]] == ["level"]  # the second was never said
    c = loaded(root).calibration
    assert c.problem is None and c.scenario == "actual"
    # effort drives both paths, so knowing where one led must narrow the other
    assert c.probability_interval_all.width < loaded(root).probability_interval_all.width
    report = (root / "report.md").read_text()
    assert "Checked against your real life" in report and "People like you" in report
    page = json.loads(re.search(r"const D = (.*);\n", (root / "lives.html").read_text())[1])
    assert page["real"] == "Actual" and page["scenarios"][1]["real"] == [[0, 2023.5, 1.23456]] and page["scenarios"][0]["real"] == []
    assert main(["report", str(root)]) == 0 and (root / "report.md").read_text() == report
    assert main(["rerun", str(root)]) == 0  # identical, calibration included


def test_facts_on_the_command_line(tmp_path, store, budget, capsys):
    root, _ = run(tmp_path, store, budget, asking())
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert main(["rerun", str(root), "--fact", "level@2023=1.2", "--fact", "crossing=no"]) == 0
    printed = capsys.readouterr().out
    assert "level at 2023.5: really 1.2" in printed and "crossing: really no" in printed and "went like" in printed
    assert main(["rerun", str(root), "--fact", "level=90"]) == 0 and "are needed" in capsys.readouterr().out
    for wrong, why in (("speed=1", "not a track or event"), ("level=high", "expected a number"), ("level@2031=1", "not happened yet")):
        assert main(["rerun", str(root), "--fact", wrong]) == 1
        assert why in capsys.readouterr().err
    assert files == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_a_life_that_does_not_fit_blocks_the_answer(tmp_path, store, budget):
    first, _ = run(tmp_path, store, budget, asking())
    root, budget.model_rounds = tmp_path / "again", 0
    fact = Fact(name="level", time=2023.5, value=90, stated_as="s")
    verdict = run_experiment(
        "synthetic?", root, asking(), budget, as_of=date(2024, 1, 1), quiet=True, reuse=first, facts=[fact]
    )
    assert verdict.status == "insufficient_evidence" and "does not fit the real life" in verdict.reasons[0]
    assert "**No match.**" in (root / "report.md").read_text()


def test_a_finished_run_survives_trouble_with_the_facts(tmp_path, store, budget, monkeypatch):
    from regret_engine import pipeline
    from regret_engine.sandbox import SandboxError

    first, _ = run(tmp_path, store, budget, asking())

    def fail(*_):
        raise SandboxError("took too long")

    monkeypatch.setattr(pipeline, "execute", fail)
    root, budget.model_rounds = tmp_path / "again", 0
    fact = Fact(name="level", time=2023.5, value=1.2, stated_as="s")
    run_experiment("synthetic?", root, asking(), budget, as_of=date(2024, 1, 1), quiet=True, reuse=first, facts=[fact])
    report = (root / "report.md").read_text()
    assert "could not be used: took too long" in report and loaded(root) == loaded(first)
    assert main(["report", str(root)]) == 0 and (root / "report.md").read_text() == report


@pytest.mark.parametrize(
    "fact, message",
    [
        ({"name": "level", "value": 1}, "needs time and value"),
        ({"name": "crossing", "value": 1}, "needs 'happened'"),
        ({"name": "level", "value": 1, "time": 1990}, "outside the timeline"),
        ({"name": "other", "value": 1}, "not a track or event"),
    ],
)
def test_facts_must_fit_the_framing(fact, message):
    frame = hypothesis([], {"start": 1}, {"start": 2}) | {"facts": [fact | {"stated_as": "s"}]}
    with pytest.raises(ValueError, match=message):
        FramedHypothesis.model_validate(frame)


def test_questions_about_the_real_path_can_be_answered_or_skipped(monkeypatch, capsys):
    from regret_engine import cli

    h = FramedHypothesis.model_validate(hypothesis([], {"start": 1}, {"start": 2}) | {"real": "actual"})
    replies = iter(["lots", "3.5", ""])
    monkeypatch.setattr("builtins.input", lambda: next(replies))
    cli._ask(h)
    assert [(f.name, f.value) for f in h.facts] == [("level", 3.5)] and "expected a number" in capsys.readouterr().err
