"""The 90% range of the probability, checked against exact answers."""

import numpy as np
import pytest

from regret_engine import runner
from regret_engine.config import Budget
from regret_engine.pipeline import with_close_call
from regret_engine.schemas import SimulationResult, Verdict

from .test_calibration import MODEL, job


def ranges(tmp_path, model=MODEL, **kw):
    j = job(tmp_path, **{"outer": 2000, "inner": 100} | kw)
    del j["facts"]
    (tmp_path / "model.py").write_text(model)
    return runner.run(j, tmp_path)[0]


def test_the_range_is_right_and_steady(tmp_path):
    """For one person the chance is cdf(trait), which is uniform, so the exact range is 5% to 95%."""
    for seed in range(1, 6):
        got = ranges(tmp_path, seed=seed)["probability_interval_all"]
        assert abs(got["low"] - 0.05) < 0.02 and abs(got["high"] - 0.95) < 0.02


def test_a_difference_that_is_only_noise_has_no_range(tmp_path):
    """Both paths have the same chance for everyone; only their luck differs."""
    got = ranges(tmp_path)["difference_intervals"]["actual"]
    assert got["high"] - got["low"] < 0.04  # 0.13 if the noise were left in


def test_a_rare_condition_gets_more_lives_per_person(tmp_path):
    rare = MODEL.replace('"x": x,', '"x": x, "condition": rng.random(n) < 0.1,')
    result = ranges(tmp_path, rare)
    assert result["inner"] > 900 and result["outer"] * result["inner"] <= 210_000
    got = result["probability_interval_all"]
    assert abs(got["low"] - 0.05) < 0.04 and abs(got["high"] - 0.95) < 0.04


def test_metrics_may_be_left_out_of_runs_that_do_not_report_them(tmp_path):
    lean = MODEL.replace("    return {", """    if not scenario["report"]:
        return {"outcome": x > 0, "paths": {"level": x[:, None] * data["timeline"]["time"]}, "events": {"up": when}}
    return {""")
    assert ranges(tmp_path, lean) == ranges(tmp_path)
    with pytest.raises(ValueError, match="simulate\\(\\) returned"):  # the runs that do report need them all
        ranges(tmp_path, lean.replace("if not", "if"))


@pytest.mark.parametrize(
    "old,new,what",
    [
        ('"outcome": x > 0', '"outcome": x > (0 if scenario["report"] else 0.1)', "outcome"),
        ("np.where(x > 0, 0.5,", 'np.where(x > 0, 0.5 if scenario["report"] else 1,', "event:up"),
        ("luck, other =", 'rng.random(0 if scenario["report"] else 1)\n    luck, other =', "track:level"),
    ],
)
def test_leaving_metrics_out_must_not_change_a_life(tmp_path, old, new, what):
    with pytest.raises(ValueError, match=f"{what} in changed changes with scenario"):
        ranges(tmp_path, MODEL.replace(old, new))


def test_blocks_are_put_back_in_order(tmp_path):
    j = job(tmp_path)
    engine = runner.Engine(j, tmp_path)
    got = runner.gather([task() for task in runner.nested(engine, [1], 450, 100)])["changed"]["outcome"]
    trait = engine.parameters([1, 10], 450)["trait"]
    assert np.corrcoef(got, trait)[0, 1] > 0.9


@pytest.mark.parametrize(
    "width,status,reasons,close",
    [
        (0.57, "conditional_estimate", 1, "there would be no estimate"),
        (0.62, "insufficient_evidence", 1, "there would be an estimate"),
        (0.62, "insufficient_evidence", 2, None),  # something else blocks it as well
        (0.58, "insufficient_evidence", 1, None),  # blocked for another reason
        (0.50, "estimate", 1, None),
        (0.70, "insufficient_evidence", 1, None),
    ],
)
def test_a_verdict_near_the_limit_is_called_close(tmp_path, width, status, reasons, close):
    result = SimulationResult.model_validate(ranges(tmp_path, outer=60) | {
        "probability_interval_world": {"low": 0.2, "high": 0.2 + width}})  # fmt: skip
    got = with_close_call(Verdict(status=status, reasons=["x"] * reasons), result, Budget())
    assert (got.close_call is None) if close is None else close in got.close_call
    assert got.status == status
