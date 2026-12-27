"""The simulated lives themselves: plots of many paths, a few lives told step by step, and a page to explore them."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .runner import CHUNK
from .schemas import Hypothesis, SimulationResult, Verdict

SHOWN = 150  # paths per scenario in the plots; the quantiles use every simulated life
DRAWN = 500  # paths per scenario in lives.html


def _year(value: float) -> str:
    return f"{value:.1f}"


def number(value: float) -> str:
    """Four digits that matter, written out in full."""
    return f"{float(f'{value:.4g}'):,.10g}"


def load_samples(root: Path, calibrated: bool) -> dict[str, np.ndarray]:
    """Saved arrays, of all lives or only of those like the real one."""
    saved = np.load(root / "simulation" / "result_samples.npz")
    if calibrated:
        return {k[6:]: saved[k] for k in saved.files if k.startswith("like__")}
    return {k: saved[k] for k in saved.files if not k.startswith("like__")}


def load_lives(samples: dict[str, np.ndarray], hypothesis: Hypothesis) -> dict[str, dict[str, np.ndarray]]:
    """Scenario -> saved arrays, cut to the lives that meet the condition in every scenario, so indexes line up."""
    names = [s.name for s in hypothesis.scenarios]
    count = min(len(samples[f"{s}__track:{t.name}"]) for s in names for t in hypothesis.tracks)
    kept = np.all([samples[f"{s}__condition"][:count] for s in names], axis=0)
    keys = [f"track:{t.name}" for t in hypothesis.tracks] + [f"event:{e.name}" for e in hypothesis.events]
    lives = {s: {k: samples[f"{s}__{k}"][:count][kept] for k in [*keys, "outcome"]} for s in names}
    lives["answers"] = {k[8:]: samples[k][:count][kept] for k in samples if k.startswith("answer__")}
    return lives


def path_figure(axes, hypothesis, result: SimulationResult, lives, colours, label):
    """Rows are tracks, columns are scenarios."""
    now = hypothesis.as_of_year
    for row, track in zip(axes, hypothesis.tracks, strict=True):
        shown = [lives[s.name][f"track:{track.name}"][:SHOWN] for s in hypothesis.scenarios]
        # One extreme life must not flatten all the others.
        pooled = np.concatenate([x.ravel() for x in shown])
        low, high = np.quantile(pooled, [0.005, 0.995])
        pad = 0.05 * ((high - low) or 1)
        for k, (ax, scenario, paths) in enumerate(zip(row, hypothesis.scenarios, shown, strict=True)):
            ax.plot(result.timeline, paths.T, color=colours[k], lw=0.6, alpha=0.22)
            q = result.scenarios[scenario.name].tracks[track.name]
            ax.plot(result.timeline, q["q50"], color="#191919", lw=2)
            for edge in ("q05", "q95"):
                ax.plot(result.timeline, q[edge], color="#191919", lw=1, ls=(0, (4, 3)))
            if now and result.timeline[0] < now < result.timeline[-1]:
                ax.axvline(now, color="#666666", lw=0.8)
                ax.annotate("now", (now, 1), xycoords=("data", "axes fraction"), xytext=(3, -9),
                            textcoords="offset points", fontsize=8, color="#666666")  # fmt: skip
            if result.calibrated and scenario.name == result.calibration.scenario:
                real = [f for f in result.calibration.facts if f.name == track.name]
                (rings,) = ax.plot([f.time for f in real], [f.value for f in real], "o", ms=7, mfc="white", mec="#191919", mew=2,
                                   clip_on=False, zorder=5)  # fmt: skip
                rings.set_in_layout(False)  # or an unclipped ring at the edge squeezes the panels
            ax.set_ylim(low - pad, high + pad)
            ax.set_xlim(result.timeline[0], result.timeline[-1])
            ax.xaxis.set_major_locator(_whole_years())
            ax.xaxis.set_major_formatter("{x:.0f}")
            ax.grid(axis="y", color="#e7e7e7")
            ax.set_title(label(scenario.name), fontsize=9, color="#191919", loc="left")
        row[0].set_ylabel(f"{label(track.name)}\n({track.unit})", fontsize=8)


def _whole_years():
    from matplotlib.ticker import MaxNLocator

    return MaxNLocator(5, integer=True)


def tell(hypothesis: Hypothesis, times: list[float], life: dict[str, np.ndarray], i: int) -> str:
    """One life in words, straight from the simulated numbers."""
    happened = sorted((float(life[f"event:{e.name}"][i]), e.name.replace("_", " ")) for e in hypothesis.events)
    steps = [f"{_year(when)} {what}" for when, what in happened if np.isfinite(when)] or ["none of the events"]
    ends = [f"{t.name.replace('_', ' ')} {number(life[f'track:{t.name}'][i][-1])} {t.unit}" for t in hypothesis.tracks]
    return f"{'; '.join(steps)}. In {_year(times[-1])}: {', '.join(ends)}."


def typical_lives(hypothesis: Hypothesis, lives) -> list[tuple[str, int]]:
    """A low, a middle and a high life by the first track at the end, in the scenario asked about."""
    final = lives[hypothesis.counterfactual.name][f"track:{hypothesis.tracks[0].name}"][:, -1]
    order = np.argsort(final, kind="stable")
    return [(name, int(order[int(q * (len(order) - 1))])) for name, q in (("low", 0.1), ("middle", 0.5), ("high", 0.9))]


def _label(name: str) -> str:
    text = name.replace("_", " ")
    return text[0].upper() + text[1:]


def _plain(text: str, hypothesis: Hypothesis) -> str:
    """Text for the person: no variable names, and no sentences about how the scenarios are coded."""
    settings = {k for s in hypothesis.scenarios for k in s.settings if "_" in k}
    kept = " ".join(x for x in re.split(r"(?<=[.!?])\s+", text) if not settings & set(re.findall(r"\w+", x)))
    for x in (*hypothesis.tracks, *hypothesis.events, *hypothesis.scenarios):
        if "_" in x.name:
            kept = re.sub(rf"\b{x.name}\b", x.name.replace("_", " "), kept)
    return kept


def _everyone(hypothesis: Hypothesis, samples, asked: list[str], worth: float) -> dict:
    """Outcome and answers of every saved life, one digit each, so the page can combine answers."""
    name = hypothesis.counterfactual.name
    kept = samples[f"{name}__condition"].astype(bool)

    def digits(values) -> str:
        return "".join(str(int(v)) for v in values[kept])

    return {"hit": digits(samples[f"{name}__outcome"]), "of": [digits(samples[f"answer__{a}"]) for a in asked], "worth": worth}


def write_explorer(root: Path, hypothesis: Hypothesis, result: SimulationResult, samples, verdict: Verdict,
                   asked: dict, synthetic: bool) -> None:  # fmt: skip
    """A single self-contained page: lives unfold one at a time and pile up, each person shown on every path."""
    h, lives = hypothesis, load_lives(samples, hypothesis)

    def short(x) -> float | None:
        return float(f"{x:.3g}") if np.isfinite(x) else None

    def date(x) -> float | None:
        return round(float(x), 2) if np.isfinite(x) else None

    def sentence(text: str | None) -> str | None:
        return text.strip().rstrip(".") if text else None

    # Without a verdict there is no probability to show, not even for one answer.
    answerable = verdict.status != "insufficient_evidence"
    spread = result.probability_interval_all
    order = {t.name: k for k, t in enumerate(h.tracks)}
    worth = min(1.0, result.calibration.effective / CHUNK) if result.calibrated else 1.0
    data = {
        "question": h.question,
        "outcome": _plain(h.outcome, h),
        "told": sentence(h.outcome_told),
        "condition": h.population_condition,
        "synthetic": synthetic,
        "chance": [result.scenarios[result.primary].probability, spread.low, spread.high] if answerable else None,
        "close": verdict.close_call is not None,
        "times": [round(t, 3) for t in result.timeline],
        "now": h.as_of_year,
        "tracks": [
            {"title": t.title or _label(t.name), "description": _plain(t.description, h), "unit": t.unit} for t in h.tracks
        ],
        "events": [
            {
                "told": sentence(e.told) or _label(e.name),
                "untold": sentence(e.untold),
                "description": _plain(e.description, h),
            }
            for e in h.events
        ],
        "primary": next(k for k, s in enumerate(h.scenarios) if s.name == result.primary),
        "real": next(s.title or _label(s.name) for s in h.scenarios if s.name == result.calibration.scenario)
        if result.calibrated else None,
        "questions": [
            {
                "question": asked[a.parameter].question,
                "answers": [c.answer for c in asked[a.parameter].choices],
                "chance": [
                    [c.probability, c.interval.low, c.interval.high]
                    if answerable and c.interval and c.probability is not None else None
                    for c in a.choices
                ],
                "of": [int(x) for x in lives["answers"][a.parameter][:DRAWN]],
            }
            for a in result.answers
        ],
        "all": _everyone(h, samples, [a.parameter for a in result.answers], worth) if answerable and result.answers else None,
        "scenarios": [
            {
                "title": s.title or _label(s.name),
                "description": _plain(s.description, h),
                "real": [
                    [order[f.name], f.time, f.value] for f in result.calibration.facts if f.value is not None
                ] if result.calibrated and s.name == result.calibration.scenario else [],
                "chance": [
                    [v.probability, v.interval.low, v.interval.high]
                    for v in (result.scenarios[s.name].events[e.name] for e in h.events)
                ],
                "paths": [
                    [[short(x) for x in row] for row in lives[s.name][f"track:{t.name}"][:DRAWN]] for t in h.tracks
                ],
                "when": [[date(x) for x in lives[s.name][f"event:{e.name}"][:DRAWN]] for e in h.events],
                "hit": [int(x) for x in lives[s.name]["outcome"][:DRAWN]],
            }
            for s in h.scenarios
        ],
    }  # fmt: skip
    page = (Path(__file__).parent / "lives.html").read_text()
    text = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    (root / "lives.html").write_text(page.replace("/*DATA*/null", text))
