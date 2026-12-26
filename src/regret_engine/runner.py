"""Monte Carlo harness. Runs inside the sandbox and is copied next to every model it executes.

Depends only on NumPy and SciPy, so an experiment can be re-run without the rest of the engine:

    python simulation/runner.py simulation/job.json result.json

The model file defines
    simulate(rng, n, p, data, scenario) -> {"outcome": bool[n], "condition": bool[n] (optional), <metric>: float[n],
        "paths": {<track>: float[n, times]}, "events": {<event>: float[n], the time it happens or inf}}
        scenario["report"] is true only in the runs whose metrics are reported; in the others they may be left out
    estimate(rng, n, data) -> {<estimated parameter>: float[n]}        (only if some parameters are estimated)
"""

import csv
import importlib.util
import json
import os
import pickle
import sys

import numpy as np
from scipy import stats

CHUNK = 20_000
# Real-life facts: how alike a simulated life must be, and how hard to look for such lives.
ALIKE = 0.1  # typical gap allowed, as a share of the simulated 5-95% spread
ROUNDED = 0.02  # people state their own numbers to about this precision
DATED = 0.5  # typical gap in years allowed for a dated event
FEWEST, ENOUGH, MOST = 400, 4000, 60  # effective matches needed, matches wanted, batches of CHUNK lives tried at most
QUANTILES = {"q05": 0.05, "q25": 0.25, "q50": 0.5, "q75": 0.75, "q95": 0.95}


class Tracked(dict):
    """Records which parameters the model really reads."""

    def __init__(self, *args):
        super().__init__(*args)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


def stream(seed, *parts):
    """An independent generator for each purpose; seed is a list of integers."""
    return np.random.default_rng([*seed, *parts])


def load_model(path):
    spec = importlib.util.spec_from_file_location("model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_csv(path):
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    out = {}
    for name in rows[0]:
        column = [r[name] for r in rows]
        try:
            out[name] = np.array([float(v) if v != "" else np.nan for v in column])
        except ValueError:
            out[name] = np.array(column)
    return out


def frozen(family, a):
    if family == "normal":
        return stats.norm(a["mean"], a["sd"])
    if family == "lognormal":
        return stats.lognorm(s=a["sigma"], scale=a["median"])
    if family == "uniform":
        return stats.uniform(a["low"], a["high"] - a["low"])
    if family == "triangular":
        width = a["high"] - a["low"]
        return stats.triang((a["mode"] - a["low"]) / width, a["low"], width)
    if family == "beta":
        return stats.beta(a["a"], a["b"])
    if family == "bernoulli":
        return stats.bernoulli(a["prob"])
    raise ValueError(family)


def from_uniform(dist, u):
    """Inverse CDF, with truncation for families that allow it, and optionally cut to the range `within`."""
    family, a = dist["family"], dist["args"]
    if family == "fixed":
        return np.full(len(u), float(a["value"]))
    d = frozen(family, a)
    lo, hi = 0.0, 1.0
    if family in ("normal", "lognormal"):
        lo = d.cdf(a["low"]) if "low" in a else 0.0
        hi = d.cdf(a["high"]) if "high" in a else 1.0
    if dist.get("within"):
        low, high = dist["within"]
        lo = lo if low is None else max(lo, d.cdf(low))
        hi = hi if high is None else min(hi, d.cdf(high))
        if hi <= lo:
            raise ValueError("an answer lies outside the parameter's range")
    if (lo, hi) != (0.0, 1.0):
        u = lo + u * (hi - lo)
    return np.asarray(d.ppf(np.clip(u, 1e-12, 1 - 1e-12)), dtype=float)


def draw(rng, n, params, correlations):
    """Sample every parameter that has a distribution, joined by a Gaussian copula."""
    names = [p["name"] for p in params]
    corr = np.eye(len(names))
    for c in correlations:
        if c["a"] in names and c["b"] in names:
            i, j = names.index(c["a"]), names.index(c["b"])
            corr[i, j] = corr[j, i] = c["rho"]
    if len(names) and np.linalg.eigvalsh(corr).min() <= 1e-9:
        raise ValueError("the declared correlations are mutually inconsistent (matrix is not positive definite)")
    z = rng.standard_normal((n, len(names))) @ np.linalg.cholesky(corr).T if names else np.zeros((n, 0))
    u = stats.norm.cdf(z)
    return {p["name"]: from_uniform(p["distribution"], u[:, k]) for k, p in enumerate(params)}


class Engine:
    def __init__(self, job, base):
        self.job = job
        self.model = load_model(os.path.join(base, job["model"]))
        self.data = {k: load_csv(os.path.join(base, v)) for k, v in job["data"].items()}
        self.times = np.array(job.get("timeline", []), dtype=float)
        self.data["timeline"] = {"time": self.times}
        self.params = job["parameters"]
        self.sampled = [p for p in self.params if p["distribution"] is not None]
        self.estimated = [p["name"] for p in self.params if p["distribution"] is None]
        self.read = set()

    def fit(self, seed, n):
        if not self.estimated:
            return {}
        got = self.model.estimate(stream(seed, 2), n, self.data)
        if set(got) != set(self.estimated):
            raise ValueError(f"estimate() returned {sorted(got)}, expected {sorted(self.estimated)}")
        out = {}
        for name, value in got.items():
            value = np.asarray(value, dtype=float)
            if value.shape != (n,) or not np.isfinite(value).all():
                raise ValueError(f"estimate(): {name} must be {n} finite values, got shape {value.shape}")
            out[name] = value
        return out

    def parameters(self, seed, n, within=None):
        """`within` maps a parameter to the (low, high) part of its range to use; None means open."""
        within = within or {}
        sampled = [
            {**s, "distribution": {**s["distribution"], "within": within[s["name"]]}} if s["name"] in within else s
            for s in self.sampled
        ]
        p = draw(stream(seed, 1), n, sampled, self.job["correlations"])
        p.update(self.fit(seed, n))
        return p

    def simulate(self, seed, p, scenario, paths=False, report=False):
        """Flat dict of arrays. Paths are large, so they are checked always but returned only on request.

        `report` asks for every metric. Most runs only need the outcome and events, so a model may then do less.
        """
        n = len(next(iter(p.values())))
        parts = []
        for k, start in enumerate(range(0, n, CHUNK)):
            piece = Tracked({name: v[start : start + CHUNK].copy() for name, v in p.items()})
            m = min(CHUNK, n - start)
            data = {d: {c: v.copy() for c, v in cols.items()} for d, cols in self.data.items()}
            settings = {**self.job["scenarios"][scenario], "report": report}
            out = self.model.simulate(stream(seed, 3, k), m, piece, data, settings)
            self.read |= piece.read
            parts.append(self.check(out, m, paths, report))
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def lives(self, out, n, paths):
        """Take the time-dependent outputs apart into 'track:<name>' and 'event:<name>'."""
        clean = {}
        for kind, names in (("paths", self.job.get("tracks", [])), ("events", self.job.get("events", []))):
            got = out.pop(kind, {})
            if set(got) != set(names):
                raise ValueError(f"simulate(): {kind} has {sorted(got)}, expected {sorted(names)}")
            for name, value in got.items():
                value = np.asarray(value, dtype=float)
                shape = (n, len(self.times)) if kind == "paths" else (n,)
                if value.shape != shape:
                    raise ValueError(f"simulate(): {kind} {name} has shape {value.shape}, expected {shape}")
                if kind == "paths":
                    if not np.isfinite(value).all():
                        raise ValueError(f"simulate(): path {name} contains NaN or infinity")
                    if paths:
                        clean[f"track:{name}"] = value.astype(np.float32)
                else:
                    if np.isnan(value).any():
                        raise ValueError(f"simulate(): event {name} contains NaN; use inf for never")
                    clean[f"event:{name}"] = np.where(value <= self.times[-1], value, np.inf)
        return clean

    def check(self, out, n, paths, report):
        out = dict(out)
        clean = self.lives(out, n, paths)
        want = set(self.job["metrics"]) | {"outcome"}
        got = set(out) - {"condition"}
        if not got <= want or "outcome" not in got or (report and got != want):
            raise ValueError(f"simulate() returned {sorted(out)}, expected {sorted(want)} and optionally condition")
        for key, value in out.items():
            value = np.asarray(value)
            if value.shape != (n,):
                raise ValueError(f"simulate(): {key} has shape {value.shape}, expected ({n},)")
            if key in ("outcome", "condition"):
                if value.dtype != bool:
                    raise ValueError(f"simulate(): {key} must be boolean")
            else:
                value = value.astype(float)
                if not np.isfinite(value).all():
                    raise ValueError(f"simulate(): {key} contains NaN or infinity")
            clean[key] = value
        clean.setdefault("condition", np.ones(n, dtype=bool))
        return clean


def same_without_report(engine, seed, p, scenario, full):
    """The runs that skip the report's metrics must simulate the same lives as the ones that do not."""
    n = min(CHUNK, len(full["outcome"]))
    short = engine.simulate(seed, {name: v[:n] for name, v in p.items()}, scenario, paths=True)
    for key, value in short.items():
        if key not in engine.job["metrics"]:
            if not np.array_equal(value, full[key][:n]):
                raise ValueError(
                    f"simulate(): {key} in {scenario} changes with scenario['report']. It may only decide whether metrics "
                    "are computed; draw all random numbers and simulate every life in the same way without it"
                )


def probability(out):
    kept = out["condition"]
    if kept.sum() < 200:
        raise ValueError(f"only {int(kept.sum())} simulated lives meet the condition; too few for a probability")
    return float(out["outcome"][kept].mean())


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"low": float(max(0, min(p, centre - half))), "high": float(min(1, max(p, centre + half)))}


def spread(tasks, workers):
    """Results of argument-free functions, in order. Work is shared out by forking; the answers do not depend on how."""
    workers = min(workers, len(tasks))
    if workers < 2 or not hasattr(os, "fork"):
        return [task() for task in tasks]
    pipes = []
    for k in range(workers):
        out, into = os.pipe()
        if os.fork() == 0:
            os.close(out)
            try:
                reply = ("ok", [task() for task in tasks[k::workers]])
            except BaseException as exc:
                reply = ("error", f"{type(exc).__name__}: {exc}")
            with os.fdopen(into, "wb") as handle:
                pickle.dump(reply, handle)
            os._exit(0)
        os.close(into)
        pipes.append(out)
    replies = []
    for out in pipes:
        with os.fdopen(out, "rb") as handle:
            replies.append(handle.read())
    for _ in pipes:
        os.wait()
    results = [None] * len(tasks)
    for k, reply in enumerate(replies):
        if not reply:
            raise RuntimeError("a simulation process died; it may have run out of memory")
        status, value = pickle.loads(reply)
        if status == "error":
            raise ValueError(value)
        results[k::workers] = value
    return results


def nested(engine, seed, outer, inner, hold=(), within=None, scenarios=None):
    """Tasks that together estimate P(outcome) and P(each event) for each of `outer` draws of the epistemic parameters.

    Pass their results to gather(). Many people with few lives each place the ends of a range better than the reverse;
    steady() then removes the noise of having few.
    """
    top = engine.parameters([*seed, 10], outer, within)
    scenarios = list(scenarios or engine.job["scenarios"])
    size = max(1, CHUNK // inner)

    def block(k, rows):
        p = engine.parameters([*seed, 11, k], len(rows) * inner, within)
        for spec in engine.params:
            name = spec["name"]
            if name in hold:
                p[name] = np.full(len(rows) * inner, hold[name])
            elif spec["uncertainty"] == "epistemic":
                p[name] = np.repeat(top[name][rows], inner)
        got, off = {}, {}
        for s in scenarios:
            out = engine.simulate([*seed, 12, k], p, s)
            kept = out["condition"].reshape(len(rows), inner)
            count = kept.sum(1)
            happened = {"outcome": out["outcome"]}
            happened.update({key: np.isfinite(v) for key, v in out.items() if key.startswith("event:")})
            for key, value in happened.items():
                value = value.reshape(len(rows), inner)
                mean = np.where(count >= 20, (value & kept).sum(1) / np.maximum(count, 1), np.nan)
                gap = kept * (value - mean[:, None]) / np.sqrt(np.maximum(count * (count - 1), 1))[:, None]  # each life's share of the error
                got[s, key] = np.array([mean, (gap**2).sum(1)])
                if key == "outcome":
                    off[s] = gap
        first = scenarios[0] if engine.job["primary"] not in scenarios else engine.job["primary"]
        for s in scenarios:  # the same luck in both paths, so much of the noise cancels
            got[s, "gap"] = np.array(
                [got[first, "outcome"][0] - got[s, "outcome"][0], ((off[first] - off[s]) ** 2).sum(1)]
            )
        return got

    parts = [np.arange(k, min(k + size, outer)) for k in range(0, outer, size)]
    return [lambda k=k, rows=rows: block(k, rows) for k, rows in enumerate(parts)]


def gather(blocks):
    """{scenario: {"outcome", "gap" (primary minus this one) or an event: its probability for every person}}."""
    result = {}
    for s, key in blocks[0]:
        mean, noise = np.concatenate([b[s, key] for b in blocks], axis=1)
        result.setdefault(s, {})[key] = steady(mean, noise)
    return result


def interval(values):
    values = values[np.isfinite(values)]
    if len(values) < 20:
        raise ValueError("the condition is met too rarely to measure uncertainty about the probability")
    lo, hi = np.quantile(values, [0.05, 0.95])
    return {"low": float(lo), "high": float(hi)}


def life_summary(engine, out, uncertain):
    """Quantiles of every track over time, and how often and by when every event happens."""
    kept, tracks, events = out["condition"], {}, {}
    for key, value in out.items():
        kind, _, name = key.partition(":")
        if kind == "track":
            q = np.quantile(value[kept], list(QUANTILES.values()), axis=0)
            tracks[name] = {label: [float(v) for v in row] for label, row in zip(QUANTILES, q, strict=True)}
        elif kind == "event":
            when = np.sort(value[kept])
            by_time = np.searchsorted(when, engine.times, side="right") / len(when)
            events[name] = {
                "probability": float(np.isfinite(when).mean()),
                "interval": interval(uncertain[key]),
                "by_time": [float(v) for v in by_time],
            }
    return tracks, events


def value_at(paths, times, moment):
    """Every path's value at a moment, by linear interpolation."""
    k = int(np.clip(np.searchsorted(times, moment, side="right") - 1, 0, len(times) - 2))
    part = (moment - times[k]) / (times[k + 1] - times[k])
    return paths[:, k] * (1 - part) + paths[:, k + 1] * part


def alike(engine, facts, now, out):
    """Weight of every life: 1 if it matches all the facts, falling towards 0 as it differs."""
    weight = out["condition"].astype(float)
    for f in facts:
        if f["happened"] is None:
            gap = (value_at(out[f"track:{f['name']}"], engine.times, f["time"]) - f["value"]) / f["tolerance"]
            weight *= np.exp(-0.5 * gap**2)
            continue
        when = out[f"event:{f['name']}"]
        weight *= (when <= now) == f["happened"]
        if f["time"] is not None:
            weight *= np.exp(-0.5 * (np.minimum(np.abs(when - f["time"]), 1e6) / DATED) ** 2)
    return weight


def fact_checks(engine, facts, now, out):
    """Where each fact falls among lives simulated without it. Also settles how close is close enough."""
    kept, checked = out["condition"], []
    if kept.sum() < 200:
        raise ValueError("too few simulated lives meet the condition to compare them with real life")
    for f in facts:
        f = {**f, "low": None, "high": None, "tolerance": None}
        if f["happened"] is None:
            values = value_at(out[f"track:{f['name']}"], engine.times, f["time"])[kept]
            low, high = (float(v) for v in np.quantile(values, [0.05, 0.95]))
            f.update(low=low, high=high, share=float((values < f["value"]).mean()))
            f["tolerance"] = max(ALIKE * (high - low), ROUNDED * abs(f["value"]), 1e-9)
        else:
            f["share"] = float(((out[f"event:{f['name']}"][kept] <= now) == f["happened"]).mean())
        checked.append(f)
    return checked


def steady(estimates, noise):
    """Pull estimates together by the part of their spread that is only simulation noise."""
    known = np.isfinite(estimates)
    total = estimates[known].var() if known.any() else 0
    if total == 0:
        return estimates
    centre = estimates[known].mean()
    return centre + (estimates - centre) * np.sqrt(max(0, 1 - noise[known].mean() / total))


def calibrate(engine, seed, hold, asked):
    """Results over simulated people whose life in the real scenario went like the facts say (importance weighting).

    A person keeps their traits and their stream of luck in every scenario, so what the facts reveal about both carries over.
    """
    job, workers = engine.job, min(4, os.cpu_count() or 1)
    real, now, primary, scenarios = job["facts"]["scenario"], job["facts"]["now"], job["primary"], list(job["scenarios"])
    first = engine.simulate([*seed, 20], engine.parameters([*seed, 20], CHUNK), real, paths=True)
    facts = fact_checks(engine, job["facts"]["facts"], now, first)

    def batch(k, held, others):
        p = {**engine.parameters([*seed, 21, k], CHUNK), **{name: np.full(CHUNK, v) for name, v in held.items()}}
        out = engine.simulate([*seed, 21, k], p, real, paths=True, report=True)
        weight = alike(engine, facts, now, out)
        close = np.flatnonzero(weight > 1e-4)
        if not len(close):
            return None
        outs = {s: engine.simulate([*seed, 21, k], p, s, paths=True, report=True) for s in others if s != real}
        if real in others:
            outs[real] = out
        return (
            weight[close],
            {name: v[close] for name, v in p.items()},
            {s: {key: v[close] for key, v in o.items()} for s, o in outs.items()},
        )

    def search(held, others, enough):
        """Try lives until enough match, then draw CHUNK of them in proportion to how well they do."""
        found, tried, effective = [], 0, 0.0
        while tried < MOST and effective < enough:
            tasks = [lambda k=k: batch(k, held, others) for k in range(tried, tried + 4)]
            found += [b for b in spread(tasks, workers) if b]
            tried += 4
            if found:
                weight = np.concatenate([b[0] for b in found])
                effective = float(weight.sum() ** 2 / (weight**2).sum())
            if tried >= 12 and effective * MOST / tried < FEWEST / 2:
                break  # at this rate there will never be enough
        if effective < FEWEST:
            return tried * CHUNK, effective, None, None
        rng = stream(seed, 22)
        places = np.searchsorted(np.cumsum(weight) / weight.sum(), (np.arange(CHUNK) + rng.random()) / CHUNK)
        picks = rng.permutation(places.clip(max=len(weight) - 1))
        p = {name: np.concatenate([b[1][name] for b in found])[picks] for name in found[0][1]}
        outs = {s: {k: np.concatenate([b[2][s][k] for b in found])[picks] for k in found[0][2][s]} for s in others}
        return tried * CHUNK, effective, p, outs

    tried, effective, p, outs = search({}, scenarios, ENOUGH)
    result = {"scenario": real, "tried": tried, "effective": effective, "facts": facts, "problem": None}
    if p is None:
        result["problem"] = (
            f"Of {tried:,} simulated lives, only about {effective:.0f} went like the real one; {FEWEST} are needed. "
            "Either the model does not describe this person well, or their life was a rare one."
        )
        return result, {}

    # The range: for each of `outer` such people, the chance over new luck that also agrees with the facts.
    epistemic = [s["name"] for s in engine.params if s["uncertainty"] == "epistemic"]

    def block(people, rows, inner, part):
        here = engine.parameters([*seed, 23, *part], len(rows) * inner)
        here.update({name: np.repeat(people[name][rows], inner) for name in epistemic})
        lives = {s: engine.simulate([*seed, 24, *part], here, s, paths=s == real) for s in scenarios}
        weight = alike(engine, facts, now, lives[real])

        def chance(happened, allowed):
            w, x = (weight * allowed).reshape(len(rows), inner), happened.astype(float).reshape(len(rows), inner)
            total, squares = w.sum(1), (w**2).sum(1)
            worth = total**2 / np.maximum(squares, 1e-300)
            total = np.where(worth >= 5, total, np.nan)
            mean = (w * x).sum(1) / total
            return np.array([mean, (w**2 * (x - mean[:, None]) ** 2).sum(1) / total**2, worth])

        got = {}
        for s, out in lives.items():
            got[s, "outcome"] = chance(out["outcome"], out["condition"])
            for key in out:
                if key.startswith("event:"):
                    got[s, key] = chance(np.isfinite(out[key]), out["condition"])
            gap = lives[primary]["outcome"].astype(float) - out["outcome"]
            got[s, "gap"] = chance(gap, out["condition"] & lives[primary]["condition"])
        return got

    def spreads(people, rate):
        """Per person estimates, given the share of lives that match.

        Many people with few lives each place the ends of the range better than the reverse; steady() removes the noise.
        Whoever matches rarely gets more lives, because leaving them out would narrow the range.
        """
        budget, least = 2 * MOST * CHUNK, min(200, job["outer"])
        outer = int(np.clip(budget * rate / 40, least, 4 * least))
        todo, inner, estimates = np.arange(outer), int(np.clip(10 / rate, 50, CHUNK)), {}
        while len(todo) and len(todo) * inner <= budget:
            budget -= len(todo) * inner
            size = max(1, CHUNK // inner)
            parts = [todo[k : k + size] for k in range(0, len(todo), size)]
            tasks = [lambda rows=r, k=k: block(people, rows, inner, (inner, k)) for k, r in enumerate(parts)]  # noqa: B023
            for rows, got in zip(parts, spread(tasks, workers), strict=True):
                for key, value in got.items():
                    estimates.setdefault(key, np.full((3, outer), np.nan))[:, rows] = value
            todo = np.flatnonzero(estimates[primary, "outcome"][2] < 20)
            inner *= 3
        if not estimates or np.isnan(estimates[primary, "outcome"][0]).mean() > 0.02:
            return None
        return {key: steady(mean, noise) for key, (mean, noise, _) in estimates.items()}

    everything = world = spreads(p, effective / tried)
    if hold and everything:
        medians = {name: float(np.quantile(p[name], 0.5, method="nearest")) for name in hold}
        tries, alikes, others_known, _ = search(medians, [real], FEWEST)
        world = spreads(others_known, alikes / tries) if others_known else None
    if everything is None or world is None:
        result["problem"] = "Too few simulated lives go like the real one to measure how uncertain the probability is."
        return result, {}

    result["scenarios"] = {
        s: summary(engine, out, {k: v for (name, k), v in everything.items() if name == s}, effective / CHUNK)
        for s, out in outs.items()
    }
    result["probability_interval_all"] = interval(everything[primary, "outcome"])
    result["probability_interval_world"] = interval(world[primary, "outcome"])
    result["difference_intervals"] = {s: interval(everything[s, "gap"]) for s in scenarios if s != primary}
    result["answers"], samples = [], {}
    for name, cuts in asked.items():
        chosen, choices = np.searchsorted(cuts, p[name], side="right"), []
        for k in range(len(cuts) + 1):
            mine = outs[primary]["condition"] & (chosen == k)
            values = everything[primary, "outcome"]
            values = values[chosen[: len(values)] == k]
            choices.append(
                {
                    "share": float((chosen == k).mean()),
                    "probability": float(outs[primary]["outcome"][mine].mean())
                    if mine.mean() * effective >= 100
                    else None,
                    "interval": interval(values) if np.isfinite(values).sum() >= 20 else None,
                }
            )
        result["answers"].append({"parameter": name, "choices": choices})
        samples[f"like__answer__{name}"] = chosen[: job["keep"]]
    for s, out in outs.items():
        for k, v in out.items():
            samples[f"like__{s}__{k}"] = v[: job["keep_lives"] if k.startswith("track:") else job["keep"]]
        samples[f"like__nested__{s}"] = everything[s, "outcome"]
    return result, samples


def summary(engine, out, uncertain, worth=1.0):
    """Everything reported about one scenario. `worth` is the number of independent lives each life stands for."""
    prob, kept = probability(out), out["condition"]
    metrics = {}
    for m in engine.job["metrics"]:
        q = np.quantile(out[m][kept], list(QUANTILES.values()))
        metrics[m] = dict(zip(QUANTILES, map(float, q), strict=True))
    tracks, events = life_summary(engine, out, uncertain)
    return {
        "probability": prob,
        "monte_carlo_ci": wilson(prob, int(kept.sum()) * min(1.0, worth)),
        "condition_rate": float(kept.mean()),
        "metrics": metrics,
        "tracks": tracks,
        "events": events,
    }


def run(job, base):
    engine = Engine(job, base)
    seed, n = [job["seed"]], job["n"]
    primary = job["primary"]
    p = engine.parameters(seed, n)
    outs = {s: engine.simulate(seed, p, s, paths=True, report=True) for s in job["scenarios"]}
    for s, out in outs.items():
        same_without_report(engine, seed, p, s, out)
    # Everything below the main runs is independent, so it is listed first and then shared between processes.
    personal = [s["name"] for s in engine.params if s["kind"] == "personal" and np.ptp(p[s["name"]]) > 0]
    asked = {s["name"]: s["ask"] for s in engine.params if s.get("ask")}  # name -> where one answer ends and the next starts
    medians = {name: float(np.quantile(p[name], 0.5, method="nearest")) for name in [*personal, *asked]}
    # Where few lives meet the condition, everyone needs more of them; the total stays the same.
    rate = max(0.04, min(out["condition"].mean() for out in outs.values()))
    inner = int(np.ceil(job["inner"] / rate))
    outer = max(min(200, job["outer"]), job["outer"] * job["inner"] // inner)
    half = max(min(200, outer), outer // 2)  # people per answer: these ranges do not decide the verdict
    ranges = [nested(engine, seed, outer, inner)]
    if medians:
        ranges.append(nested(engine, seed, outer, inner, hold=medians))
    for name, cuts in asked.items():
        for part in zip([None, *cuts], [*cuts, None], strict=True):
            ranges.append(nested(engine, seed, half, inner, within={name: part}, scenarios=[primary]))
    tasks = [task for blocks in ranges for task in blocks]

    # One at a time, 10th vs 90th percentile, with common random numbers. Fewer lives are enough for a difference.
    few = min(n, max(job.get("sweep", n), int(1000 / max(outs[primary]["condition"].mean(), 1e-6))))
    base = {name: v[:few] for name, v in p.items()}

    def at(name, value):
        return lambda: probability(engine.simulate(seed, {**base, name: np.full(few, value)}, primary))

    moves = []
    for spec in engine.params:
        name = spec["name"]
        lo, hi = (float(v) for v in np.quantile(p[name], [0.1, 0.9]))
        if lo == hi:
            if len(np.unique(p[name])) == 1:
                continue
            lo, hi = float(p[name].min()), float(p[name].max())
        moves.append((spec, lo, hi))
        tasks += [at(name, lo), at(name, hi)]
    grids = {name: np.unique(np.quantile(p[name], np.linspace(0.05, 0.95, 7))) for name in personal}
    tasks += [at(name, v) for name, grid in grids.items() for v in grid]

    done = iter(spread(tasks, min(4, os.cpu_count() or 1)))
    ranges = iter([gather([next(done) for _ in blocks]) for blocks in ranges])
    everything = next(ranges)
    world = next(ranges) if medians else everything
    answers = []
    for name, cuts in asked.items():
        chosen, choices = np.searchsorted(cuts, p[name], side="right"), []
        for k in range(len(cuts) + 1):
            by_world, mine = next(ranges)[primary]["outcome"], outs[primary]["condition"] & (chosen == k)
            choices.append(
                {
                    "share": float((chosen == k).mean()),
                    "probability": probability({**outs[primary], "condition": mine}),  # so the answers add up to the whole
                    "interval": interval(by_world),
                }
            )
        answers.append({"parameter": name, "choices": choices})
    sensitivity = [
        {
            "parameter": spec["name"],
            "kind": spec["kind"],
            "low_value": lo,
            "high_value": hi,
            "p_at_low": next(done),
            "p_at_high": next(done),
        }
        for spec, lo, hi in moves
    ]
    sensitivity.sort(key=lambda s: -abs(s["p_at_high"] - s["p_at_low"]))
    curves = [
        {"parameter": name, "values": [float(v) for v in grid], "probabilities": [next(done) for _ in grid]}
        for name, grid in grids.items()
    ]

    scenarios = {name: summary(engine, out, everything[name]) for name, out in outs.items()}

    failed = []
    for c in job["checks"]:
        got = scenarios[c["scenario"]]["metrics"][c["metric"]]["q50"]
        if not c["low"] <= got <= c["high"]:
            failed.append(f"{c['metric']} in {c['scenario']}: median {got:.4g} outside [{c['low']:g}, {c['high']:g}]")

    again = engine.parameters([job["seed"] + 1], n)
    second = probability(engine.simulate([job["seed"] + 1], again, primary))

    samples = {}
    for s, out in outs.items():
        for k, v in out.items():
            samples[f"{s}__{k}"] = v[: job["keep_lives"] if k.startswith("track:") else job["keep"]]
        samples[f"nested__{s}"] = everything[s]["outcome"]
    for name, cuts in asked.items():
        samples[f"answer__{name}"] = np.searchsorted(cuts, p[name][: job["keep"]], side="right")
    calibration = None
    if job.get("facts"):
        calibration, matched = calibrate(engine, seed, medians, asked)
        samples.update(matched)
    result = {
        "seed": job["seed"],
        "n": n,
        "outer": outer,
        "inner": inner,
        "primary": primary,
        "timeline": [float(t) for t in engine.times],
        "scenarios": scenarios,
        "second_seed_probability": second,
        "probability_interval_all": interval(everything[primary]["outcome"]),
        "probability_interval_world": interval(world[primary]["outcome"]),
        "difference_intervals": {
            s: interval(v["gap"]) for s, v in everything.items() if s != primary
        },
        "sensitivity": sensitivity,
        "personal_curves": curves,
        "answers": answers,
        "failed_checks": failed,
        "unused_parameters": sorted({s["name"] for s in engine.params} - engine.read),
        "calibration": calibration,
    }
    return result, samples


def main(job_path, out_path):
    with open(job_path) as handle:
        job = json.load(handle)
    result, samples = run(job, os.path.dirname(os.path.abspath(job_path)))
    np.savez_compressed(os.path.splitext(out_path)[0] + "_samples.npz", **samples)
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=1, allow_nan=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
