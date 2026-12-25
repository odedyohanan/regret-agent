"""Monte Carlo harness. Runs inside the sandbox and is copied next to every model it executes.

Depends only on NumPy and SciPy, so an experiment can be re-run without the rest of the engine:

    python simulation/runner.py simulation/job.json result.json

The model file defines
    simulate(rng, n, p, data, scenario) -> {"outcome": bool[n], "condition": bool[n] (optional), <metric>: float[n]}
    estimate(rng, n, data) -> {<estimated parameter>: float[n]}        (only if some parameters are estimated)
"""

import csv
import importlib.util
import json
import os
import sys

import numpy as np
from scipy import stats

CHUNK = 20_000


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
    """Inverse CDF, with truncation for families that allow it."""
    family, a = dist["family"], dist["args"]
    if family == "fixed":
        return np.full(len(u), float(a["value"]))
    d = frozen(family, a)
    if family in ("normal", "lognormal"):
        lo = d.cdf(a["low"]) if "low" in a else 0.0
        hi = d.cdf(a["high"]) if "high" in a else 1.0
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

    def parameters(self, seed, n):
        p = draw(stream(seed, 1), n, self.sampled, self.job["correlations"])
        p.update(self.fit(seed, n))
        return p

    def simulate(self, seed, p, scenario):
        n = len(next(iter(p.values())))
        parts = []
        for k, start in enumerate(range(0, n, CHUNK)):
            piece = Tracked({name: v[start : start + CHUNK].copy() for name, v in p.items()})
            m = min(CHUNK, n - start)
            data = {d: {c: v.copy() for c, v in cols.items()} for d, cols in self.data.items()}
            settings = dict(self.job["scenarios"][scenario])
            out = self.model.simulate(stream(seed, 3, k), m, piece, data, settings)
            self.read |= piece.read
            parts.append(self.check(out, m))
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def check(self, out, n):
        want = set(self.job["metrics"]) | {"outcome"}
        if set(out) - {"condition"} != want:
            raise ValueError(f"simulate() returned {sorted(out)}, expected {sorted(want)} and optionally condition")
        clean = {}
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


def probability(out):
    kept = out["condition"]
    if kept.sum() < 200:
        raise ValueError(f"only {int(kept.sum())} simulated lives meet the condition; too few for a probability")
    return float(out["outcome"][kept].mean())


def wilson(p, n, z=1.96):
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"low": float(max(0, min(p, centre - half))), "high": float(min(1, max(p, centre + half)))}


def nested(engine, seed, outer, inner, hold=()):
    """P(outcome) for each of `outer` draws of the epistemic parameters, in every scenario."""
    top = engine.parameters([*seed, 10], outer)
    low = engine.parameters([*seed, 11], outer * inner)
    p = {}
    for spec in engine.params:
        name = spec["name"]
        if name in hold:
            p[name] = np.full(outer * inner, hold[name])
        elif spec["uncertainty"] == "epistemic":
            p[name] = np.repeat(top[name], inner)
        else:
            p[name] = low[name]
    result = {}
    for scenario in engine.job["scenarios"]:
        out = engine.simulate([*seed, 12], p, scenario)
        hit = (out["outcome"] & out["condition"]).reshape(outer, inner).sum(1)
        base = out["condition"].reshape(outer, inner).sum(1)
        result[scenario] = np.where(base >= 20, hit / np.maximum(base, 1), np.nan)
    return result


def interval(values):
    values = values[np.isfinite(values)]
    if len(values) < 20:
        raise ValueError("the condition is met too rarely to measure uncertainty about the probability")
    lo, hi = np.quantile(values, [0.05, 0.95])
    return {"low": float(lo), "high": float(hi)}


def run(job, base):
    engine = Engine(job, base)
    seed, n = [job["seed"]], job["n"]
    primary = job["primary"]
    p = engine.parameters(seed, n)
    outs = {s: engine.simulate(seed, p, s) for s in job["scenarios"]}
    scenarios = {}
    for name, out in outs.items():
        prob, kept = probability(out), out["condition"]
        metrics = {}
        for m in job["metrics"]:
            q = np.quantile(out[m][kept], [0.05, 0.25, 0.5, 0.75, 0.95])
            metrics[m] = dict(zip(("q05", "q25", "q50", "q75", "q95"), map(float, q), strict=True))
        scenarios[name] = {
            "probability": prob,
            "monte_carlo_ci": wilson(prob, int(kept.sum())),
            "condition_rate": float(kept.mean()),
            "metrics": metrics,
        }

    failed = []
    for c in job["checks"]:
        got = scenarios[c["scenario"]]["metrics"][c["metric"]]["q50"]
        if not c["low"] <= got <= c["high"]:
            failed.append(f"{c['metric']} in {c['scenario']}: median {got:.4g} outside [{c['low']:g}, {c['high']:g}]")

    # One at a time, 10th vs 90th percentile, with common random numbers.
    sensitivity = []
    for spec in engine.params:
        name = spec["name"]
        lo, hi = (float(v) for v in np.quantile(p[name], [0.1, 0.9]))
        if lo == hi:
            if len(np.unique(p[name])) == 1:
                continue
            lo, hi = float(p[name].min()), float(p[name].max())
        at = []
        for value in (lo, hi):
            at.append(probability(engine.simulate(seed, {**p, name: np.full(n, value)}, primary)))
        sensitivity.append(
            {
                "parameter": name,
                "kind": spec["kind"],
                "low_value": lo,
                "high_value": hi,
                "p_at_low": at[0],
                "p_at_high": at[1],
            }
        )
    sensitivity.sort(key=lambda s: -abs(s["p_at_high"] - s["p_at_low"]))

    personal = [s["name"] for s in engine.params if s["kind"] == "personal" and np.ptp(p[s["name"]]) > 0]
    curves = []
    for name in personal:
        grid = np.unique(np.quantile(p[name], np.linspace(0.05, 0.95, 7)))
        probs = [probability(engine.simulate(seed, {**p, name: np.full(n, v)}, primary)) for v in grid]
        curves.append({"parameter": name, "values": [float(v) for v in grid], "probabilities": probs})

    everything = nested(engine, seed, job["outer"], job["inner"])
    medians = {name: float(np.quantile(p[name], 0.5, method="nearest")) for name in personal}
    world = nested(engine, seed, job["outer"], job["inner"], hold=medians) if personal else everything

    again = engine.parameters([job["seed"] + 1], n)
    second = probability(engine.simulate([job["seed"] + 1], again, primary))

    samples = {f"{s}__{k}": v[: job["keep"]] for s, out in outs.items() for k, v in out.items()}
    samples.update({f"nested__{s}": v for s, v in everything.items()})
    result = {
        "seed": job["seed"],
        "n": n,
        "outer": job["outer"],
        "inner": job["inner"],
        "primary": primary,
        "scenarios": scenarios,
        "second_seed_probability": second,
        "probability_interval_all": interval(everything[primary]),
        "probability_interval_world": interval(world[primary]),
        "difference_intervals": {s: interval(everything[primary] - v) for s, v in everything.items() if s != primary},
        "sensitivity": sensitivity,
        "personal_curves": curves,
        "failed_checks": failed,
        "unused_parameters": sorted({s["name"] for s in engine.params} - engine.read),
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
