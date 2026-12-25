"""Final report: Markdown plus static charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .modeling import Attempt
from .schemas import EvidenceRegistry, Hypothesis, Verdict

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATUS = {
    "estimate": "Estimate",
    "conditional_estimate": "Conditional estimate: depends on facts you have not given",
    "insufficient_evidence": "Insufficient evidence for a reliable probability",
}
KINDS = {
    "definition": "from the question",
    "personal": "about you",
    "evidence": "evidence",
    "estimated": "fitted to data",
    "assumption": "**assumption**",
}


def _axes(width=7.2, height=3.2, columns=1):
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED})  # fmt: skip
    fig, axes = plt.subplots(1, columns, figsize=(width, height), squeeze=False, layout="constrained")
    for ax in axes[0]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    return fig, axes[0]


def _label(name: str) -> str:
    return name.replace("_", " ")


def _save(fig, root: Path, name: str, alt: str) -> str:
    (root / "figures").mkdir(exist_ok=True)
    fig.savefig(root / "figures" / f"{name}.png", dpi=160, facecolor="white")
    plt.close(fig)
    return f"![{alt}](figures/{name}.png)\n"


def figures(root: Path, hypothesis: Hypothesis, final: Attempt) -> dict[str, str]:
    result, out = final.result, {}
    samples = np.load(root / "simulation" / "result_samples.npz")
    names = [s.name for s in hypothesis.scenarios]

    fig, (ax,) = _axes(height=0.9 + 0.55 * len(names))
    for k, name in enumerate(names):
        values = samples[f"nested__{name}"]
        lo, a, b, hi = np.nanquantile(values, [0.05, 0.25, 0.75, 0.95])
        y = len(names) - 1 - k
        ax.plot([lo, hi], [y, y], color=SERIES[k], lw=2, solid_capstyle="round")
        ax.plot([a, b], [y, y], color=SERIES[k], lw=7, solid_capstyle="round")
        ax.plot(result.scenarios[name].probability, y, "o", ms=9, mfc="white", mec=SERIES[k], mew=2)
    ax.set_yticks(range(len(names)), [_label(n) for n in reversed(names)], color=INK)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel(
        "Probability of the outcome. Circle: average. Thick: middle 50%. Thin: 90% range over what is unknown."
    )
    out["probability"] = _save(fig, root, "probability", "Probability by scenario with uncertainty")

    top = [s for s in result.sensitivity if s.swing >= 0.005][:10]
    if top:
        fig, (ax,) = _axes(height=1.0 + 0.32 * len(top))
        for k, s in enumerate(reversed(top)):
            ax.plot([s.p_at_low, s.p_at_high], [k, k], color=AXIS, lw=2, zorder=1)
            ax.scatter(
                s.p_at_low, k, s=55, color=SERIES[0], zorder=2, label="parameter low (10th pct)" if k == 0 else None
            )
            ax.scatter(
                s.p_at_high, k, s=55, color=SERIES[1], zorder=2, label="parameter high (90th pct)" if k == 0 else None
            )
        ax.set_yticks(range(len(top)), [f"{_label(s.parameter)} ({s.kind})" for s in reversed(top)], color=INK)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="x", color=GRID)
        ax.set_xlabel(f"Probability in “{_label(result.primary)}” when one parameter moves")
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
        out["sensitivity"] = _save(fig, root, "sensitivity", "Sensitivity of the probability to each parameter")

    metrics = list(final.proposal.spec.metrics)[:4]
    fig, axes = _axes(width=8.4, height=2.9, columns=len(metrics))
    for ax, metric in zip(axes, metrics, strict=True):
        pooled = np.concatenate([samples[f"{s}__{metric}"][samples[f"{s}__condition"]] for s in names])
        lo, hi = np.quantile(pooled, [0.01, 0.99])
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 36)
        for k, s in enumerate(names):
            kept = samples[f"{s}__condition"]
            values = np.clip(samples[f"{s}__{metric}"][kept], bins[0], bins[-1])
            ax.hist(values, bins, weights=np.full(len(values), 1 / len(values)), histtype="step", lw=2, color=SERIES[k],
                    label=_label(s))  # fmt: skip
        ax.set_title(_label(metric), fontsize=9, color=INK, loc="left")
        ax.set_yticks([])
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="outside lower center", ncols=len(names))
    out["metrics"] = _save(fig, root, "metrics", "Distribution of simulated quantities by scenario")

    curves = sorted(result.personal_curves, key=lambda c: min(c.probabilities) - max(c.probabilities))[:4]
    if curves:
        fig, axes = _axes(width=8.4 if len(curves) > 1 else 4.5, height=2.7, columns=len(curves))
        for ax, c in zip(axes, curves, strict=True):
            ax.plot(c.values, c.probabilities, color=SERIES[0], lw=2, marker="o", ms=5)
            ax.set_ylim(-0.02, 1.02)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.xaxis.set_major_locator(plt.MaxNLocator(3))
            ax.grid(axis="y", color=GRID)
            ax.set_title(_label(c.parameter), fontsize=9, color=INK, loc="left")
        out["personal"] = _save(fig, root, "personal", "Probability by each unknown personal input")
    return out


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(header: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(_cell, r)) + " |" for r in rows]) + "\n"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) + "\n" if items else "None.\n"


def write_report(root: Path, hypothesis: Hypothesis, registry: EvidenceRegistry, attempts: list[Attempt],
                 verdict: Verdict, usage: dict, notes: list[str]) -> None:  # fmt: skip
    h, final = hypothesis, attempts[-1] if attempts else None
    doc = [f"# {h.question}\n"]
    if registry.synthetic:
        doc.append("> **Synthetic test data.** This run used made-up fixtures. Nothing here is historical evidence.\n")
    doc.append(f"**{STATUS[verdict.status]}**\n\n{_bullets(verdict.reasons)}")
    images = {}
    if final:
        r = final.result
        images = figures(root, h, final)
        main, everything = r.scenarios[r.primary], r.probability_interval_all
        headline = (
            f"**{main.probability:.0%}** in the scenario “{_label(r.primary)}”, averaged over everything unknown. "
            f"Depending on the unknowns, the probability lies between {everything.low:.0%} and {everything.high:.0%} "
            f"(90% range).\n"
        )
        if verdict.status == "insufficient_evidence":
            headline = (
                "No headline probability is given. The figures below show what the model produced and are for "
                "inspection only; do not read them as an answer.\n"
            )
        world = r.probability_interval_world
        if r.personal_curves:
            headline += (
                f"\nEven with your missing facts fixed at typical values, what is not known about the world leaves it between "
                f"{world.low:.0%} and {world.high:.0%}.\n"
            )
        doc += [headline, images["probability"]]
        rows = []
        for s in h.scenarios:
            q = r.scenarios[s.name]
            versus = r.difference_intervals.get(s.name)
            rows.append([
                _label(s.name), f"{q.probability:.1%}", f"{q.monte_carlo_ci.low:.1%} to {q.monte_carlo_ci.high:.1%}",
                f"{q.condition_rate:.0%}",
                f"{100 * versus.low:+.0f} to {100 * versus.high:+.0f} points" if versus else "",
            ])  # fmt: skip
        doc.append(_table(["Scenario", "Probability", "Simulation error (95%)", "Lives meeting the condition",
                           f"“{_label(r.primary)}” minus this (90%)"], rows))  # fmt: skip
        if "personal" in images:
            doc.append("## How it depends on what you have not told me\n\n" + images["personal"])
    doc.append("## The question, made measurable\n")
    doc.append(f"- Outcome: {h.outcome}\n- Test: {h.success_criterion}\n- As of: {h.as_of}")
    if h.population_condition:
        doc.append(f"- Conditional on: {h.population_condition}")
    doc.append("\n" + _table(["Scenario", "Meaning", "Settings"],
                      [[_label(s.name), s.description, ", ".join(f"{k} = {v:g}" for k, v in s.settings.items())]
                       for s in h.scenarios]))  # fmt: skip
    doc.append("How ambiguities were resolved:\n\n" + _bullets(h.interpretation_choices))
    doc.append("### Personal information\n")
    doc.append(_table(["Input", "Value", "Why it matters"],
                      [[f"`{i.name}` ({i.unit})", f"{i.value:g}" if i.value is not None else "**not given**",
                        f"{i.description}. {i.why_it_matters}"] for i in h.personal_inputs]))  # fmt: skip
    doc.append("Supply a value with `--input name=value`.\n")
    if final:
        spec = final.proposal.spec
        doc.append(f"## Model\n\n{spec.approach}\n")
        if "metrics" in images:
            doc.append(images["metrics"])
        doc.append(_bullets([f"**{_label(k)}**: {v}" for k, v in spec.metrics.items()]))
        doc.append("### Parameters and where they come from\n")
        given = {i.name: i.value for i in h.personal_inputs if i.value is not None}
        rows = []
        for p in spec.parameters:
            dist = "from data" if p.distribution is None else (
                f"{p.distribution.family}({', '.join(f'{k}={v:g}' for k, v in p.distribution.args.items())})"
            )  # fmt: skip
            if p.name in given:
                dist = f"{given[p.name]:g} (given)"
            rows.append([f"`{p.name}`", dist, p.unit, KINDS[p.kind], ", ".join(p.evidence_ids), p.rationale])
        doc.append(_table(["Parameter", "Distribution", "Unit", "Origin", "Evidence", "Rationale"], rows))
        doc.append(
            "### Dependencies\n\n"
            + _bullets([f"{_label(e.cause)} → {_label(e.effect)}: {e.how}" for e in spec.dependencies])
        )
        if spec.correlations:
            doc.append(
                _bullets(
                    [
                        f"{_label(c.a)} and {_label(c.b)}: correlation {c.rho:g}. {c.rationale}"
                        for c in spec.correlations
                    ]
                )
            )
        doc.append("## Sensitivity\n")
        doc.append(images.get("sensitivity", "No single parameter moves the probability by half a point or more.\n"))
        doc.append(_table(["Parameter", "Origin", "Low → high", "Probability at low", "at high"],
                          [[f"`{s.parameter}`", KINDS[s.kind], f"{s.low_value:.4g} → {s.high_value:.4g}",
                            f"{s.p_at_low:.1%}", f"{s.p_at_high:.1%}"] for s in final.result.sensitivity[:15]]))  # fmt: skip
        doc.append("## Review history\n")
        for a in attempts:
            doc.append(f"**Version {a.version}**")
            if a.proposal.changes:
                doc.append("\nChanges:\n\n" + _bullets(a.proposal.changes))
            if a.critique:
                doc.append(f"\nReview: *{a.critique.decision}*. {a.critique.main_diagnosis}\n")
                doc.append(_bullets([f"{i.severity}: {i.problem} Fix: {i.fix}" for i in a.critique.issues]))
    doc.append("## Limitations\n")
    limits = [*notes, *(final.proposal.spec.limitations if final else []), *h.not_identifiable]
    if final and final.critique and final.critique.decision == "revise":
        limits.insert(0, "The review budget ran out with issues still open; see the last review above.")
    doc.append(_bullets(limits))
    doc.append("## Evidence\n")
    rows = []
    for e in registry.items:
        if e.status == "verified":
            what = f"{e.value:g} {e.unit}, {e.period}" if e.kind == "scalar" else f"{e.rows} rows, `{e.path}`"
            rows.append(
                [f"`{e.id}`", e.description, what, e.geography, f"[{_cell(e.source.title[:60])}](<{e.source.url}>)"]
            )
    doc.append(_table(["Id", "What", "Value", "Where", "Source"], rows) if rows else "No verified evidence.\n")
    bad = [f"`{e.id}`: {'; '.join(e.problems)}" for e in registry.items if e.status == "rejected"]
    doc.append("Rejected and not used:\n\n" + _bullets(bad))
    gaps = [f"[{o.task.priority}] {g}" for o in registry.outcomes for g in o.gaps]
    doc.append("Not found:\n\n" + _bullets(gaps))
    tokens = f"{'about ' if usage['estimated'] else ''}{usage['tokens']:,}"
    doc.append(f"## Reproduce\n\n{usage['calls']} model calls through {usage['provider']}, {tokens} tokens.\n")
    if final:
        doc.append(
            f"Seed {final.result.seed}, {final.result.n:,} simulated lives.\n\n```bash\nuv run regret-engine rerun {root}\n```\n"
        )
    (root / "report.md").write_text("\n".join(doc))
