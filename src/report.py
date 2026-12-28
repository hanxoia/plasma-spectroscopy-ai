"""Generate an offline, aggregate-only browser demo and comparison figure."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def report(out, train, samples, predictions, scores, guard, reviews):
    chart(out, scores)
    screening_chart(out, reviews)
    weights, intercept = guard.ridge.coefficients()
    benchmark = {key: {} for key in samples}
    for row in scores:
        stats = benchmark[row["dataset"]].setdefault(row["model"], {})
        stats[row["target"]] = {k: round(float(row[k]), 5) for k in
                                ("n", "mae", "rmse", "r2", "bias", "p95", "max")}

    # Bin residuals rather than publishing an upstream spectrum or target list.
    edges = ([-120, -60, -30, -15, 0, 15, 30, 60, 120],
             [-500, -250, -125, -60, 0, 60, 125, 250, 500])
    for dataset, (table, _) in samples.items():
        for model, groups in predictions.items():
            for col, key in enumerate(("rot", "vib")):
                errors = groups[dataset][:, col] - table[:, 53 + col]
                bins = [-np.inf, *edges[col], np.inf]
                benchmark[dataset][model][key]["hist"] = np.histogram(errors, bins)[0].tolist()

    examples = {}
    for key, (table, _) in samples.items():
        examples[key] = table[:, :51].mean(axis=0).tolist()
    demo = {"metrics": benchmark, "spectra": examples, "edges": edges,
            "screen": {"rows": reviews, "limits": guard.limits,
                       "center": guard.metric.center.tolist(),
                       "precision": guard.metric.precision.tolist()},
            "weights": weights.tolist(), "intercept": intercept.tolist(),
            "low": guard.low.tolist(), "high": guard.high.tolist()}
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    html = template.replace("__DATA__", json.dumps(demo, allow_nan=False, separators=(",", ":")))
    (out / "index.html").write_bytes(html.encode("utf-8"))


def chart(out, scores):
    models = ["mean", "ridge", "forest", "mlp", "cnn"]
    names = ["Train mean", "Ridge", "Random forest", "MLP", "1D CNN"]
    sets = ["test", "distance", "oxygen"]
    colors = ["#256579", "#e29545", "#8c67b7"]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 5.2))
    fig.subplots_adjust(left=.14, bottom=.14, top=.78, right=.97, wspace=.48)
    fig.text(.045, .91, "Nitrogen emission  /  temperature estimates", size=17,
             weight="bold", color="#112f3d")
    for j, ax in enumerate(axes):
        target = ["rot", "vib"][j]
        for i, name in enumerate(sets):
            values = [next(row["mae"] for row in scores if row["model"] == m
                           and row["dataset"] == name and row["target"] == target)
                      for m in models]
            bars = ax.barh(np.arange(5) + (i-1)*.24, values, height=.205, color=colors[i],
                           label=["Filtered test", "Distance", "Oxygen"][i])
            ax.bar_label(bars, fmt="%.1f", padding=3, size=8, color="#334a54")
        ax.set_yticks(np.arange(5), labels=names)
        ax.set_title(["Rotational", "Vibrational"][j], loc="left", weight="bold", color="#112f3d")
        ax.invert_yaxis()
        ax.set_xlabel("Mean absolute error (K)")
        ax.margins(x=.19)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2eff2")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#334a54")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=3,
               bbox_to_anchor=(.99, .977), frameon=False, fontsize=9)
    fig.savefig(out / "comparison.png", dpi=150, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def screening_chart(out, reviews):
    """Denominators and marginal coverage for the P90 review rule."""
    sets = {"test": "Filtered test", "test_seen": "Seen conditions",
            "test_unseen": "Unseen conditions", "distance": "Distance", "oxygen": "Oxygen"}
    chosen = {row["dataset"]: row for row in reviews if row["policy"] == "p90"}
    ink, muted = "#112f3d", "#4d6475"
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.4), sharey=True)
    fig.subplots_adjust(left=.165, top=.73, bottom=.16, right=.98, wspace=.16)
    fig.text(.028, .915, "Which spectra pass the review rule?", color=ink,
             size=18, weight="bold")
    fig.text(.028, .832, "Ridge   /   P90 spectral distance   /   coverage among retained spectra only",
             size=11, color=muted)
    for i, (ax, title, key) in enumerate(zip(
        axes, ("Retained / total", "Rotational coverage", "Vibrational coverage"),
        ("kept_pct", "rot_coverage_pct", "vib_coverage_pct"),
    )):
        ax.set_title(title, fontsize=11, loc="left", color=ink, weight="bold", pad=10)
        for j, name in enumerate(sets):
            row = chosen[name]
            value = row[key]
            length = value or 0
            label = "n/a" if value is None else f"{value:.1f}%"
            if i == 0:
                label = f"{row['kept']} / {row['n']}"
            shade = "#bb4d26" if name == "test_unseen" else "#087975" if i == 0 else "#3d648e"
            ax.barh(j, 100, height=.48, color="#edf3f6")
            ax.barh(j, length, height=.48, color=shade)
            ax.text(103, j, label, color=shade, size=9, va="center", weight="bold")
        if i:
            ax.axvline(90, ls="--", lw=1, color=muted)
        ax.spines[:].set_visible(False)
        ax.set(xlim=(0, 143), ylim=(4.5, -.5), xticks=[], yticks=range(5))
        ax.set_yticklabels(sets.values(), fontsize=10)
        ax.tick_params(length=0, pad=10, colors=ink)
    fig.text(.028, .044, "Seen and unseen are subsets of the filtered test. Dashed lines mark the 90% calibration reference.",
             color=muted, fontsize=10)
    fig.savefig(out / "screening.png", dpi=150, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)
