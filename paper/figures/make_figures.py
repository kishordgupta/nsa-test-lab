"""Draws the figures of the paper from the files in experiments/results.

Usage: python make_figures.py      (needs nsa-od 2.0.1 and matplotlib)

figures/demo.png, the screenshot of the browser demo, is not drawn here:
figures/capture_demo.mjs takes it from the live page.
"""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import make_moons

from nsa_test_lab import build_model

HERE = Path(__file__).parent
RESULTS = HERE.parent / "experiments" / "results"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"  # Okabe-Ito
INK, MUTED, GRID = "#191919", "#555555", "#dddddd"

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embed TrueType, as GECCO requires
    "font.family": "sans-serif", "font.size": 7, "axes.titlesize": 7.5,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.edgecolor": "#999999", "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "legend.frameon": False,
    "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


# Classes that version 2.0.0 of the Python package rewrote; the JavaScript
# package, which the two experiments below used, still has their earlier form.
REWRITTEN = {"AINSA", "ANSA", "AntigenNSA", "MatrixNSA", "MNSA", "NSSAC", "ODNSA",
             "OALIDetector"}


def read(name):
    with (RESULTS / name).open() as handle:
        return [row for row in csv.DictReader(handle) if row["model"] not in REWRITTEN]


def gallery():
    """Non-self regions of six detectors fitted on the same 250 self samples."""
    X, _ = make_moons(250, noise=0.07, random_state=0)
    names = ("VDetector", "RNSA", "GridNSA", "FBNSA", "VORNSA", "FuzzyNSA")
    low, high = X.min(axis=0) - 0.55, X.max(axis=0) + 0.55
    xs, ys = np.linspace(low[0], high[0], 260), np.linspace(low[1], high[1], 260)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.02), layout="constrained")
    for ax, name in zip(axes, names):
        model = build_model(name, random_state=0).fit(X)
        scores = model.decision_function(grid).reshape(260, 260)
        ax.contourf(xs, ys, scores, levels=[0, np.inf], colors=[ORANGE], alpha=0.30)
        ax.contour(xs, ys, scores, levels=[0], colors=[ORANGE], linewidths=0.6)
        ax.scatter(*X.T, s=1.6, color=BLUE, linewidths=0, zorder=3)
        ax.set(xticks=[], yticks=[], xlim=(low[0], high[0]), ylim=(low[1], high[1]))
        ax.set_title(name, pad=2)
        for spine in ax.spines.values():
            spine.set(visible=True, color="#bbbbbb", linewidth=0.5)
    fig.savefig(HERE / "gallery.pdf")
    plt.close(fig)


def false_alarms():
    """Share of unseen normal data that predict flags, one dot per detector."""
    rates = defaultdict(list)  # (contamination, folds) -> per-run values by model
    by_model = defaultdict(list)
    for row in read("false_alarms.csv"):
        key = (float(row["contamination"]), int(row["folds"]), row["model"])
        by_model[key].append(100 * float(row["false_alarm_rate"]))
    for (rate, folds, _), values in by_model.items():
        rates[rate, folds].append(np.mean(values))

    fig, ax = plt.subplots(figsize=(3.33, 2.25), layout="constrained")
    rng = np.random.RandomState(0)
    for i, rate in enumerate((0.01, 0.05, 0.10)):
        for folds, offset, color, marker in ((0, -0.2, ORANGE, "o"), (5, 0.2, BLUE, "D")):
            values = np.array(rates[rate, folds])
            x = i + offset + rng.uniform(-0.11, 0.11, len(values))
            ax.scatter(x, values, s=7, color=color, marker=marker, alpha=0.75,
                       linewidths=0.3, edgecolors="white", zorder=3)
            ax.plot([i + offset - 0.16, i + offset + 0.16], [values.mean()] * 2,
                    color=INK, linewidth=1.0, zorder=4)
            ax.annotate(f"{values.mean():.1f}", (i + offset + 0.17, values.mean()),
                        xytext=(1.5, 0), textcoords="offset points", va="center",
                        fontsize=6, zorder=5)
        ax.plot([i - 0.42, i + 0.42], [100 * rate] * 2, color=GREEN, linewidth=0.9,
                linestyle=(0, (3, 2)), zorder=2)
    ax.set_xticks(range(3), ["1%", "5%", "10%"])
    ax.set_xlabel("Requested false alarm rate (contamination)")
    ax.set_ylabel("Unseen normal data flagged (%)")
    ax.set_ylim(-1.5, None)
    ax.grid(axis="y", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    handles = [
        plt.Line2D([], [], marker="o", color=ORANGE, linestyle="", markersize=3.5,
                   label="threshold on training scores"),
        plt.Line2D([], [], marker="D", color=BLUE, linestyle="", markersize=3.2,
                   label="cross-fitted threshold (5 folds)"),
        plt.Line2D([], [], color=GREEN, linewidth=0.9, linestyle=(0, (3, 2)),
                   label="requested rate"),
        plt.Line2D([], [], color=INK, linewidth=1.0,
                   label=f"mean of {len(by_model) // 6} detectors"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, handlelength=1.6,
               columnspacing=1.2, labelspacing=0.25, borderaxespad=0.1)
    fig.savefig(HERE / "false_alarms.pdf")
    plt.close(fig)


def speed():
    """Fit time of every detector in the two languages."""
    rows = read("cross_language.csv")
    fig, ax = plt.subplots(figsize=(3.33, 2.35), layout="constrained")
    ax.plot([1e-3, 5], [1e-3, 5], color="#888888", linewidth=0.7, zorder=1)
    ax.annotate("equal time", (1.5, 1.5), xytext=(3, -3), textcoords="offset points",
                ha="left", va="top", fontsize=6, color=MUTED)
    styles = {"2": (BLUE, "o"), "5": (GREEN, "s"), "10": (ORANGE, "^")}
    for d, (color, marker) in styles.items():
        part = [r for r in rows if r["n_features"] == d]
        ax.scatter([float(r["python_fit_seconds"]) for r in part],
                   [float(r["js_fit_seconds"]) for r in part], s=11, color=color,
                   marker=marker, linewidths=0.3, edgecolors="white", alpha=0.85,
                   label=f"{d} features", zorder=3)
    labelled = {("10", "EvoSeedRNSA"): (-5, 0)}
    for row in rows:
        shift = labelled.get((row["n_features"], row["model"]))
        if shift:
            ax.annotate(row["model"], (float(row["python_fit_seconds"]),
                                       float(row["js_fit_seconds"])),
                        xytext=shift, textcoords="offset points", fontsize=6,
                        ha="center" if abs(shift[0]) < 2 else "right", va="center",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85),
                        zorder=6)
    ax.set(xscale="log", yscale="log", xlim=(1e-3, 5), ylim=(1e-3, 5),
           xlabel="Fit time in Python (s)", ylabel="Fit time in JavaScript (s)")
    ax.set_aspect("equal")
    ax.grid(color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.3)
    fig.savefig(HERE / "speed.pdf")
    plt.close(fig)


if __name__ == "__main__":
    gallery()
    speed()
    false_alarms()
