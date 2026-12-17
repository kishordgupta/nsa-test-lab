"""Shared look of the figures."""

import matplotlib.pyplot as plt
import numpy as np

SELF, DETECTOR, ANOMALY = "#257de0", "#f47230", "#191919"
INK, MUTED = "#191919", "#666666"


def apply():
    """Set the style. Sphinx resets it before every figure."""
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left",
        "axes.edgecolor": "#d0d0d0", "axes.labelcolor": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "figure.facecolor": "white", "legend.frameon": False,
    })


def bare(ax):
    ax.set(xticks=[], yticks=[])
    ax.set_aspect("equal")


def self_points(ax, X, **kwargs):
    ax.scatter(*X.T, s=16, color=SELF, edgecolor="white", linewidth=0.5,
               zorder=3, **kwargs)


def region(ax, model, X, pad=0.45):
    """Shade where ``model`` recognises non-self."""
    low, high = X.min(axis=0), X.max(axis=0)
    span = (high - low).max() * pad
    center = (low + high) / 2
    half = (high - low) / 2 + span
    xs = np.linspace(center[0] - half[0], center[0] + half[0], 300)
    ys = np.linspace(center[1] - half[1], center[1] + half[1], 300)
    grid = np.stack(np.meshgrid(xs, ys), axis=-1)
    scores = model.decision_function(grid.reshape(-1, 2)).reshape(300, 300)
    ax.contourf(xs, ys, scores, levels=[0, np.inf], colors=[DETECTOR],
                alpha=0.28, zorder=1)
    ax.contour(xs, ys, scores, levels=[0], colors=[DETECTOR],
               linewidths=1.2, zorder=2)
