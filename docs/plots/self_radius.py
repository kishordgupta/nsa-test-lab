"""Detection and false alarms of VDetector as self_radius grows."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent if "__file__" in globals()
                       else Path.cwd()))

import matplotlib.pyplot as plt
import numpy as np
from style import DETECTOR, INK, SELF, apply

from nsa_test_lab import VDetector
from nsa_test_lab.benchmark.datasets import load_datasets

apply()
radii = [0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.2]
bundles = [b for seed in range(3) for b in load_datasets(["all"], seed)]
detected, alarms = [], []
for radius in radii:
    rates = []
    for data in bundles:
        flagged = VDetector(self_radius=radius, random_state=0).fit(
            data.X_train).is_nonself(data.X_test)
        rates.append([flagged[data.y_test == 1].mean(),
                      flagged[data.y_test == 0].mean()])
    mean = 100 * np.mean(rates, axis=0)
    detected.append(mean[0])
    alarms.append(mean[1])

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
for ax, values, color, title in (
        (axes[0], detected, SELF, "Anomalies detected (%)"),
        (axes[1], alarms, DETECTOR, "False alarms (%)")):
    ax.plot(radii, values, color=color, linewidth=2, marker="o",
            markersize=7, markeredgecolor="white")
    for index in (0, -1):
        ax.annotate(f"{values[index]:.1f}", (radii[index], values[index]),
                    (0, 9), textcoords="offset points", ha="center",
                    color=INK)
    ax.set_title(title)
    ax.set(xlabel="self_radius", ylim=(0, max(values) * 1.18))
    ax.grid(axis="y", color="#ececec")
    ax.set_axisbelow(True)
