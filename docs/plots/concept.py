"""Three steps of negative selection, drawn with a real V-detector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent if "__file__" in globals()
                       else Path.cwd()))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle
from sklearn.datasets import make_moons
from style import ANOMALY, DETECTOR, apply, bare, self_points

from nsa_test_lab import VDetector

apply()
X, _ = make_moons(220, noise=0.06, random_state=0)
model = VDetector(self_radius=0.06, random_state=3).fit(X)
Z = model.space_.samples
new = np.array([[0.5, 0.52], [1.25, 0.95], [-0.2, 0.05], [0.12, 0.8]])
alarm = model.is_nonself(model.scaler_.inverse_transform(new))

fig, axes = plt.subplots(1, 3, figsize=(10, 3.7), layout="constrained")
titles = ("1. Collect normal (self) data", "2. Keep detectors that avoid self",
          "3. A match means non-self")
for step, (ax, title) in enumerate(zip(axes, titles)):
    bare(ax)
    ax.set_title(title)
    ax.set(xlim=(-0.5, 1.5), ylim=(-0.5, 1.5))
    self_points(ax, Z, label="Self" if step == 0 else None)
    if step:
        balls = [Circle(c, r) for c, r in
                 zip(model.detectors_, model.detector_radii_)]
        ax.add_collection(PatchCollection(
            balls, facecolor=DETECTOR, edgecolor=DETECTOR, linewidth=0.8,
            alpha=0.18, zorder=1))
    if step == 2:
        for point, hit in zip(new, alarm):
            ax.scatter(*point, marker="X" if hit else "o", s=80,
                       color=ANOMALY, edgecolor="white", zorder=4)
            ax.annotate("non-self" if hit else "self", point, (0, 10),
                        textcoords="offset points", ha="center", zorder=5,
                        bbox={"facecolor": "white", "edgecolor": "none",
                              "pad": 1, "alpha": 0.85})
