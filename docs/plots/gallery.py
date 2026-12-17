"""Non-self regions learned by six detectors on the same data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent if "__file__" in globals()
                       else Path.cwd()))

import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from style import apply, bare, region, self_points

from nsa_test_lab import build_model

apply()
X, _ = make_moons(250, noise=0.07, random_state=0)
names = ("VDetector", "RNSA", "GridNSA", "FBNSA", "VORNSA", "FuzzyNSA")
fig, axes = plt.subplots(2, 3, figsize=(10, 5.6), layout="constrained")
for ax, name in zip(axes.flat, names):
    region(ax, build_model(name, random_state=0).fit(X), X)
    self_points(ax, X)
    bare(ax)
    ax.set_title(name)
