"""Measure false alarms on fresh normal data for each way to raise an alarm.

Prints the share of unseen normal samples that each rule flags, averaged over
three kinds of data and three seeds. ``predict`` is shown with its default
threshold, and with ``calibration_folds=None``, which sets the threshold on the
training scores as PyOD does.
"""

import numpy as np
from sklearn.datasets import make_moons

from nsa_test_lab import build_model
from nsa_test_lab.utils import generate_data

MODELS = ("VDetector", "RNSA", "GridNSA", "FtNSA", "VORNSA", "RChunkNSA")
COLUMNS = ("predict 1%", "predict 10%", "no folds 1%", "no folds 10%",
           "is_nonself", "held-out 1%")


def normal_data(kind, seed, n=1600):
    """Return normal samples only, shuffled."""
    if kind == "moons":
        return make_moons(n, noise=0.08, random_state=seed)[0]
    return generate_data(n_train=n, n_features=kind, random_state=seed)[0]


def false_alarms(name, X, seed):
    """Return the share of new normal samples flagged by each rule."""
    X_train, X_holdout, X_new = X[:300], X[300:600], X[600:]
    rates = []
    for folds in (5, None):
        for contamination in (0.01, 0.1):
            model = build_model(name, contamination=contamination,
                                calibration_folds=folds, random_state=seed)
            rates.append(model.fit(X_train).predict(X_new).mean())
    cut = np.quantile(model.decision_function(X_holdout), 0.99)
    rates.append(model.is_nonself(X_new).mean())
    rates.append((model.decision_function(X_new) > cut).mean())
    return rates


if __name__ == "__main__":
    print(f"{'false alarms':<13}" + "".join(f"{c:>14}" for c in COLUMNS))
    for name in MODELS:
        rates = [false_alarms(name, normal_data(kind, seed), seed)
                 for kind in ("moons", 2, 8)  # 2 and 8: number of features
                 for seed in range(3)]
        print(f"{name:<13}"
              + "".join(f"{r:>14.1%}" for r in np.mean(rates, axis=0)))
