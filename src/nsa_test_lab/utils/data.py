"""Synthetic data and evaluation helpers, in the spirit of PyOD's utilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils import check_random_state

__all__ = ["evaluate", "generate_data"]


def generate_data(n_train=300, n_test=200, n_features=2, contamination=0.1,
                  random_state=None):
    """Generate Gaussian-cluster normals with uniform outliers.

    The training set contains normal samples only, which is the setting
    negative selection assumes. Only the test set is contaminated.

    Returns
    -------
    X_train, X_test, y_test : ndarrays
        ``y_test`` is 1 for outliers.
    """
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be in (0, 0.5]")
    rng = check_random_state(random_state)
    centers = np.vstack([np.full(n_features, -2.0), np.full(n_features, 2.0)])

    def normals(size):
        return centers[rng.randint(2, size=size)] + rng.normal(
            scale=0.5, size=(size, n_features))

    n_out = max(1, int(round(n_test * contamination)))
    outliers = []
    while len(outliers) < n_out:
        point = rng.uniform(-6, 6, size=n_features)
        gap = np.linalg.norm(centers - point, axis=1).min()
        if gap > 2.0 * np.sqrt(n_features / 2.0):
            outliers.append(point)
    X_test = np.vstack([normals(n_test - n_out), outliers])
    y_test = np.r_[np.zeros(n_test - n_out, int), np.ones(n_out, int)]
    order = rng.permutation(n_test)
    return normals(n_train), X_test[order], y_test[order]


def evaluate(y_true, scores):
    """Return ROC AUC and average precision as a dict."""
    return {
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
    }
