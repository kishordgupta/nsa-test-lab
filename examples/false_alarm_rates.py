"""Compare three ways to turn scores into alarms, on fresh normal data.

Prints the share of unseen normal samples that each rule flags, averaged over
three kinds of data and three seeds.
"""

import numpy as np
from sklearn.datasets import make_moons

from nsa_test_lab import build_model
from nsa_test_lab.utils import generate_data

MODELS = ("VDetector", "RNSA", "GridNSA", "FtNSA", "VORNSA", "RChunkNSA")


def normal_data(kind, seed, n=1600):
    """Return normal samples only, shuffled."""
    if kind == "moons":
        return make_moons(n, noise=0.08, random_state=seed)[0]
    return generate_data(n_train=n, n_features=kind, random_state=seed)[0]


if __name__ == "__main__":
    print(f"{'false alarms':<14}{'predict 0.01':>14}{'predict 0.10':>14}"
          f"{'is_nonself':>12}{'held-out 1%':>13}")
    for name in MODELS:
        rates = []
        for kind in ("moons", 2, 8):  # 2 and 8 are numbers of features
            for seed in range(3):
                X = normal_data(kind, seed)
                X_train, X_holdout, X_new = X[:300], X[300:600], X[600:]
                strict, loose = (
                    build_model(name, contamination=c, random_state=seed)
                    .fit(X_train) for c in (0.01, 0.1))
                cut = np.quantile(strict.decision_function(X_holdout), 0.99)
                rates.append([strict.predict(X_new).mean(),
                              loose.predict(X_new).mean(),
                              strict.is_nonself(X_new).mean(),
                              (strict.decision_function(X_new) > cut).mean()])
        a, b, c, d = np.mean(rates, axis=0)
        print(f"{name:<14}{a:>14.1%}{b:>14.1%}{c:>12.1%}{d:>13.1%}")
