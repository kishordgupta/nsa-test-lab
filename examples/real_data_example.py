"""Compare detectors with a nearest-neighbour baseline on real data.

Uses three datasets bundled with scikit-learn. One class is normal, and the
detectors are trained on 60% of it. Results are averaged over five splits.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

from nsa_test_lab import build_model

DATASETS = {
    # name: (loader, label of the normal class)
    "breast cancer": (load_breast_cancer, 1),
    "wine": (load_wine, 0),
    "digits": (load_digits, 1),
}
MODELS = ("VDetector", "VORNSA", "FtNSA", "ClonalNSA", "MNSA", "RChunkNSA")


def split(X, normal, seed):
    order = np.random.RandomState(seed).permutation(np.flatnonzero(normal))
    cut = int(0.6 * len(order))
    X_test = np.vstack([X[order[cut:]], X[~normal]])
    y_test = np.r_[np.zeros(len(order) - cut), np.ones(np.sum(~normal))]
    return X[order[:cut]], X_test, y_test


def nearest_neighbour(X_train, X_test):
    scaler = MinMaxScaler().fit(X_train)
    model = NearestNeighbors(n_neighbors=1).fit(scaler.transform(X_train))
    return model.kneighbors(scaler.transform(X_test))[0].ravel()


if __name__ == "__main__":
    print(f"{'ROC AUC':<14}" + "".join(f"{name:>15}" for name in DATASETS))
    for name in ("1-NN", *MODELS):
        cells = []
        for loader, label in DATASETS.values():
            X, y = loader(return_X_y=True)
            aucs = []
            for seed in range(5):
                X_train, X_test, y_test = split(X, y == label, seed)
                scores = (nearest_neighbour(X_train, X_test)
                          if name == "1-NN" else
                          build_model(name, random_state=seed).fit(
                              X_train).decision_function(X_test))
                aucs.append(roc_auc_score(y_test, scores))
            cells.append(f"{np.mean(aucs):>15.3f}")
        print(f"{name:<14}" + "".join(cells))
