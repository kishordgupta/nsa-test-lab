"""ROC AUC of all detectors and four baselines on two public collections.

The collections are the 17 data sets of PyOD's own benchmark and the 47
"classical" data sets of ADBench. Fifteen data sets are in both; they are run
once, from PyOD's files, which leaves 49 data sets.

    PyOD:    https://github.com/yzhao062/pyod      notebooks/data/*.mat
    ADBench: https://github.com/Minqi824/ADBench   adbench/datasets/Classical/*.npz

Download the files into two folders and pass them to this script.

Protocol: each detector is trained on normal
rows only and tested on other normal rows plus anomalies. For every seed, up
to 5,000 normal rows are drawn; 60% of them are the training set and 40% go to
the test set, together with up to 1,000 anomalies.

A fit that raises an error, or that takes longer than --limit seconds, is
recorded as such and has no score.

Usage: python benchmark_collections.py PYOD_DIR ADBENCH_DIR [dataset ...]
           [--seeds 0,1,2,3,4] [--limit 600] [--models A,B]   (needs nsa-od 2.0.1)
Writes results/collections/<dataset>__seed<seed>.csv for each data set and seed,
so that data sets and seeds can run in parallel processes. With --models only
those methods are run, and the rows of the other methods in a file that exists
are kept.
"""

import argparse
import csv
import signal
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import OneClassSVM

import nsa_test_lab
from nsa_test_lab import build_model, model_names

BASELINES = ("1-NN", "LOF", "IsolationForest", "OneClassSVM")
MAX_NORMAL = 5000
MAX_ANOMALIES = 1000
# ADBench files that hold the same data as a file of PyOD.
IN_BOTH = {"cardio", "glass", "Ionosphere", "letter", "Lymphography", "mnist", "musk",
           "optdigits", "pendigits", "Pima", "satellite", "satimage-2", "shuttle",
           "vertebral", "vowels"}


def catalogue(pyod_dir, adbench_dir):
    """Maps a data set's name to (collection, file)."""
    found = {}
    for path in sorted(Path(pyod_dir).glob("*.mat")):
        found[path.stem] = ("PyOD", path)
    for path in sorted(Path(adbench_dir).glob("*.npz")):
        name = path.stem.split("_", 1)[1]
        if name not in IN_BOTH:
            # PyOD's wbc is a different file from ADBench's WBC.
            found["WBC-ADBench" if name == "WBC" else name] = ("ADBench", path)
    return found


def load(path):
    if path.suffix == ".mat":
        data = loadmat(path)
    else:
        data = np.load(path, allow_pickle=False)
    return np.asarray(data["X"], dtype=float), np.asarray(data["y"]).ravel().astype(int)


def split(X, y, seed):
    rng = np.random.RandomState(seed)
    normal = rng.permutation(np.flatnonzero(y == 0))[:MAX_NORMAL]
    anomalies = rng.permutation(np.flatnonzero(y == 1))[:MAX_ANOMALIES]
    cut = int(0.6 * len(normal))
    X_test = np.vstack([X[normal[cut:]], X[anomalies]])
    y_test = np.r_[np.zeros(len(normal) - cut), np.ones(len(anomalies))]
    return X[normal[:cut]], X_test, y_test


def baseline(name, X_train, X_test, seed):
    """Scores of a baseline on features scaled to [0, 1], as the detectors do."""
    scaler = MinMaxScaler().fit(X_train)
    A, B = scaler.transform(X_train), scaler.transform(X_test)
    if name == "1-NN":
        return NearestNeighbors(n_neighbors=1).fit(A).kneighbors(B)[0].ravel()
    if name == "LOF":
        return -LocalOutlierFactor(novelty=True).fit(A).score_samples(B)
    if name == "IsolationForest":
        return -IsolationForest(random_state=seed).fit(A).score_samples(B)
    return -OneClassSVM(gamma="scale").fit(A).score_samples(B)


def write_rows(out, header, fresh, column, only=None):
    """Writes a result file. With `only`, the rows that an existing file has for
    other methods are kept; `column` holds the method's name."""
    kept = []
    if only and out.exists():
        with out.open(newline="") as handle:
            kept = [row for row in list(csv.reader(handle))[1:] if row[column] not in only]
    partial = out.with_suffix(".part")
    with partial.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(kept + fresh)
    partial.rename(out)


class TooLong(Exception):
    pass


def _alarm(signum, frame):
    raise TooLong


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pyod_dir")
    parser.add_argument("adbench_dir")
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    seeds = [int(seed) for seed in args.seeds.split(",")]
    models = args.models.split(",") if args.models else [*BASELINES, *model_names()]
    found = catalogue(args.pyod_dir, args.adbench_dir)
    out_dir = Path(__file__).parent / "results" / "collections"
    out_dir.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGALRM, _alarm)
    warnings.simplefilter("ignore")

    for dataset in args.datasets or found:
        collection, path = found[dataset]
        X, y = load(path)
        for seed in seeds:
            out = out_dir / f"{dataset}__seed{seed}.csv"
            header = ["dataset", "collection", "n_rows", "n_anomalies", "n_features",
                      "n_train", "n_test", "model", "seed", "status", "roc_auc",
                      "average_precision", "seconds"]
            rows = []
            X_train, X_test, y_test = split(X, y, seed)
            for name in models:
                start = time.perf_counter()
                status, auc, precision = "ok", "", ""
                signal.alarm(args.limit)
                try:
                    if name in BASELINES:
                        scores = baseline(name, X_train, X_test, seed)
                    else:
                        # The threshold is not used, so skip its calibration.
                        model = build_model(name, random_state=seed,
                                            calibration_folds=None)
                        scores = model.fit(X_train).decision_function(X_test)
                    signal.alarm(0)
                    auc = f"{roc_auc_score(y_test, scores):.6f}"
                    precision = f"{average_precision_score(y_test, scores):.6f}"
                except TooLong:
                    status = "too long"
                except Exception as error:  # noqa: BLE001
                    signal.alarm(0)
                    status = f"error: {type(error).__name__}: {str(error)[:120]}"
                seconds = time.perf_counter() - start
                rows.append([dataset, collection, len(y), int(y.sum()), X.shape[1],
                             len(X_train), len(X_test), name, seed, status, auc,
                             precision, f"{seconds:.3f}"])
            write_rows(out, header, rows, 7, set(models) if args.models else None)
            print("nsa-od", nsa_test_lab.__version__, "->", out.name, flush=True)


if __name__ == "__main__":
    main()
