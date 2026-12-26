"""ROC AUC when only a few normal rows are available for training (cold start).

The data sets, the splits, the seeds and the test sets are those of
benchmark_collections.py. Each method is trained on the first 10, 25, 50 and
100 rows of the training set (all of them when it has fewer), in two
representations:

    native   the original features;
    pca2     the first two principal components. The scaling and the
             projection are fitted on the training rows that are used.

For pca2 the whole training set is used as well. For native features that
case is in results/collections; only the kernel density estimate, which
benchmark_collections.py does not have, is computed here.

All methods use their default parameters. The baselines are those of
benchmark_collections.py and a Gaussian kernel density estimate with Scott's
bandwidth.

Usage: python benchmark_cold_start.py PYOD_DIR ADBENCH_DIR [dataset ...]
           [--seeds 0,1,2,3,4] [--limit 120] [--jobs 1] [--models A,B]
           (needs nsa-od 2.0.1)
Writes results/cold_start/<dataset>__seed<seed>.csv. A file that exists is not
computed again, unless --models names the methods to run again in it; the rows
of the other methods are then kept.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import signal
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).parent))  # for python -I

from benchmark_collections import (
    BASELINES,
    TooLong,
    baseline,
    catalogue,
    load,
    split,
    write_rows,
)

import nsa_test_lab  # noqa: E402
from nsa_test_lab import build_model, model_names

SIZES = (10, 25, 50, 100)


def kde(X_train, X_test):
    scaler = MinMaxScaler().fit(X_train)
    model = KernelDensity(bandwidth="scott").fit(scaler.transform(X_train))
    return -model.score_samples(scaler.transform(X_test))


def project(X_train, X_test, seed):
    """The first two principal components of features scaled to [0, 1]."""
    scaler = MinMaxScaler().fit(X_train)
    pca = PCA(n_components=2, random_state=seed).fit(scaler.transform(X_train))
    return pca.transform(scaler.transform(X_train)), pca.transform(scaler.transform(X_test))


def _alarm(signum, frame):
    raise TooLong


def run(task):
    path, dataset, seed, limit, out, only = task
    signal.signal(signal.SIGALRM, _alarm)
    warnings.simplefilter("ignore")
    X, y = load(Path(path))
    X_train, X_test, y_test = split(X, y, seed)
    del X
    everything = [*BASELINES, "KDE", *model_names()]
    cases = [("native", size, everything) for size in SIZES]
    cases.append(("native", "all", ["KDE"]))
    cases += [("pca2", size, everything) for size in (*SIZES, "all")]
    header = ["dataset", "seed", "features", "size", "n_train", "model", "status", "roc_auc",
              "average_precision", "seconds"]
    results = []
    for features, size, models in cases:
        rows = X_train if size == "all" else X_train[:size]
        A, B = (rows, X_test) if features == "native" else project(rows, X_test, seed)
        for name in (m for m in models if not only or m in only):
            start = time.perf_counter()
            status, auc, precision = "ok", "", ""
            signal.alarm(limit)
            try:
                if name == "KDE":
                    scores = kde(A, B)
                elif name in BASELINES:
                    scores = baseline(name, A, B, seed)
                else:
                    model = build_model(name, random_state=seed, calibration_folds=None)
                    scores = model.fit(A).decision_function(B)
                signal.alarm(0)
                auc = f"{roc_auc_score(y_test, scores):.6f}"
                precision = f"{average_precision_score(y_test, scores):.6f}"
            except TooLong:
                status = "too long"
            except Exception as error:  # noqa: BLE001
                signal.alarm(0)
                status = f"error: {type(error).__name__}: {str(error)[:80]}"
            seconds = time.perf_counter() - start
            results.append([dataset, seed, features, size, len(rows), name, status, auc,
                            precision, f"{seconds:.2f}"])
    write_rows(out, header, results, 5, only)
    return out.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pyod_dir")
    parser.add_argument("adbench_dir")
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="cold_start")
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    only = args.models.split(",") if args.models else None
    found = catalogue(args.pyod_dir, args.adbench_dir)
    out_dir = Path(__file__).parent / "results" / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = []
    for dataset in args.datasets or found:
        for seed in (int(seed) for seed in args.seeds.split(",")):
            out = out_dir / f"{dataset}__seed{seed}.csv"
            if only or not out.exists():
                tasks.append((str(found[dataset][1]), dataset, seed, args.limit, out, only))
    tasks.sort(key=lambda task: -Path(task[0]).stat().st_size)
    print("nsa-od", nsa_test_lab.__version__, "-", len(tasks), "tasks", flush=True)
    with Pool(args.jobs, maxtasksperchild=1) as pool:
        for done, name in enumerate(pool.imap_unordered(run, tasks), 1):
            print(f"{done}/{len(tasks)} {name}", flush=True)


if __name__ == "__main__":
    main()
