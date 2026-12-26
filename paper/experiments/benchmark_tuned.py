"""Random search over the parameters of every detector and baseline.

The data sets, the splits and the seeds are those of benchmark_collections.py.
Every method gets the same budget: its default configuration and --configs - 1
configurations drawn at random from the search space below. The draws depend
only on the method's name, so a method is tried with the same configurations
on every data set.

To select a configuration without using the rows it is scored on, the test set
of each split is divided into two halves with the same share of anomalies. The
ROC AUC of every configuration is recorded on the whole test set and on each
half. make_tables.py selects on one half, reads the score on the other, and
swaps the halves.

Selecting a configuration needs labelled anomalies. Training does not: every
configuration is fitted on normal rows only.

The default configuration is stopped after --limit seconds, any other after
--search-limit seconds. Once three configurations of a method have been
stopped on a split, the rest are skipped.

Usage: python benchmark_tuned.py PYOD_DIR ADBENCH_DIR [dataset ...]
           [--seeds 0,1,2,3,4] [--configs 12] [--jobs 1] [--models A,B]
           (needs nsa-od 2.0.1)
Writes results/tuned/<dataset>__seed<seed>.csv and
results/tuned_configurations.json. A file that exists is not computed again,
unless --models names the methods to run again in it; the rows of the other
methods are then kept.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import json
import signal
import sys
import time
import warnings
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import OneClassSVM

sys.path.insert(0, str(Path(__file__).parent))  # for python -I

from benchmark_collections import BASELINES, TooLong, catalogue, load, split, write_rows

import nsa_test_lab  # noqa: E402
from nsa_test_lab import build_model, model_names
from nsa_test_lab.factory import parameter_names
from nsa_test_lab.utils.space import SelfSpace

# Candidate values of each parameter, for every detector that has it.
# self_radius and radius are multiples of the value the library would choose.
SEARCH = {
    "n_detectors": [32, 64, 128, 256, 512],
    "self_radius": [0.25, 0.5, 1.0, 2.0, 4.0],
    "sampling_margin": [0.0, 0.05, 0.1, 0.25, 0.5],
    "radius": [0.5, 1.0, 2.0],
    "n_bits": [16, 32, 64, 128],
    "match_rule": ["hamming", "rcb", "rchunk"],
    "chunk_size": [1, 2, 3],
    "n_grid": [4, 6, 8, 10, 12, 16],
    "n_permutations": [4, 8, 16, 32],
    "max_iter": [10, 30, 60],
    "max_age": [3, 5, 10],
    "optimization_iter": [5, 10, 15, 30],
    "target_coverage": [0.9, 0.99, 1.0],
    "edge_threshold": [0.3, 0.5, 0.7],
    "edge_inhibition": [0.25, 0.5, 0.75],
    "max_overlap": [0.2, 0.4, 0.7, 1.0],
    "leaf_size": [4, 8, 16, 32],
    "batch_size": [16, 64, 256],
    "detector_size": ["constant", "variable"],
    "outlier_fraction": [0.01, 0.05, 0.1],
    "self_detector_scale": [0.5, 1.0, 1.5, 2.0, 3.0],
    "n_clusters": [4, 8, 12, 24, 48],
    "n_levels": [3, 5, 6, 8],
    "n_flies": [3, 6, 12],
    "n_components": [1, 3, 5, 10],
    "boundary_quantile": [0.01, 0.05, 0.1],
    "suppression_angle": [90.0, 45.0, 135.0, 180.0],
    "suppression_rate": [1.0, 0.5, 2.0, 5.0],
    "n_reheats": [1, 2, 4],
    "population_size": [5, 10, 20],
    "n_groups": [2, 4, 8],
    "differential_weight": [0.3, 0.5, 0.8],
    "crossover_rate": [0.5, 0.7, 0.8, 0.9],
    "inertia": [0.4, 0.7, 0.9],
    "cognitive": [1.0, 1.4, 2.0],
    "social": [1.0, 1.4, 2.0],
    "mutation_scale": [0.05, 0.1, 0.2],
    "n_clones": [2, 4, 5, 10],
    "replace_fraction": [0.05, 0.1, 0.3],
    "feature_subsample": [0.3, 0.5, 0.7, 1.0],
    "n_positive": [None, 4, 32],
    "max_depth": [None, 2, 3, 4, 6, 8],
    "shapes": [["sphere", "box", "ellipsoid"], ["sphere"], ["sphere", "box"],
               ["sphere", "ellipsoid"]],
    "stretch": [1.5, 3.0, 5.0],
    "rule_size": [1, 2, 3],
    "tolerance": [0.1, 0.2, 0.4],
}

# Values that differ for one detector, because its default is not in the list
# above. None leaves the parameter out of the search.
OWN_SEARCH = {
    "AINSA": {"population_size": [8, 16, 32], "optimization_iter": [30, 100, 300]},
    # max_iter only matters for partial_fit.
    "OALIDetector": {"n_grid": [None, 4, 8, 16, 32], "max_iter": None},
}

# The first value of each list is the default of benchmark_collections.py.
# gamma is a multiple of scikit-learn's "scale".
BASELINE_SEARCH = {
    "1-NN": {"n_neighbors": [1, 2, 3, 5, 10, 20, 50],
             "distance": ["largest", "mean"]},
    "LOF": {"n_neighbors": [20, 5, 10, 35, 50, 100], "p": [2, 1]},
    "IsolationForest": {"n_estimators": [100, 50, 200, 400],
                        "max_samples": [256, 64, 128, 512, 1024],
                        "max_features": [1.0, 0.5, 0.75]},
    "OneClassSVM": {"gamma": [1.0, 0.01, 0.1, 0.3, 3.0, 10.0, 100.0],
                    "nu": [0.5, 0.01, 0.05, 0.1, 0.2]},
}


def search_space(name):
    if name in BASELINES:
        return BASELINE_SEARCH[name]
    values = {**SEARCH, **OWN_SEARCH.get(name, {})}
    return {key: values[key] for key in parameter_names(name) if values.get(key)}


def default_configuration(name):
    if name in BASELINES:
        return {key: values[0] for key, values in BASELINE_SEARCH[name].items()}
    values = build_model(name).get_params()
    config = {key: values[key] for key in search_space(name)}
    for key in ("self_radius", "radius"):
        if key in config:
            assert config[key] is None, (name, key)
            config[key] = 1.0
    if "shapes" in config:
        config["shapes"] = list(config["shapes"])
    for key, value in config.items():
        assert value in search_space(name)[key], (name, key, value)
    return config


def configurations(name, count):
    """The default configuration, then count - 1 distinct random ones."""
    rng = np.random.RandomState(zlib.crc32(name.encode()))
    space = search_space(name)
    configs = [default_configuration(name)]
    seen = {json.dumps(configs[0], sort_keys=True)}
    for _ in range(1000):
        if len(configs) == count:
            break
        config = {key: space[key][rng.randint(len(space[key]))] for key in sorted(space)}
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            configs.append(config)
    return configs


def detector(name, config, A, seed):
    """Builds a detector; A holds the training rows scaled to [0, 1]."""
    params = dict(config)
    self_factor = params.pop("self_radius", 1.0)
    radius_factor = params.pop("radius", 1.0)
    if self_factor != 1.0 or radius_factor != 1.0:
        space = SelfSpace(A, None, params["sampling_margin"])
        if self_factor != 1.0:
            space.self_radius *= self_factor
            params["self_radius"] = space.self_radius
        if radius_factor != 1.0:
            params["radius"] = radius_factor * space.packing_radius(
                np.random.RandomState(0), params["n_detectors"])
    if "shapes" in params:
        params["shapes"] = tuple(params["shapes"])
    # The threshold is not used, so skip its calibration.
    return build_model(name, random_state=seed, calibration_folds=None, **params)


def baseline_scores(name, config, A, B, seed):
    if name == "1-NN":
        k = min(config["n_neighbors"], len(A))
        distance = NearestNeighbors(n_neighbors=k).fit(A).kneighbors(B)[0]
        return distance[:, -1] if config["distance"] == "largest" else distance.mean(axis=1)
    if name == "LOF":
        k = min(config["n_neighbors"], len(A) - 1)
        model = LocalOutlierFactor(novelty=True, n_neighbors=k, p=config["p"])
        return -model.fit(A).score_samples(B)
    if name == "IsolationForest":
        model = IsolationForest(n_estimators=config["n_estimators"],
                                max_samples=min(config["max_samples"], len(A)),
                                max_features=config["max_features"], random_state=seed)
        return -model.fit(A).score_samples(B)
    gamma = "scale" if config["gamma"] == 1.0 else config["gamma"] / (A.shape[1] * A.var())
    return -OneClassSVM(gamma=gamma, nu=config["nu"]).fit(A).score_samples(B)


def halves(y_test, seed):
    """True for the rows of the first half; both halves get every other anomaly."""
    rng = np.random.RandomState(1000 + seed)
    first = np.zeros(len(y_test), dtype=bool)
    for label in (0, 1):
        rows = rng.permutation(np.flatnonzero(y_test == label))
        first[rows[::2]] = True
    return first


def _alarm(signum, frame):
    raise TooLong


def run(task):
    path, dataset, seed, count, limit, search_limit, out, only = task
    signal.signal(signal.SIGALRM, _alarm)
    warnings.simplefilter("ignore")
    X, y = load(Path(path))
    X_train, X_test, y_test = split(X, y, seed)
    del X
    scaler = MinMaxScaler().fit(X_train)
    A, B = scaler.transform(X_train), scaler.transform(X_test)
    first = halves(y_test, seed)
    header = ["dataset", "seed", "model", "config", "status", "roc_auc", "roc_auc_half1",
              "roc_auc_half2", "seconds"]
    rows = []
    for name in only or [*BASELINES, *model_names()]:
        stopped = 0
        for index, config in enumerate(configurations(name, count)):
            if stopped >= 3:
                rows.append([dataset, seed, name, index, "skipped", "", "", "", ""])
                continue
            start = time.perf_counter()
            status, aucs = "ok", ["", "", ""]
            signal.alarm(limit if index == 0 else search_limit)
            try:
                if name in BASELINES:
                    scores = baseline_scores(name, config, A, B, seed)
                else:
                    model = detector(name, config, A, seed).fit(X_train)
                    scores = model.decision_function(X_test)
                signal.alarm(0)
                aucs = [f"{roc_auc_score(y_test[rows], scores[rows]):.6f}"
                        for rows in (slice(None), first, ~first)]
            except TooLong:
                status, stopped = "too long", stopped + 1
            except Exception as error:  # noqa: BLE001
                signal.alarm(0)
                status = f"error: {type(error).__name__}: {str(error)[:80]}"
            seconds = time.perf_counter() - start
            rows.append([dataset, seed, name, index, status, *aucs, f"{seconds:.2f}"])
    write_rows(out, header, rows, 2, only)
    return out.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pyod_dir")
    parser.add_argument("adbench_dir")
    parser.add_argument("datasets", nargs="*")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--configs", type=int, default=12)
    parser.add_argument("--limit", type=int, default=600)
    parser.add_argument("--search-limit", type=int, default=120)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--out", default="tuned")
    parser.add_argument("--models", default="")
    args = parser.parse_args()
    only = args.models.split(",") if args.models else None
    found = catalogue(args.pyod_dir, args.adbench_dir)
    results = Path(__file__).parent / "results"
    out_dir = results / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    table = {name: configurations(name, args.configs) for name in [*BASELINES, *model_names()]}
    (results / f"{args.out}_configurations.json").write_text(json.dumps(table, indent=1) + "\n")

    tasks = []
    for dataset in args.datasets or found:
        path = found[dataset][1]
        for seed in (int(seed) for seed in args.seeds.split(",")):
            out = out_dir / f"{dataset}__seed{seed}.csv"
            if only or not out.exists():
                tasks.append((str(path), dataset, seed, args.configs, args.limit,
                              args.search_limit, out, only))
    # Large files first, so that the slowest tasks do not start last.
    tasks.sort(key=lambda task: -Path(task[0]).stat().st_size)
    print("nsa-od", nsa_test_lab.__version__, "-", len(tasks), "tasks", flush=True)
    with Pool(args.jobs, maxtasksperchild=1) as pool:
        for done, name in enumerate(pool.imap_unordered(run, tasks), 1):
            print(f"{done}/{len(tasks)} {name}", flush=True)


if __name__ == "__main__":
    main()
