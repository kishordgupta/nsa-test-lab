"""Benchmark the detectors on synthetic datasets and write a report."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

from .. import __version__
from ..factory import MODEL_INFO, build_model, model_names
from .datasets import dataset_names, load_datasets

__all__ = ["main", "run_benchmark"]


class _KNNBaseline:
    """Distance to the nearest training sample, thresholded like PyOD."""

    def __init__(self, contamination, random_state=None):
        self.contamination = contamination

    def fit(self, X):
        self._scaler = MinMaxScaler().fit(X)
        self._nn = NearestNeighbors(n_neighbors=1).fit(
            self._scaler.transform(X))
        self._cut = np.quantile(self._nn.kneighbors()[0],
                                1 - self.contamination)
        return self

    def decision_function(self, X):
        return self._nn.kneighbors(self._scaler.transform(X))[0].ravel()

    def predict(self, X):
        return (self.decision_function(X) > self._cut).astype(int)


class _ForestBaseline:
    """scikit-learn's IsolationForest with PyOD's score orientation."""

    def __init__(self, contamination, random_state=None):
        self._model = IsolationForest(contamination=contamination,
                                      random_state=random_state)

    def fit(self, X):
        self._model.fit(X)
        return self

    def decision_function(self, X):
        return -self._model.score_samples(X)

    def predict(self, X):
        return (self._model.predict(X) == -1).astype(int)


BASELINES = {"1-NN (baseline)": _KNNBaseline,
             "IsolationForest (baseline)": _ForestBaseline}


def _run_one(dataset, name, detectors, optimization_iter, seed):
    row = {"dataset": dataset.name, "model": name, "seed": seed,
           "family": MODEL_INFO[name].family if name in MODEL_INFO
           else "baseline",
           "n_features": dataset.X_train.shape[1]}
    if name in BASELINES:
        model = BASELINES[name](dataset.contamination, random_state=seed)
    else:
        model = build_model(name, contamination=dataset.contamination,
                            n_detectors=detectors,
                            optimization_iter=optimization_iter,
                            random_state=seed)
    try:
        started = time.perf_counter()
        model.fit(dataset.X_train)
        fitted = time.perf_counter()
        scores = model.decision_function(dataset.X_test)
        scored = time.perf_counter()
        row.update(
            roc_auc=round(float(roc_auc_score(dataset.y_test, scores)), 6),
            average_precision=round(float(average_precision_score(
                dataset.y_test, scores)), 6),
            f1=round(float(f1_score(dataset.y_test,
                                    model.predict(dataset.X_test),
                                    zero_division=0)), 6),
            fit_seconds=round(fitted - started, 4),
            score_seconds=round(scored - fitted, 4), error="")
    except Exception as exc:  # One failure must not end a long run.
        row.update(roc_auc=None, average_precision=None, f1=None,
                   fit_seconds=None, score_seconds=None,
                   error=f"{type(exc).__name__}: {exc}")
    return row


def run_benchmark(datasets=("all",), models=("all",), detectors=128,
                  optimization_iter=15, seeds=(42,), baselines=True):
    """Run every combination and return one result dict per run."""
    names = model_names() if "all" in models else list(models)
    unknown = sorted(set(names) - set(model_names()))
    if unknown:
        raise ValueError(f"Unknown model(s): {', '.join(unknown)}")
    if baselines:
        names = names + list(BASELINES)
    return [_run_one(dataset, name, detectors, optimization_iter, seed)
            for seed in seeds
            for dataset in load_datasets(datasets, seed)
            for name in names]


def _averages(rows, key, metric):
    groups = defaultdict(list)
    for row in rows:
        if row[metric] is not None:
            groups[row[key]].append(row[metric])
    return {name: mean(values) for name, values in groups.items()}


def write_report(rows, path, detectors, optimization_iter):
    """Write a Markdown summary of the results."""
    failed = [row for row in rows if row["error"]]
    auc, ap, f1, fit = (_averages(rows, "model", m) for m in (
        "roc_auc", "average_precision", "f1", "fit_seconds"))
    family = {row["model"]: row["family"] for row in rows}
    seeds = sorted({row["seed"] for row in rows})
    lines = [
        "# Benchmark report", "",
        f"nsa-od {__version__}. Regenerate with `nsa-benchmark`.", "",
        f"- Datasets: {len({r['dataset'] for r in rows})} synthetic, trained "
        "on normal samples only",
        f"- Seeds: {', '.join(map(str, seeds))} (data and detector)",
        f"- Settings: `n_detectors={detectors}`, "
        f"`optimization_iter={optimization_iter}`, other defaults",
        f"- Runs: {len(rows)}, failed: {len(failed)}", "",
        "Scores come from the detectors alone. The baselines show what "
        "simple methods reach on the same data.", "",
        "## Mean results per model", "",
        "| Rank | Model | Family | ROC AUC | Avg. precision | F1 | Fit (s) |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    for rank, name in enumerate(sorted(auc, key=auc.get, reverse=True), 1):
        lines.append(f"| {rank} | {name} | {family[name]} | {auc[name]:.4f} "
                     f"| {ap[name]:.4f} | {f1[name]:.4f} | {fit[name]:.3f} |")
    lines += ["", "## Dataset difficulty", "",
              "| Dataset | Features | Mean AUC | Best model | Best AUC |",
              "| --- | ---: | ---: | --- | ---: |"]
    by_dataset = _averages(rows, "dataset", "roc_auc")
    for name in sorted(by_dataset, key=by_dataset.get):
        part = [r for r in rows if r["dataset"] == name]
        scores = _averages(part, "model", "roc_auc")
        best = max(scores, key=scores.get)
        lines.append(f"| {name} | {part[0]['n_features']} | "
                     f"{by_dataset[name]:.4f} | {best} | "
                     f"{scores[best]:.4f} |")
    if failed:
        lines += ["", "## Failed runs", ""]
        lines += [f"- {r['dataset']} / {r['model']} / seed {r['seed']}: "
                  f"`{r['error']}`" for r in failed]
    lines += ["", "## Reading these numbers", "",
              "The datasets are small, synthetic and mostly two-dimensional, "
              "so many models score close to 1.0 and small differences in "
              "rank mean little. Use your own data to choose a model.", "",
              "F1 uses `predict`. Its threshold is set so that about a "
              "`contamination` share of new normal data is flagged, and "
              "`contamination` is the share of anomalies in each test set. "
              "Fit time includes the folds that set this threshold.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def build_parser():
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(prog="nsa-benchmark",
                                     description=__doc__)
    parser.add_argument("--datasets", default="all",
                        help="comma-separated names or 'all': "
                        + ", ".join(dataset_names()))
    parser.add_argument("--models", default="all",
                        help="comma-separated names or 'all': "
                        + ", ".join(model_names()))
    parser.add_argument("--detectors", type=int, default=128)
    parser.add_argument("--optimization-iter", type=int, default=15)
    parser.add_argument("--seeds", default="42",
                        help="comma-separated random seeds")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--output", default="reports",
                        help="directory for results.csv, results.json and "
                        "experimental_report.md")
    parser.add_argument("--version", action="version", version=__version__)
    return parser


def _split(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv=None):
    """Command-line entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        rows = run_benchmark(_split(args.datasets), _split(args.models),
                             args.detectors, args.optimization_iter,
                             [int(seed) for seed in _split(args.seeds)],
                             baselines=not args.no_baselines)
    except ValueError as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "results.csv").open("w", newline="",
                                       encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "results.json").write_text(json.dumps(rows, indent=1) + "\n",
                                         encoding="utf-8")
    write_report(rows, output / "experimental_report.md", args.detectors,
                 args.optimization_iter)
    failed = sum(bool(row["error"]) for row in rows)
    print(f"Wrote {len(rows)} runs to {output} ({failed} failed)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
