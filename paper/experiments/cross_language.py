"""Python half of the cross-language comparison.

Fits every detector on three synthetic data sets and stores the data, the
scores of the test rows and the fit times in results/cross_language.json.
cross_language.mjs then fits the JavaScript detectors on the same data.

Usage: python cross_language.py            (needs nsa-od 1.1.0)
"""

import json
import time
from pathlib import Path

import numpy as np

import nsa_test_lab
from nsa_test_lab import build_model, model_names
from nsa_test_lab.utils import generate_data

REPEATS = 5


def main():
    cases = {}
    for n_features in (2, 5, 10):
        X_train, X_test, y_test = generate_data(
            n_train=500, n_test=500, n_features=n_features, contamination=0.2,
            random_state=n_features)
        models = {}
        for name in model_names():
            seconds = []
            for _ in range(REPEATS):
                model = build_model(name, random_state=0, calibration_folds=None)
                start = time.perf_counter()
                model.fit(X_train)
                seconds.append(time.perf_counter() - start)
            models[name] = {
                "scores": model.decision_function(X_test).tolist(),
                "fit_seconds": float(np.median(seconds)),
            }
            print(n_features, name, f"{np.median(seconds):.4f}", flush=True)
        cases[str(n_features)] = {
            "X_train": X_train.tolist(), "X_test": X_test.tolist(),
            "y_test": np.asarray(y_test).tolist(), "models": models,
        }
    out = Path(__file__).parent / "results" / "cross_language.json"
    out.write_text(json.dumps({"python_version": nsa_test_lab.__version__,
                               "repeats": REPEATS, "cases": cases}))
    print("->", out)


if __name__ == "__main__":
    main()
