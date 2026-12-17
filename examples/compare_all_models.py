"""Fit every detector on the same data and print a comparison."""

import time

from nsa_test_lab import build_model, model_info, model_names
from nsa_test_lab.utils import evaluate, generate_data

if __name__ == "__main__":
    X_train, X_test, y_test = generate_data(n_features=3, random_state=42)
    print(f"{'model':<20}{'family':<18}{'ROC AUC':>8}{'seconds':>9}")
    for name in model_names():
        started = time.perf_counter()
        model = build_model(name, random_state=42).fit(X_train)
        auc = evaluate(y_test, model.decision_function(X_test))["roc_auc"]
        seconds = time.perf_counter() - started
        print(f"{name:<20}{model_info(name).family:<18}"
              f"{auc:>8.3f}{seconds:>9.2f}")
