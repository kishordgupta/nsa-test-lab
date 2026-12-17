"""Fit one detector and inspect its scores, labels and detectors."""

from nsa_test_lab import VDetector
from nsa_test_lab.utils import estimate_coverage, evaluate, generate_data

if __name__ == "__main__":
    X_train, X_test, y_test = generate_data(contamination=0.1, random_state=42)

    model = VDetector(contamination=0.05, random_state=42)
    model.fit(X_train)

    print("Detectors:", model.n_detectors_)
    print(f"Covered non-self space: {estimate_coverage(model):.1%}")
    print("Test:", evaluate(y_test, model.decision_function(X_test)))
    print("Flagged by threshold_:", model.predict(X_test).sum())
    print("Matched by a detector:", model.is_nonself(X_test).sum())
