"""The user-defined detector of the paper (figure "A user-defined detector").

Usage: python custom_detector.py           (needs nsa-od 2.0.1)
Writes results/custom_detector.json.
"""

import json
from pathlib import Path

from nsa_test_lab.models._population import PopulationNSA
from nsa_test_lab.utils import evaluate, generate_data


class GaussianNSA(PopulationNSA):
    """Detectors moved by Gaussian mutation, shrinking step."""

    def _propose(self, space, rng, population, progress):
        step = 0.2 * (1.0 - progress)
        noise = rng.normal(scale=step, size=population.shape)
        return population + noise


X_train, X_test, y_test = generate_data(random_state=42)
model = GaussianNSA(random_state=0).fit(X_train)
result = evaluate(y_test, model.decision_function(X_test))
result["n_detectors"] = int(model.n_detectors_)
print(result)
(Path(__file__).parent / "results" / "custom_detector.json").write_text(json.dumps(result))
