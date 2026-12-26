"""Why does ChaoticNSA differ between the languages on the 10-feature data?

Records, while the Python detector is fitted, the starting point of its
logistic map (one uniform draw per feature) and every value that
numpy.arcsin receives and returns. chaotic_check.mjs then replays the
JavaScript fit with these values substituted.

Usage: python cross_language.py && python chaotic_check.py && node chaotic_check.mjs
"""

import json
import struct
from pathlib import Path

import numpy as np

from nsa_test_lab import ChaoticNSA

results = Path(__file__).parent / "results"
case = json.loads((results / "cross_language.json").read_text())["cases"]["10"]
starts, arcsin = [], {}


def bits(value):
    return struct.pack(">d", value).hex()


class RecordingGenerator:
    """Passes everything on to the generator and keeps its uniform draws."""

    def __init__(self, rng):
        self._rng = rng

    def __getattr__(self, name):
        return getattr(self._rng, name)

    def uniform(self, *args, **kwargs):
        out = self._rng.uniform(*args, **kwargs)
        starts.append([bits(value) for value in np.ravel(out)])
        return out


class Recorded(ChaoticNSA):
    def _generate(self, space, rng):
        return super()._generate(space, RecordingGenerator(rng))


original = np.arcsin


def recording(values):
    out = original(values)
    for a, b in zip(np.ravel(values), np.ravel(out)):
        arcsin[bits(a)] = bits(b)
    return out


np.arcsin = recording
model = Recorded(random_state=0, calibration_folds=None).fit(np.array(case["X_train"]))
np.arcsin = original
reference = np.array(case["models"]["ChaoticNSA"]["scores"])
assert np.array_equal(model.decision_function(np.array(case["X_test"])), reference)
print(len(starts), "starting point(s) and", len(arcsin), "arcsin results recorded")

# The uniform draw itself: NumPy against low + (high - low) * u in two steps.
draws = np.random.RandomState(0).uniform(0.05, 0.95, size=100_000)
steps = 0.05 + (0.95 - 0.05) * np.random.RandomState(0).random_sample(100_000)
share = float(np.mean(draws != steps))
print(f"{share:.1%} of NumPy's uniform draws differ in the last bit "
      "from the two-step result")
(results / "chaotic_recorded.json").write_text(json.dumps(
    {"starts": starts, "arcsin": arcsin, "numpy_uniform_last_bit_share": share}))
