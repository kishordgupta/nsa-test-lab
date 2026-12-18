# Write your own detector

Subclass `BaseSphereNSA` and implement `_generate`. The base class validates
input, scales features, scores samples and sets the threshold.

This detector keeps random spheres that avoid self:

```{testcode}
from nsa_test_lab.models import BaseSphereNSA
from nsa_test_lab.utils import evaluate, generate_data

class RandomNSA(BaseSphereNSA):
    """Keep random detectors that tolerate every self sample."""

    def _generate(self, space, rng):
        centers = space.sample(rng, self._budget)
        radii = space.clearance(centers)  # negative inside a self ball
        return self._mature(space, centers, radii)

X_train, X_test, y_test = generate_data(random_state=0)
model = RandomNSA(n_detectors=100, random_state=0).fit(X_train)
print(f"{evaluate(y_test, model.decision_function(X_test))['roc_auc']:.2f}")
```

```{testoutput}
1.00
```

## What `_generate` receives

`space`
: A `SelfSpace` with the scaled self samples, the self radius and the bounds.
  `space.clearance(points)` gives the largest radius at each point that avoids
  self.

`rng`
: A NumPy `RandomState`. Use no other source of randomness, so that
  `random_state` makes results repeatable.

`fit` calls `_generate` once for all rows and once more for each of the
`calibration_folds`, with some rows left out and `rng` rewound to the same
state. Do not keep state between calls.

Return centers and radii. `self._mature` drops candidates without a positive
radius and those already covered, and stops at `n_detectors`.

## Other shapes

Subclass `BaseNSA` and implement two methods:

`_fit_detectors(space, rng)`
: Store the detectors as attributes that end in an underscore.

`_score(Z)`
: Return one number per scaled row, above 0 for non-self. It must not depend on
  the other rows.

## Rules

- `__init__` only stores its arguments, under the same names. scikit-learn
  relies on this. Pass the arguments of the base class on to it, including
  `calibration_folds`.
- No detector may match a self sample. Raise a `ValueError` if none can be built.

To add your detector to the package, follow
[Contributing](contributing.md#adding-a-detector).
