# Inspecting a model

## Detectors

Sphere-based models expose their detectors in scaled feature space:

```{testcode}
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_train, X_test, y_test = generate_data(random_state=42)
model = VDetector(random_state=42).fit(X_train)

print("Detectors:", model.n_detectors_)
print("Centers:  ", model.detectors_.shape)
print("Radii:    ", model.detector_radii_.shape)
```

```{testoutput}
Detectors: 84
Centers:   (84, 2)
Radii:     (84,)
```

`model.scaler_` converts between original and scaled units, and
`model.feature_indices_` lists the features in use:

```{testcode}
centers = model.scaler_.inverse_transform(model.detectors_)
print(centers.shape)
```

```{testoutput}
(84, 2)
```

Other detectors have their own attributes, listed on their
[API pages](../api/detectors.md).

## Coverage

`estimate_coverage` samples the non-self space and returns the share that the
detectors recognise. `VDetector` also tests its coverage while it trains:

```{testcode}
from nsa_test_lab.utils import estimate_coverage

print(f"Estimated coverage: {estimate_coverage(model, random_state=0):.0%}")
print(f"At least {model.coverage_lower_bound_:.0%} with 95% confidence")
print("Reached the 99% target:", model.coverage_reached_)
```

```{testoutput}
Estimated coverage: 98%
At least 95% with 95% confidence
Reached the 99% target: False
```

## Readable rules

`FuzzyNSA` learns rules on a few features each. `rules` prints them in the
original units:

```{testcode}
from nsa_test_lab import FuzzyNSA

model = FuzzyNSA(random_state=42).fit(X_train)
print(len(model.rules()), "rules")
print(model.rules(feature_names=["temperature", "load"])[0])
```

```{testoutput}
44 rules
IF temperature in (2.827, 6.601) AND load in (-2.768, 1.01) THEN non-self
```

In exchange for the rules, `FuzzyNSA` is less accurate than most detectors in
our [benchmark](../benchmarks.md).
