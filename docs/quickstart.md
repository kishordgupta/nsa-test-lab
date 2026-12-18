# Quickstart

## Train on normal data

Every row you pass to `fit` counts as normal. `generate_data` returns a clean
training set, and a test set in which 20 of 200 rows are anomalies.

```{testcode}
from nsa_test_lab import VDetector
from nsa_test_lab.utils import evaluate, generate_data

X_train, X_test, y_test = generate_data(random_state=42)

model = VDetector(random_state=42)
model.fit(X_train)
```

## Score and flag new data

```{testcode}
scores = model.decision_function(X_test)  # higher is more abnormal
alarms = model.is_nonself(X_test)         # True where a detector matches

print("Alarms:", alarms.sum())
print("Anomalies caught:", alarms[y_test == 1].sum(), "of", y_test.sum())
print("ROC AUC:", round(evaluate(y_test, scores)["roc_auc"], 3))
```

```{testoutput}
Alarms: 24
Anomalies caught: 20 of 20
ROC AUC: 1.0
```

The model found every anomaly and raised 4 false alarms on 180 normal rows.

## Use the PyOD methods

The PyOD methods are there too, so you can swap a detector into existing code.

```{testcode}
labels = model.predict(X_test)        # 1 is an outlier
proba = model.predict_proba(X_test)   # columns: inlier, outlier

print(labels.shape, proba.shape)
```

```{testoutput}
(200,) (200, 2)
```

:::{note}
`predict` and `is_nonself` use different cut-offs. `predict` flags about a
`contamination` share of new normal data (10% by default), and `is_nonself`
flags what a detector matches. [Scores and thresholds](guide/thresholds.md)
explains both.
:::

## Try another detector

All 43 detectors work the same way. Create one by class or by name:

```{testcode}
from nsa_test_lab import build_model, model_names

print(len(model_names()), "detectors")
for name in ("RNSA", "GridNSA", "FuzzyNSA"):
    other = build_model(name, random_state=42).fit(X_train)
    auc = evaluate(y_test, other.decision_function(X_test))["roc_auc"]
    print(f"{name:<10}{auc:.2f}")
```

```{testoutput}
43 detectors
RNSA      0.99
GridNSA   1.00
FuzzyNSA  0.97
```

## Next steps

- [How negative selection works](guide/concepts.md)
- [Choosing a detector](guide/choosing.md)
- [Tutorial on real data](tutorials/real_data.md)
