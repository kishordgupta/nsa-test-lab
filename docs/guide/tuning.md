# Tuning

The defaults are a reasonable start. If results are poor, work through this list
in order.

## 1. Prepare the features

This matters more than any parameter.

- **Drop irrelevant features.** They add noise to every distance.
- **Do not rescale.** The detectors do it, so units make no difference.
- **Transform heavy tails**, for example with a logarithm. One extreme training
  value squeezes all others together.
- **Reduce many features** with PCA or a similar method. The
  [tutorial](../tutorials/real_data.md#reduce-the-features) shows the effect.

## 2. Set `self_radius`

This is the main trade-off. A larger radius means fewer false alarms and more
missed anomalies.

```{eval-rst}
.. plot:: plots/self_radius.py
   :alt: Two line charts over self_radius from 0.02 to 0.2. Detected anomalies fall from 97.0 to 59.4 percent. False alarms fall from 8.4 to 0.1 percent, mostly before 0.05.

   ``VDetector`` with ``is_nonself``, mean of the 15 benchmark datasets and
   three data seeds.
```

The unit is distance in scaled feature space, where each feature spans 0 to 1.
The default `None` estimates the radius from the spacing of the training data.
Start from that estimate:

```{testcode}
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_train, X_test, y_test = generate_data(random_state=42)
model = VDetector(random_state=42).fit(X_train)
radius = model.space_.self_radius
print(f"Estimated: {radius:.3f}")

for factor in (1, 2, 4):
    model = VDetector(self_radius=factor * radius, random_state=42)
    alarms = model.fit(X_train).is_nonself(X_test)
    print(f"x{factor}: {alarms[y_test == 0].sum()} false alarms, "
          f"{alarms[y_test == 1].sum()} of 20 detected")
```

```{testoutput}
Estimated: 0.031
x1: 4 false alarms, 20 of 20 detected
x2: 1 false alarms, 20 of 20 detected
x4: 0 false alarms, 20 of 20 detected
```

## 3. Check the coverage

If anomalies are missed, see whether detectors reach them:

```{testcode}
from nsa_test_lab.utils import estimate_coverage

for n_detectors in (8, 32, 128):
    model = VDetector(n_detectors=n_detectors, random_state=42).fit(X_train)
    coverage = estimate_coverage(model, random_state=0)
    print(f"{n_detectors:>3} allowed, {model.n_detectors_:>2} used, "
          f"{coverage:.0%} covered")
```

```{testoutput}
:options: +NORMALIZE_WHITESPACE

  8 allowed,  8 used, 79% covered
 32 allowed, 32 used, 97% covered
128 allowed, 84 used, 98% covered
```

Raise `n_detectors` while coverage is low. If `n_detectors_` stays below the
limit, raise `max_candidates` too. Coverage measures space, not anomalies, so
high coverage does not guarantee detection.

## Other common parameters

`sampling_margin` (default 0.5)
: How far the box extends beyond the training range on each side. Everything
  outside it is non-self.

`random_state`
: Seed. Set it for repeatable results. To see how much luck is involved, try a
  few seeds and compare.

`contamination` (default 0.1)
: The share of new normal data that `predict` flags. It only moves the cut-off
  of `predict`. See [Scores and thresholds](thresholds.md).

`calibration_folds` (default 5)
: How many times `fit` generates the detectors again to set that cut-off.
  `None` skips this: fitting is five to six times faster, and `predict` raises
  more false alarms.

Parameters that only some detectors have are on their
[API pages](../api/detectors.md).

## Search automatically

With a few labelled anomalies you can search with any scorer. Train on normal
data only and score on a mixed validation set:

```{testcode}
from sklearn.model_selection import ParameterGrid
from nsa_test_lab.utils import evaluate

grid = ParameterGrid({"self_radius": [0.02, 0.05, 0.1],
                      "n_detectors": [64, 256]})

def quality(params):
    model = VDetector(random_state=0, **params).fit(X_train)
    return evaluate(y_test, model.decision_function(X_test))["roc_auc"]

best = max(grid, key=quality)
print(sorted(best))
```

```{testoutput}
['n_detectors', 'self_radius']
```

Report the final result on data that the search has not seen.
