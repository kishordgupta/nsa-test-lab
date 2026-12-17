# Scores and thresholds

`decision_function` ranks samples. To raise alarms you also need a cut-off.
There are three ways to get one.

| Method | Cut-off | Use it when |
| --- | --- | --- |
| Held-out data | You choose the false alarm rate | You have normal data to spare (recommended) |
| `is_nonself(X)` | 0, meaning a detector matches | You want a simple default |
| `predict(X)` | `threshold_`, set from `contamination` | You need PyOD's behaviour |

## Set the cut-off on held-out data

Keep some normal rows out of training and place the cut-off on their scores:

```{testcode}
import numpy as np
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_normal, X_test, y_test = generate_data(n_train=1000, n_test=1000,
                                         random_state=0)
X_train, X_holdout = X_normal[:600], X_normal[600:]

model = VDetector(random_state=0).fit(X_train)
cutoff = np.quantile(model.decision_function(X_holdout), 0.99)

alarms = model.decision_function(X_test) > cutoff
print(f"False alarms: {alarms[y_test == 0].mean():.1%}")
print(f"Detected:     {alarms[y_test == 1].mean():.1%}")
```

```{testoutput}
False alarms: 0.2%
Detected:     100.0%
```

The quantile 0.99 asks for about 1% false alarms. You need a few hundred
held-out rows for a rate that low.

## Why `predict` can raise too many alarms

As in PyOD, `contamination` places `threshold_` on the *training* scores. In
negative selection those scores are optimistic, because the detectors were built
to avoid exactly those rows. Fresh normal data scores higher.

With variable-radius detectors, many training rows also tie at the highest
score. Every small `contamination` then gives the same threshold.

This table shows how much unseen normal data each rule flags. It is the mean
over three kinds of data and three seeds, from
[`examples/false_alarm_rates.py`](https://github.com/kishordgupta/nsa-test-lab/blob/main/examples/false_alarm_rates.py):

| | `predict`, contamination 0.01 | `predict`, contamination 0.10 | `is_nonself` | Held-out, 1% target |
| --- | ---: | ---: | ---: | ---: |
| `VDetector` | 25.6% | 25.6% | 2.9% | 1.4% |
| `RNSA` | 3.2% | 11.5% | 0.6% | 1.1% |
| `GridNSA` | 1.9% | 10.4% | 0.9% | 1.2% |
| `FtNSA` | 15.1% | 26.1% | 3.4% | 1.5% |
| `VORNSA` | 41.6% | 41.6% | 4.8% | 1.4% |
| `RChunkNSA` | 10.7% | 10.7% | 10.7% | 0.4% |

`contamination` affects only `threshold_`, `labels_`, `predict` and
`predict_confidence`. It never changes the detectors or the scores.

## Probabilities and confidence

`predict_proba(X)` rescales scores to [0, 1]. `method="linear"` uses the range
of the training scores, and `method="unify"` uses their mean and standard
deviation. Both show rank, not a calibrated chance of being an anomaly.

`predict_confidence(X)` estimates how often `predict` would give the same answer
if the training data were drawn again.

## Custom threshold rules

`contamination` also accepts an object with an `eval(scores)` method that
returns 0 or 1 per training row. The thresholders of
[PyThresh](https://github.com/KulikDM/pythresh) have this method.

```{testcode}
class TwoSigma:
    def eval(self, scores):
        return (scores > scores.mean() + 2 * scores.std()).astype(int)

model = VDetector(contamination=TwoSigma(), random_state=0).fit(X_train)
print("Training rows flagged:", model.labels_.sum())
```

```{testoutput}
Training rows flagged: 0
```
