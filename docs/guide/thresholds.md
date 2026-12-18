# Scores and thresholds

`decision_function` ranks samples. To raise alarms you also need a cut-off.
There are three ways to get one.

| Method | Cut-off | Use it when |
| --- | --- | --- |
| `predict(X)` | `threshold_`, set from `contamination` | You want to choose the false alarm rate (recommended) |
| `is_nonself(X)` | 0, meaning a detector matches | You want the plain negative selection decision |
| Your own held-out data | You compute it | You have normal data to spare and want full control |

## Choose the false alarm rate with `contamination`

`predict` flags about a `contamination` share of new normal data:

```{testcode}
import numpy as np
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_normal, X_test, y_test = generate_data(n_train=1000, n_test=1000,
                                         random_state=0)
X_train, X_unseen = X_normal[:600], X_normal[600:]

model = VDetector(contamination=0.05, random_state=0).fit(X_train)

print(f"False alarms on unseen normal data: {model.predict(X_unseen).mean():.1%}")
print(f"Anomalies detected: {model.predict(X_test)[y_test == 1].mean():.1%}")
```

```{testoutput}
False alarms on unseen normal data: 4.5%
Anomalies detected: 100.0%
```

`contamination` affects only `threshold_`, `labels_`, `predict` and
`predict_confidence`. It never changes the detectors or the scores.

### How the threshold is set

The detectors are built to avoid the training rows, so those rows score lower
than new normal data. A threshold placed on their scores is too low. PyOD
places it there, and so did nsa-od 1.0, which then flagged far more than
`contamination`.

`fit` now splits the training rows into `calibration_folds` parts (5 by
default). For each part it generates the detectors again without that part and
scores the part with them. Every training row gets a score from detectors that
never saw it, and `threshold_` is placed on those scores. They are stored in
`decision_scores_`.

The detectors you use afterwards are still generated from all rows.
`calibration_folds` does not change them, and it does not change
`decision_function` or `is_nonself`.

### What it costs

`fit` generates the detectors once more for every fold, so with the default it
takes five to six times longer. Scoring new data is as fast as before.

A lower false alarm rate also means fewer anomalies flagged. Raise
`contamination` if `predict` misses too many.

The result is slightly cautious: with 5 folds, each part is scored by detectors
that saw only 80% of the rows, so `predict` tends to flag a little less than
`contamination`. More folds bring it closer and take longer.

Set `calibration_folds=None` to place the threshold on the training scores, as
PyOD does. Fitting is then fastest, and `predict` raises more alarms.

### Measured rates

This table shows how much unseen normal data each rule flags. It is the mean
over three kinds of data and three seeds, from
[`examples/false_alarm_rates.py`](https://github.com/kishordgupta/nsa-test-lab/blob/main/examples/false_alarm_rates.py):

| | `predict`, 1% | `predict`, 10% | No folds, 1% | No folds, 10% | `is_nonself` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `VDetector` | 1.4% | 8.6% | 25.6% | 25.6% | 2.9% |
| `RNSA` | 1.5% | 9.5% | 3.2% | 11.5% | 0.6% |
| `GridNSA` | 1.3% | 9.7% | 1.9% | 10.4% | 0.9% |
| `FtNSA` | 1.5% | 8.3% | 15.1% | 26.1% | 3.4% |
| `VORNSA` | 1.0% | 8.4% | 41.6% | 41.6% | 4.8% |
| `RChunkNSA` | 0.6% | 6.4% | 10.7% | 10.7% | 10.7% |

The percentages in the headings are the values of `contamination`. "No folds"
means `calibration_folds=None`.

A rate as low as 1% needs a few hundred training rows. With fewer, the
threshold rests on one or two scores and the rate varies from run to run.
Detectors with only a few distinct scores, such as `RChunkNSA`, `BinaryNSA` and
`MatrixNSA`, cannot hit every rate and stay below the target.

### Online detectors

`NSSAC`, `OALFBNSA` and `OALIDetector` keep the detectors of every fold and
update them in `partial_fit`, so the threshold stays valid as they learn. The
fitted model is larger for it: it holds one extra copy of the detectors and of
most self samples per fold.

## Set the cut-off on your own held-out data

If you keep some normal rows out of training, you can place the cut-off on
their scores yourself. This works with any detector and any rule:

```{testcode}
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

## Probabilities and confidence

`predict_proba(X)` rescales scores to [0, 1]. `method="linear"` uses the range
of `decision_scores_`, and `method="unify"` uses their mean and standard
deviation. Both show rank, not a calibrated chance of being an anomaly.

`predict_confidence(X)` estimates how often `predict` would give the same answer
if the training data were drawn again.

## Custom threshold rules

`contamination` also accepts an object with an `eval(scores)` method. It
receives `decision_scores_` and returns 0 or 1 per training row. The thresholders of
[PyThresh](https://github.com/KulikDM/pythresh) have this method.

```{testcode}
class TwoSigma:
    def eval(self, scores):
        return (scores > scores.mean() + 2 * scores.std()).astype(int)

model = VDetector(contamination=TwoSigma(), random_state=0).fit(X_train)
print("Training rows flagged:", model.labels_.sum())
```

```{testoutput}
Training rows flagged: 13
```
