# nsa-od

Negative selection algorithms (NSA) for anomaly detection in Python, with the
same API as [PyOD](https://github.com/yzhao062/pyod).

**[Documentation](https://kishordgupta.github.io/nsa-test-lab/)** ·
**[Live demo](https://kishordgupta.github.io/nsa-od-js/demo/)**

[![test](https://github.com/kishordgupta/nsa-test-lab/actions/workflows/test.yml/badge.svg)](https://github.com/kishordgupta/nsa-test-lab/actions/workflows/test.yml)
[![docs](https://github.com/kishordgupta/nsa-test-lab/actions/workflows/docs.yml/badge.svg)](https://kishordgupta.github.io/nsa-test-lab/)
[![PyPI](https://img.shields.io/pypi/v/nsa-od)](https://pypi.org/project/nsa-od/)

Negative selection copies how the immune system trains T-cells. It generates
detectors at random, throws away those that match normal ("self") data, and
uses the rest to recognise anything abnormal. It trains on normal data only.

- 43 detectors, from the 1994 binary algorithm to V-detector, grid, Voronoi,
  evolutionary, online and fuzzy variants
- One interface: `fit`, `decision_function`, `predict`, `predict_proba`
- Needs only NumPy, SciPy and scikit-learn

## Install

```bash
pip install nsa-od
```

The package is called `nsa-od` on PyPI and imported as `nsa_test_lab`.

## Try it in the browser

The [live demo](https://kishordgupta.github.io/nsa-od-js/demo/) fits any of the
43 detectors on two-dimensional data and draws the region it flags. You can
load your own CSV file. It runs on
[nsa-od for JavaScript](https://github.com/kishordgupta/nsa-od-js), a port of
this library with the same detectors and the same API; nothing is installed
and no data leaves the page.

## Use

```python
from nsa_test_lab import VDetector
from nsa_test_lab.utils import evaluate, generate_data

X_train, X_test, y_test = generate_data(random_state=42)  # X_train is normal

model = VDetector(random_state=42)
model.fit(X_train)

alarms = model.is_nonself(X_test)         # True where a detector matches
scores = model.decision_function(X_test)  # higher is more abnormal
labels = model.predict(X_test)            # PyOD style: 1 is an outlier
print(evaluate(y_test, scores))
```

As in PyOD, a fitted model has `decision_scores_`, `threshold_` and `labels_`
for the training data. There are two ways to raise an alarm:

- `predict(X)` flags about a `contamination` share of new normal data, so
  `VDetector(contamination=0.01)` aims at 1% false alarms.
- `is_nonself(X)` is the native NSA decision: does any detector match?

To keep that promise, `fit` scores each training row with detectors that were
generated without it (`calibration_folds=5`). Fitting takes five to six times
longer than in 1.0. `calibration_folds=None` gives the 1.0 behaviour, which is
faster but raises more false alarms.
[Scores and thresholds](https://kishordgupta.github.io/nsa-test-lab/guide/thresholds.html)
has measurements.

Every row given to `fit` counts as normal. If your training data contains
anomalies, remove them, or use `ORNSA`, which sets isolated rows aside.

### Pick a detector by name

```python
from nsa_test_lab import build_model, model_info, model_names

print(model_names())
print(model_info("VORNSA"))
model = build_model("VORNSA", n_detectors=64)
```

### Learn from feedback

`NSSAC`, `OALFBNSA` and `OALIDetector` can be updated without retraining:

```python
model = NSSAC().fit(X_train)
model.partial_fit(X_new_normal)             # stop flagging this
model.partial_fit(X_confirmed, y=[1] * 5)   # start flagging this
```

### Use known attacks

`HNSAIDSA`, `NSAII`, `NSNAD` and the online detectors accept `fit(X, y)`, where
1 marks a known anomaly.

## Which detector?

| Situation | Try |
| --- | --- |
| First attempt, few features | `VDetector` |
| More than about 10 features | `RChunkNSA`, `FtNSA` |
| Training data may contain outliers | `ORNSA` |
| Some known anomalies | `NSNAD`, `HNSAIDSA` |
| Normal behaviour changes over time | `NSSAC`, `OALFBNSA` |
| Too many false alarms | A smaller `contamination` with `predict`, a larger `self_radius`, or `MNSA(costimulation=1.0)` |
| You must explain decisions | `FuzzyNSA` (`model.rules()`) |
| Same result every run, no seed | `FBNSA` |
| Binary or categorical codes | `RChunkNSA`, `BinaryNSA` |

The [algorithm table](https://kishordgupta.github.io/nsa-test-lab/algorithms.html) lists every detector with its
mechanism and source. It also says how close each class is to its paper: many
papers were only available to us as abstracts, and those classes are marked
`interpretation`.

## Limits

- Covering space with detectors gets exponentially harder as features are
  added. Beyond roughly 10 features, reduce dimensions first, or compare with
  a nearest-neighbour detector such as PyOD's `KNN`.
- Detectors use distances on features scaled to [0, 1]. Irrelevant features
  hurt, so drop them.
- On real data a nearest-neighbour baseline is hard to beat. ROC AUC, mean of
  five splits, from `examples/real_data_example.py`:

  | | Breast cancer (30 features) | Wine (13) | Digits (64) |
  | --- | ---: | ---: | ---: |
  | 1-NN baseline | 0.955 | 0.996 | 0.996 |
  | `RChunkNSA` | 0.964 | 0.998 | 0.985 |
  | `FtNSA` | 0.935 | 0.952 | 0.979 |
  | `VORNSA` | 0.942 | 0.860 | 0.976 |
  | `VDetector` | 0.850 | 0.828 | 0.970 |

- The [benchmark](https://github.com/kishordgupta/nsa-test-lab/blob/main/reports/experimental_report.md) uses small synthetic
  datasets. It shows that the detectors work, not which is best for you.

## Benchmark and GUI

```bash
nsa-benchmark --models VDetector,ORNSA --seeds 0,1,2
nsa-gui
```

`nsa-benchmark` writes CSV, JSON and a Markdown report to `reports/`. `nsa-gui`
scores a CSV file and needs Tk. From a checkout you can also run
`bin/nsa-test-lab-gui`, or double-click `NSA Test Lab.app` on macOS.

The folder [`paper/`](paper/) holds larger experiments and their results:
all detectors on 49 public data sets of the PyOD and ADBench collections
with default parameters, after a random search over the parameters, and
with as few as 10 training rows.

## Upgrading from 0.x

Scores differ, because 0.x scores were mostly nearest-neighbour distances. See
the [changelog](https://github.com/kishordgupta/nsa-test-lab/blob/main/CHANGELOG.md).

## Cite

```bibtex
@article{gupta2022negative,
  title   = {Negative Selection Algorithm Research and Applications in the Last Decade: A Review},
  author  = {Gupta, Kishor Datta and Dasgupta, Dipankar},
  journal = {IEEE Transactions on Artificial Intelligence},
  volume  = {3}, number = {2}, pages = {110--128}, year = {2022},
  doi     = {10.1109/TAI.2021.3114661}
}
```

BSD 2-Clause License.
