# Changelog

This project follows [Semantic Versioning](https://semver.org).

## 1.1.0 (2026-12-25)

### Changed

- `predict` now flags about a `contamination` share of new normal data. In 1.0
  the threshold was placed on the scores of the training rows, which the
  detectors are built to avoid, so new normal data was flagged far more often.
  Averaged over all 43 detectors on fresh normal data, `predict` with
  `contamination=0.01` flagged 18.0% in 1.0 and flags 1.2% now. With
  `contamination=0.1` it flagged 22.3% and flags 8.0% now.
- To set the threshold, `fit` scores each training row with detectors that
  were generated without it. Fitting takes five to six times longer.
- With fewer false alarms, `predict` also flags fewer anomalies at the same
  `contamination`: 80.9% instead of 88.7% in the same measurement at 0.01.
  Raise `contamination` to trade one for the other.
- **Results that depend on the threshold differ from 1.0:** `threshold_`,
  `labels_`, `decision_scores_`, `predict`, `fit_predict`, `predict_proba` and
  `predict_confidence`. The detectors, `decision_function` and `is_nonself` are
  the same as in 1.0 for the same `random_state`.
- `partial_fit` keeps the threshold valid while the detector learns. Online
  detectors store the detectors of every fold for this, so fitted `NSSAC`,
  `OALFBNSA` and `OALIDetector` objects are larger.

### Added

- `calibration_folds` on every detector (default 5). `None` places the
  threshold on the training scores, as 1.0 and PyOD do.
- A documentation site with a user guide, a tutorial and an API reference:
  <https://kishordgupta.github.io/nsa-test-lab/>.
- A link to the [live demo](https://kishordgupta.github.io/nsa-od-js/demo/),
  which runs the JavaScript port of this library in the browser.
- `examples/false_alarm_rates.py`, which measures false alarms for each way to
  raise an alarm.

### Fixed

- The README said that `contamination` is the false alarm rate on clean data.
  That was not true in 1.0. It is now what `predict` aims at.

## 1.0.1 (2026-12-17)

First version on PyPI. The package is named `nsa-od` there, so install it with
`pip install nsa-od`. The import name is still `nsa_test_lab`. The code is the
same as 1.0.0, which was released on GitHub only.

## 1.0.0 (2026-12-17)

A rewrite of the detectors. Scores and results differ from 0.x.

### Why results change

- In 0.x the score was mostly a nearest-neighbour distance, with a small term
  from the detectors. That term hid detectors that barely worked: on the
  `near_blobs` benchmark the V-detector's own detectors had an AUC of 0.49.
  Scores now come only from the detectors.
- 32 registered variants shared 18 distinct behaviours. Eight groups, such as
  `RNSA`, `RRNSA`, `RENNSA`, `ODNSA` and `VORNSA`, gave identical scores on
  the datasets we checked. Every class now has its own implementation.
- Some classes implemented a misread name. `FtNSA` is NSA with *further
  training* (not feature-transformed), `FBNSA` is *boundary-fixed* (not
  feedback), `VORNSA` uses a *Voronoi* diagram (not vectorised), and `DENSA`
  uses a Gaussian mixture.

### Fixed

- Labelled anomalies passed to `HNSAIDSA` and `NSAII` were added to the
  normal profile.
- `MNSA` scores depended on the other samples in the batch, and a single
  sample always scored 0.
- `partial_fit` lost data for detectors that select features or drop samples.
- `BinaryNSA` ignored all features beyond the first `n_bits`.
- When no candidate survived, detectors that match self were used anyway. Now
  `fit` raises a `ValueError` that says what to change.
- `contamination=0.5` and `RandomState` instances were rejected.
- The wheel installed a top-level package called `experiments`.

### Added

- Eleven detectors: `BoundaryVDetector`, `ChaoticNSA`, `ClonalNSA`,
  `FuzzyNSA`, `GANSA`, `GBRNSA`, `HCRNSA`, `MultiShapeNSA`, `NSSAC`,
  `OALIDetector` and `RChunkNSA`.
- PyOD's `predict_proba`, `predict_confidence` and threshold objects, plus
  `is_nonself` for the native decision.
- `partial_fit` for `NSSAC`, `OALFBNSA` and `OALIDetector`.
- Fitted attributes that expose each mechanism, such as
  `coverage_lower_bound_`, and `utils.estimate_coverage`.
- Baselines, several seeds and average precision in `nsa-benchmark`.

### Changed

- `NegativeSelection(variant=...)` is gone. Use the class, or
  `build_model(name, ...)`.
- `partial_fit` is gone from detectors that only refitted on all data.
- `novelty_score_weight` is gone, since it weighted the hidden distance term.
- `FBNSA` and `OALFBNSA` no longer take `n_detectors`.
- `build_model` raises `TypeError` for a parameter that no detector accepts.
- `nsa-benchmark` takes `--output DIR` and `--seeds` instead of `--csv`,
  `--json`, `--report` and `--seed`.
- `DENSElectionNSA` is deprecated in favour of `DENSA`.
- Module `experiments` moved to `nsa_test_lab.benchmark`.
