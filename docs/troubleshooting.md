# Troubleshooting

## Installation

### externally-managed-environment

Your Python belongs to the operating system, Homebrew or uv, and it does not
accept packages. Install into a virtual environment, as described in
[Installation](installation.md). Avoid `--break-system-packages`.

### No module named 'nsa_od'

The import name differs from the package name. Use `import nsa_test_lab`.

## Errors while training

### No detector survived negative selection

Self samples, with their radius, fill the whole space. In this order:

1. Reduce `self_radius`.
2. Raise `sampling_margin`, which makes the space larger.
3. Raise `max_candidates`.

For `FuzzyNSA`, raise `tolerance`, `n_grid` or `rule_size` instead.

### Input X contains NaN

Detectors do not accept missing values. Impute them or drop the rows.

### No NSA detector accepts: ...

`build_model` did not recognise a parameter. Check the spelling. Parameters that
belong to another detector are ignored without an error.

## Poor results

### Too many false alarms

If you use `predict`, lower `contamination`: it is the share of new normal data
that `predict` flags. If you use `is_nonself`, raise
[`self_radius`](guide/tuning.md). Check that the training data covers all
normal behaviour, and that `calibration_folds` is not `None`.
[Scores and thresholds](guide/thresholds.md) has the details.

### Anomalies are missed

Check the [coverage](guide/tuning.md), reduce `self_radius`, and look for
anomalies in the training data. If you have more than about 10 features, reduce
them or try `RChunkNSA`.

### Changing `contamination` has no effect

`contamination` moves only the cut-off of `predict`. It does not change
`is_nonself`, the scores or the detectors.

With `calibration_folds=None`, many training rows share the highest score, so
small values all give the same threshold. Keep the default of 5.

### `fit` is slower than in 1.0

`fit` now generates the detectors once more for each of 5 folds, to set the
threshold of `predict`. If you only use `decision_function` or `is_nonself`,
pass `calibration_folds=None` to skip this.

### Results change between runs

Set `random_state`.

### Results differ from version 0.x

Scores in 0.x were mostly nearest-neighbour distances. They now come only from
the detectors. See the [changelog](changelog.md).

## Get help

Open an [issue](https://github.com/kishordgupta/nsa-test-lab/issues) with a
short example and the output of:

```bash
python -c "import nsa_test_lab, sklearn, numpy; print(nsa_test_lab.__version__, sklearn.__version__, numpy.__version__)"
```
