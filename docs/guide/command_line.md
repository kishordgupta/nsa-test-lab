# Command line and desktop app

## Benchmark

`nsa-benchmark` compares detectors on 15 synthetic datasets:

```bash
nsa-benchmark --models VDetector,ORNSA --seeds 0,1,2 --output results
```

It writes `results.csv`, `results.json` and `experimental_report.md` to the
output directory.

| Option | Default | Meaning |
| --- | --- | --- |
| `--models` | `all` | Detector names, separated by commas |
| `--datasets` | `all` | Dataset names, separated by commas |
| `--seeds` | `42` | Random seeds, separated by commas |
| `--detectors` | `128` | `n_detectors` for every model that has it |
| `--optimization-iter` | `15` | Iterations of the optimisation-based models |
| `--no-baselines` | | Leave out 1-NN and Isolation Forest |
| `--output` | `reports` | Output directory. Existing results are overwritten |

The exit code is 1 if any run failed.

## Desktop app

`nsa-gui` scores a CSV file without code. It needs Tk.

```bash
nsa-gui
```

1. Choose a CSV file with a header row. Columns that are not numeric are
   skipped.
2. If the file has labels, enter the label column and the values that mark an
   anomaly.
3. Choose a detector and press **Run**.
4. Press **Save Results** to export a score and a label for every row.

From a checkout you can also run `bin/nsa-test-lab-gui`, or double-click
`NSA Test Lab.app` on macOS.
