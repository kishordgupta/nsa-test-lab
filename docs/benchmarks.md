# Benchmarks

## Real data

ROC AUC on three datasets that come with scikit-learn, mean of five splits. One
class is normal, and the detectors train on 60% of it.

| | Breast cancer (30 features) | Wine (13) | Digits (64) |
| --- | ---: | ---: | ---: |
| 1-NN baseline | 0.955 | 0.996 | 0.996 |
| `RChunkNSA` | 0.964 | 0.998 | 0.985 |
| `FtNSA` | 0.935 | 0.952 | 0.979 |
| `VORNSA` | 0.942 | 0.860 | 0.976 |
| `ClonalNSA` | 0.903 | 0.867 | 0.975 |
| `MNSA` | 0.887 | 0.812 | 0.975 |
| `VDetector` | 0.850 | 0.828 | 0.970 |

A nearest-neighbour baseline matches or beats most detectors here. Run
[`examples/real_data_example.py`](https://github.com/kishordgupta/nsa-test-lab/blob/main/examples/real_data_example.py)
to reproduce the table.

## Synthetic data

```{include} ../reports/experimental_report.md
:heading-offset: 1
:start-after: "# Benchmark report"
```

[Command line](guide/command_line.md#benchmark) explains how to run it with your
own selection.
