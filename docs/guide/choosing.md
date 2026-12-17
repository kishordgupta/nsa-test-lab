# Choosing a detector

Start with `VDetector`. Switch when one of these fits better:

| Situation | Try | Why |
| --- | --- | --- |
| More than about 10 features | `RChunkNSA`, `FtNSA` | Best of the detectors we ran on [real data](../benchmarks.md#real-data) |
| Training data may contain anomalies | `ORNSA` | Sets isolated rows aside |
| You know some anomalies | `NSNAD`, `HNSAIDSA` | [Learn from labels](learning.md) |
| Normal behaviour changes | `NSSAC`, `OALFBNSA`, `OALIDetector` | Have `partial_fit` |
| Too many false alarms | `MNSA(costimulation=1.0)` | All populations must agree |
| You must explain decisions | `FuzzyNSA` | [Readable rules](inspecting.md#readable-rules) |
| Same result without a seed | `FBNSA` | Deterministic |
| Binary or categorical codes | `RChunkNSA`, `BinaryNSA` | Match symbols, not distances |

Before you switch because of false alarms, set a
[threshold on held-out data](thresholds.md). It is simpler and works with every
detector.

## Compare on your own data

Differences between detectors are often smaller than differences between
datasets, so measure. If you have a few labelled anomalies, this is enough:

```{testcode}
from nsa_test_lab import build_model
from nsa_test_lab.utils import evaluate, generate_data

X_train, X_test, y_test = generate_data(n_features=5, random_state=0)

for name in ("VDetector", "FtNSA", "RChunkNSA", "ORNSA"):
    model = build_model(name, random_state=0).fit(X_train)
    result = evaluate(y_test, model.decision_function(X_test))
    print(f"{name:<11}{result['roc_auc']:.2f}")
```

```{testoutput}
VDetector  1.00
FtNSA      1.00
RChunkNSA  1.00
ORNSA      1.00
```

Add a nearest-neighbour detector such as PyOD's `KNN` to the comparison. If it
wins, use it.

## Filter by property

`model_info` describes each class:

```{testcode}
from nsa_test_lab import model_info, model_names

print([n for n in model_names() if model_info(n).online])
print([n for n in model_names() if model_info(n).family == "boundary"])
```

```{testoutput}
['OALFBNSA', 'OALIDetector', 'NSSAC']
['FBNSA', 'VORNSA']
```

[Algorithms](../algorithms.md) lists all of them. Check the fidelity column if
you need results that represent a specific paper.
