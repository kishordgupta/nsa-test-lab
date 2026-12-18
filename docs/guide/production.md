# Production use

## Save and load

Fitted detectors can be pickled. `joblib` comes with scikit-learn:

```{testcode}
import tempfile
from pathlib import Path

import joblib
import numpy as np
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_train, X_test, _ = generate_data(random_state=42)
model = VDetector(random_state=42).fit(X_train)

path = Path(tempfile.mkdtemp()) / "model.joblib"
joblib.dump(model, path)
restored = joblib.load(path)
print(np.array_equal(model.decision_function(X_test),
                     restored.decision_function(X_test)))
```

```{testoutput}
True
```

- Load only files you trust. A pickle can run any code.
- Load with the same versions of nsa-od and scikit-learn that saved the file.
- The file contains the scaled training data. Protect it as you would protect
  the data itself.
- If you set your own [cut-off](thresholds.md), save it next to the model.

## Reproducible results

Set `random_state` to get the same detectors every time with the same package
versions. A new minor version may change detectors or scores, and the
[changelog](../changelog.md) says so when it does.

## Speed

Seconds on an Apple Silicon laptop, 10 features, default settings:

| | Fit, 1,000 rows | Fit, 10,000 | Fit, 100,000 | Score 10,000 rows |
| --- | ---: | ---: | ---: | ---: |
| `VDetector` | 0.01 | 0.13 | 3.2 | 0.004 |
| `RChunkNSA` | 0.03 | 0.34 | 5.9 | 0.1 |
| `FtNSA` | 0.02 | 0.26 | 11 | 0.1 |
| `VORNSA` | 0.3 | 1.7 | 17 | 0.002 |
| `FBNSA` | 0.03 | 0.68 | 22 | 1.8 |

Scoring was measured on the models fitted with 100,000 rows. These are single
runs, so use them as a rough guide.

A score never depends on the other rows in the call. You can score one row at a
time, in batches, or in parallel processes.

## Input rules

- Input must be a two-dimensional numeric array without missing values. Impute
  first.
- New data needs the same number of columns as the training data, in the same
  order.
- Pandas data frames work, but column names are not checked.

## Monitor the model

Track the share of samples flagged each day. A slow rise usually means that
normal behaviour has changed and the model needs new training data.
