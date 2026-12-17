# PyOD and scikit-learn

## PyOD

The detectors have the same methods and fitted attributes as PyOD's, so they
work with its utilities. This ensemble combines two negative selection detectors
with PyOD's `KNN`:

```{testcode}
:skipif: not has_pyod

from pyod.models.knn import KNN
from pyod.utils.utility import standardizer
import numpy as np
from nsa_test_lab import RChunkNSA, VDetector
from nsa_test_lab.utils import evaluate, generate_data

X_train, X_test, y_test = generate_data(random_state=42)
models = [VDetector(random_state=0), RChunkNSA(random_state=0), KNN()]

train, test = [], []
for model in models:
    model.fit(X_train)
    train.append(model.decision_scores_)
    test.append(model.decision_function(X_test))

# Scores differ in scale, so standardise before averaging.
_, test = standardizer(np.column_stack(train), np.column_stack(test))
print(f"ROC AUC: {evaluate(y_test, test.mean(axis=1))['roc_auc']:.2f}")
```

```{testoutput}
:skipif: not has_pyod

ROC AUC: 1.00
```

Differences from PyOD:

- The detectors do not inherit from PyOD's `BaseDetector`, so `isinstance`
  checks fail. PyOD is not required.
- Training data must be normal. Most PyOD detectors expect some outliers in it.
- `is_nonself` and, for three detectors, `partial_fit` are additions.

## Pipelines

Detectors are scikit-learn estimators. They work as the last step of a pipeline:

```{testcode}
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from nsa_test_lab import VDetector
from nsa_test_lab.utils import generate_data

X_train, X_test, y_test = generate_data(n_features=20, random_state=42)
pipeline = make_pipeline(StandardScaler(), PCA(5, random_state=0),
                         VDetector(random_state=0))
pipeline.fit(X_train)
print(pipeline.decision_function(X_test).shape)
```

```{testoutput}
(200,)
```

A pipeline has no `is_nonself`. Compare the scores with 0 instead:

```{testcode}
alarms = pipeline.decision_function(X_test) > 0
```

`clone`, `get_params` and `set_params` work as usual.

:::{warning}
scikit-learn's own outlier detectors use the opposite convention. Their
`predict` returns -1 for outliers and their scores are *lower* for anomalies.
Here, as in PyOD, outliers are 1 and scores are higher.
:::
