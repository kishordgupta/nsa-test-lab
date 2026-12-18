# Tutorial: anomalies in medical data

This tutorial takes a real dataset from raw data to a working alarm. It uses the
breast cancer data that comes with scikit-learn: 30 measurements per tumour,
where benign is normal and malignant is the anomaly.

## Split the data

Train on benign cases only. Keep a second benign part to set the cut-off, and
test on the rest.

```{testcode}
import numpy as np
from sklearn.datasets import load_breast_cancer

X, y = load_breast_cancer(return_X_y=True)  # y: 1 is benign
benign = np.random.RandomState(0).permutation(np.flatnonzero(y == 1))

X_train = X[benign[:200]]
X_holdout = X[benign[200:280]]
X_test = np.vstack([X[benign[280:]], X[y == 0]])
y_test = np.r_[np.zeros(77, int), np.ones(212, int)]
print(X_train.shape, X_holdout.shape, X_test.shape)
```

```{testoutput}
(200, 30) (80, 30) (289, 30)
```

## Compare detectors

```{testcode}
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler
from nsa_test_lab import build_model
from nsa_test_lab.utils import evaluate

scaler = MinMaxScaler().fit(X_train)
knn = NearestNeighbors(n_neighbors=1).fit(scaler.transform(X_train))
distance = knn.kneighbors(scaler.transform(X_test))[0].ravel()
print(f"{'1-NN':<11}{evaluate(y_test, distance)['roc_auc']:.2f}")

for name in ("VDetector", "FtNSA", "RChunkNSA"):
    model = build_model(name, random_state=0).fit(X_train)
    auc = evaluate(y_test, model.decision_function(X_test))["roc_auc"]
    print(f"{name:<11}{auc:.2f}")
```

```{testoutput}
1-NN       0.95
VDetector  0.89
FtNSA      0.94
RChunkNSA  0.96
```

`VDetector` struggles: with 30 features its detectors cover too little of the
space. `RChunkNSA` looks at two features at a time, so it copes better.

## Reduce the features

Many of the 30 measurements are correlated. Five principal components keep most
of the information, and `VDetector` catches up:

```{testcode}
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from nsa_test_lab import VDetector

pipeline = make_pipeline(StandardScaler(), PCA(5, random_state=0),
                         VDetector(random_state=0))
pipeline.fit(X_train)
auc = evaluate(y_test, pipeline.decision_function(X_test))["roc_auc"]
print(f"PCA + VDetector: {auc:.2f}")
```

```{testoutput}
PCA + VDetector: 0.96
```

## Set the alarm

Use the benign cases you kept back to place the cut-off at about 5% false
alarms:

```{testcode}
cutoff = np.quantile(pipeline.decision_function(X_holdout), 0.95)
alarms = pipeline.decision_function(X_test) > cutoff

print(f"False alarms: {alarms[y_test == 0].mean():.0%}")
print(f"Detected:     {alarms[y_test == 1].mean():.0%}")
```

```{testoutput}
False alarms: 5%
Detected:     85%
```

With only 80 held-out cases the false alarm rate is a rough estimate. Use more
if you can.

## What to take away

- Compare with a simple baseline before you commit to a detector.
- With many features, reduce them or use `RChunkNSA`.
- Set the cut-off on normal data that the detector has not seen. `predict`
  does this inside `fit`. Here the cases kept back do it.

This is a demonstration of the method, not a diagnostic tool.
