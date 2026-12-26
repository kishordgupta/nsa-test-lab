# Labels and online learning

## Use known anomalies

Seven detectors accept labels in `fit(X, y)`, where 0 is normal and 1 is a
known anomaly: `AINSA`, `ANSA`, `HNSAIDSA`, `NSAII`, `NSNAD`, `NSSAC` and
`OALFBNSA`.

This example trains on 300 normal rows and 20 known attacks:

```{testcode}
import numpy as np
from nsa_test_lab import NSNAD, VDetector

rng = np.random.RandomState(0)

def normal(n):
    return rng.normal(0, 0.1, size=(n, 4))

def attack(n):
    return rng.normal([0.25, 0.25, 0, 0], 0.05, size=(n, 4))

X_train, X_known, X_attack = normal(300), attack(20), attack(200)

plain = VDetector(random_state=0).fit(X_train)
labelled = NSNAD(random_state=0).fit(
    np.vstack([X_train, X_known]), [0] * 300 + [1] * 20)

print(f"Without labels: {plain.is_nonself(X_attack).mean():.0%} detected")
print(f"With labels:    {labelled.is_nonself(X_attack).mean():.0%} detected")
```

```{testoutput}
Without labels: 60% detected
With labels:    88% detected
```

Results vary with the data. Over eight random versions of this example,
`VDetector` detected 30% on average, `NSNAD` 74%, `HNSAIDSA` 65% and `NSAII`
35%.

:::{warning}
All other detectors ignore `y`, as PyOD's unsupervised detectors do, and treat
every row as normal. Remove known anomalies before you train them.
:::

## Update a model with feedback

`ANSA`, `OALFBNSA` and `OALIDetector` have `partial_fit`. Use it when normal
behaviour drifts, or when an analyst confirms an attack.

```{testcode}
from nsa_test_lab import ANSA
from nsa_test_lab.utils import generate_data

X_train, _, _ = generate_data(random_state=42)
model = ANSA(random_state=42).fit(X_train)

# A new kind of normal behaviour appears and raises alarms.
new_normal = rng.normal(0, 0.1, size=(50, 2))
print(f"Before: {model.is_nonself(new_normal).mean():.0%} flagged")
model.partial_fit(new_normal)
print(f"After:  {model.is_nonself(new_normal).mean():.0%} flagged")

# An analyst confirms an attack.
confirmed = np.array([[0.6, 0.6]])
model.partial_fit(confirmed, y=[1])
print("Attack recognised:", model.is_nonself(confirmed)[0])
```

```{testoutput}
Before: 100% flagged
After:  0% flagged
Attack recognised: True
```

Keep in mind:

- Rows without labels count as normal. Never feed back unchecked data, or the
  model learns to accept attacks.
- The feature scaling and self radius stay as they were at the first `fit`. After
  a large drift, train again from scratch.
- The model keeps all self samples, so its memory use grows with every update.
- `OALIDetector` learns from normal rows only, so it rejects the label 1. It
  also takes the label -1 for rows that nobody has checked. It learns such a
  row only if the row lies just outside its current boundary, as its paper
  describes.
