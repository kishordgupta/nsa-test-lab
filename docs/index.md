# nsa-od

Negative selection algorithms (NSA) for anomaly detection in Python, with the
same API as [PyOD](https://pyod.readthedocs.io).

Negative selection copies how the immune system trains T-cells. It generates
detectors, throws away those that match normal ("self") data, and uses the rest
to recognise anything abnormal. It trains on normal data only.

```bash
pip install nsa-od
```

```python
from nsa_test_lab import VDetector

model = VDetector(random_state=42).fit(X_normal)
model.is_nonself(X_new)         # True where a detector matches
model.decision_function(X_new)  # higher is more abnormal
```

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Get started
:link: quickstart
:link-type: doc

Install the package and find your first anomalies.
:::

:::{grid-item-card} User guide
:link: guide/index
:link-type: doc

Choose a detector, control false alarms, tune, and deploy.
:::

:::{grid-item-card} Algorithms
:link: algorithms
:link-type: doc

All 43 detectors, with their mechanism, source and fidelity.
:::

:::{grid-item-card} API reference
:link: api/index
:link-type: doc

Every class, parameter and fitted attribute.
:::
::::

## Is it right for your problem?

It fits when you have plenty of normal data, few or no examples of anomalies,
and fewer than about 10 informative features.

On real data a nearest-neighbour baseline is often as good or better, so always
compare with one. [Benchmarks](benchmarks.md) has the numbers.

```{toctree}
:hidden:
:caption: Get started

installation
quickstart
tutorials/real_data
```

```{toctree}
:hidden:
:caption: User guide

guide/index
algorithms
benchmarks
troubleshooting
```

```{toctree}
:hidden:
:caption: Reference

api/index
changelog
citing
```

```{toctree}
:hidden:
:caption: Development

development/contributing
development/extending
```
