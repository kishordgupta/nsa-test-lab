# Installation

nsa-od needs Python 3.9 or newer. It depends only on NumPy, SciPy and
scikit-learn.

::::{tab-set}

:::{tab-item} pip
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install nsa-od
```
:::

:::{tab-item} uv
```bash
uv venv
uv pip install nsa-od
```

In a project that uv manages, run `uv add nsa-od` instead.
:::

:::{tab-item} From source
```bash
git clone https://github.com/kishordgupta/nsa-test-lab
cd nsa-test-lab
pip install -e ".[dev]"
```
:::
::::

Check that it works:

```bash
python -c "import nsa_test_lab; print(nsa_test_lab.__version__)"
```

:::{important}
The package is called `nsa-od` on PyPI and imported as `nsa_test_lab`.
:::

If pip reports `externally-managed-environment`, see
[Troubleshooting](troubleshooting.md#externally-managed-environment).

## Optional parts

| Command | Adds |
| --- | --- |
| `pip install "nsa-od[pyod]"` | PyOD, to [combine detectors from both](guide/integration.md) |
| `pip install "nsa-od[dev]"` | Tools to test, lint and build the package |

The [desktop app](guide/command_line.md#desktop-app) also needs Tk, which most
Python installers include.
