# Contributing

```bash
git clone https://github.com/kishordgupta/nsa-test-lab
cd nsa-test-lab
python -m pip install -e ".[dev]"
pytest
ruff check .
```

Install the `pyod` extra to also run the PyOD compatibility tests.

## Adding a detector

1. Create `src/nsa_test_lab/models/<name>.py` with one class. Subclass
   `BaseSphereNSA` and implement `_generate(space, rng)`, which returns
   centers and radii. For other shapes subclass `BaseNSA` and implement
   `_fit_detectors` and `_score`.
2. Export it from `models/__init__.py` and `nsa_test_lab/__init__.py`.
3. Add a row to `_REGISTRY` in `factory.py`, to `docs/algorithms.md` and to
   `docs/api/detectors.md`. Use the fidelity `interpretation` unless you worked
   from the full paper.
4. Add a test of the mechanism to `tests/test_mechanisms.py`.

The common tests pick up the class from the registry. They check the PyOD
contract, degenerate data, that no detector matches self, and that the class
is not a copy of another one.

## Documentation

The pages are Markdown files in `docs/`. Build them and run their examples:

```bash
python -m pip install -e ".[docs]"
sphinx-build -W docs docs/_build/html
sphinx-build -W -b doctest docs docs/_build/doctest
```

Open `docs/_build/html/index.html` to see the result.

- Put Python examples in `{testcode}` blocks and their output in `{testoutput}`
  blocks, so that CI runs them.
- In a detector's docstring, describe only the parameters and attributes that
  its base class lacks. The API pages add the inherited ones.
- A class name in backticks becomes a link to its API page.

A push to `main` publishes the site to GitHub Pages.

## Releasing

1. Update `src/nsa_test_lab/version.py`, `CITATION.cff` and `CHANGELOG.md`.
2. Merge to `main` and wait for the tests.
3. Publish a GitHub release tagged `vX.Y.Z`. The `publish` workflow checks the
   tag, builds the package and uploads it to PyPI.

Before the first release, register the trusted publisher described at the top
of `.github/workflows/publish.yml`.
