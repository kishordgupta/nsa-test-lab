"""Registry, benchmark and public interface."""

import csv
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import nsa_test_lab as nsa
from nsa_test_lab import factory
from nsa_test_lab.benchmark.datasets import dataset_names, load_datasets
from nsa_test_lab.benchmark.run import main, run_benchmark
from nsa_test_lab.utils import evaluate, generate_data

ROOT = Path(__file__).resolve().parents[1]


def test_registry_is_complete():
    from nsa_test_lab import models

    public = {n for n in models.__all__ if not n.startswith("Base")}
    assert public == set(factory.MODEL_INFO)
    assert set(nsa.__all__) >= public
    for info in factory.MODEL_INFO.values():
        assert info.fidelity in {"core", "interpretation"}
        assert not info.doi or info.doi.startswith("10.")


def test_each_detector_has_its_own_module():
    modules = [c.__module__ for c in factory.MODEL_CLASSES.values()]
    assert len(modules) == len(set(modules))


def test_build_model():
    model = factory.build_model("VDetector", n_detectors=5, n_grid=9)
    assert model.n_detectors == 5
    with pytest.raises(TypeError, match="n_detectrs"):
        factory.build_model("VDetector", n_detectrs=5)
    with pytest.raises(ValueError, match="Unknown NSA model"):
        factory.build_model("Nope")


def test_old_names():
    with pytest.warns(FutureWarning, match="DENSA"):
        assert nsa.DENSElectionNSA is nsa.DENSA
    with pytest.raises(AttributeError, match="build_model"):
        nsa.NegativeSelection  # noqa: B018


def test_algorithm_table_is_current():
    text = (ROOT / "docs" / "algorithms.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `(\w+)` \|", text, flags=re.M))
    assert listed == set(factory.MODEL_INFO)


def test_api_pages_list_every_detector():
    page = (ROOT / "docs" / "api" / "detectors.md").read_text(encoding="utf-8")
    listed = re.findall(r"^   (\w+)$", page, flags=re.M)
    assert sorted(listed) == sorted(factory.MODEL_INFO)


@pytest.mark.parametrize("name", factory.model_names())
def test_parameters_and_attributes_are_documented(name, data):
    """Names must be in the docstring of the class or of one of its bases."""
    docs = [inspect.cleandoc(base.__doc__)
            for base in factory.MODEL_CLASSES[name].__mro__
            if base.__module__.startswith("nsa_test_lab") and base.__doc__]

    def described(section):
        names = set()
        for doc in docs:
            body = re.search(rf"^{section}\n-+\n(.*?)(?=\n\n\S|\Z)", doc,
                             flags=re.M | re.S)
            for head in re.findall(r"^(\w[\w, ]*) :", body[1] if body else "",
                                   flags=re.M):
                names.update(head.split(", "))
        return names

    assert set(factory.parameter_names(name)) <= described("Parameters")
    model = factory.build_model(name, random_state=0).fit(data[0])
    assert not [a for a in described("Attributes") if not hasattr(model, a)]


def test_generate_data_and_evaluate():
    X_train, X_test, y = generate_data(n_features=3, random_state=0)
    assert X_train.shape == (300, 3)
    assert X_test.shape == (200, 3)
    assert y.sum() == 20
    assert evaluate(y, y.astype(float))["roc_auc"] == 1.0
    with pytest.raises(ValueError):
        generate_data(contamination=0.9)


def test_datasets_have_normal_training_data():
    names = dataset_names()
    assert len(names) == 15
    for bundle in load_datasets(["all"], seed=0):
        assert bundle.X_train.shape[1] == bundle.X_test.shape[1]
        assert len(bundle.y_test) == len(bundle.X_test)
        assert 0 < bundle.contamination < 0.5


def test_benchmark_command(tmp_path):
    assert main(["--datasets", "two_moons", "--models", "VDetector,RNSA",
                 "--detectors", "16", "--seeds", "0,1",
                 "--output", str(tmp_path / "out")]) == 0
    with (tmp_path / "out" / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8
    report = (tmp_path / "out" / "experimental_report.md").read_text()
    assert "1-NN (baseline)" in report


def test_benchmark_rejects_unknown_names(capsys):
    for option in ("--models", "--datasets"):
        with pytest.raises(SystemExit):
            main([option, "Nope"])
    assert "Unknown" in capsys.readouterr().err


def test_benchmark_records_failures(monkeypatch):
    def broken(self, X, y=None):
        raise RuntimeError("boom")

    monkeypatch.setattr(nsa.VDetector, "fit", broken)
    rows = run_benchmark(["two_moons"], ["VDetector"], baselines=False)
    assert rows[0]["error"] == "RuntimeError: boom"
    assert rows[0]["roc_auc"] is None


def test_scores_are_invariant_to_feature_units():
    X_train, X_test, _ = generate_data(random_state=0)
    scale, shift = np.array([1000.0, 0.01]), np.array([5.0, -3.0])
    a = nsa.VDetector(random_state=0).fit(X_train)
    b = nsa.VDetector(random_state=0).fit(X_train * scale + shift)
    assert np.allclose(a.decision_function(X_test),
                       b.decision_function(X_test * scale + shift))
