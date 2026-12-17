"""The base class must agree with PyOD's, which defines the contract."""

import numpy as np
import pytest

import nsa_test_lab as nsa
from nsa_test_lab.models.base import BaseDetector


class Scores(BaseDetector):
    """Scores a sample by its first feature."""

    def __init__(self, contamination=0.1):
        super().__init__(contamination)

    def fit(self, X, y=None):
        self._set_n_classes(y)
        self.decision_scores_ = self.decision_function(X)
        return self._process_decision_scores()

    def decision_function(self, X):
        return np.asarray(X)[:, 0]


class Threshold:
    """Minimal stand-in for a PyThresh object."""

    def eval(self, scores):
        return (scores > 0.8).astype(int)


def test_matches_pyod(rng):
    pyod_base = pytest.importorskip("pyod.models.base")

    class Reference(pyod_base.BaseDetector):
        decision_function = Scores.decision_function

        def __init__(self, contamination=0.1):
            super().__init__(contamination=contamination)

        def fit(self, X, y=None):
            self._set_n_classes(y)
            self.decision_scores_ = self.decision_function(X)
            self._process_decision_scores()
            return self

    X, new = rng.normal(size=(200, 1)), rng.normal(size=(50, 1)) * 2
    for contamination in (0.05, 0.1, 0.5):
        ours = Scores(contamination).fit(X)
        theirs = Reference(contamination).fit(X)
        assert ours.threshold_ == theirs.threshold_
        assert np.array_equal(ours.labels_, theirs.labels_)
        assert np.array_equal(ours.predict(new), theirs.predict(new))
        for method in ("linear", "unify"):
            assert np.allclose(ours.predict_proba(new, method=method),
                               theirs.predict_proba(new, method=method))
        assert np.allclose(ours.predict_confidence(new),
                           theirs.predict_confidence(new))


def test_works_with_pyod_utilities(data, capsys):
    pytest.importorskip("pyod")
    from pyod.utils.data import evaluate_print
    from pyod.utils.utility import score_to_label, standardizer

    X_train, X_test, y_test = data
    models = [nsa.VDetector(random_state=s).fit(X_train) for s in range(3)]
    train = np.column_stack([m.decision_scores_ for m in models])
    test = np.column_stack([m.decision_function(X_test) for m in models])
    _, test = standardizer(train, test)
    assert test.shape == (len(X_test), 3)
    assert score_to_label(test.mean(axis=1), 0.2).sum() == 40
    evaluate_print("VDetector", y_test, test.mean(axis=1))
    assert "ROC" in capsys.readouterr().out


def test_threshold_object(rng):
    X = rng.rand(100, 1)
    model = Scores(Threshold()).fit(X)
    assert np.array_equal(model.labels_, X[:, 0] > 0.8)
    assert np.array_equal(model.predict(X), model.labels_)
    assert model.predict_confidence(X).shape == (100,)


def test_tied_scores(rng):
    model = Scores().fit(np.zeros((20, 1)))
    assert not model.labels_.any()
    for method in ("linear", "unify"):
        assert np.isfinite(model.predict_proba([[0.0], [1.0]], method)).all()


def test_fit_predict_rank_and_errors(rng):
    X = rng.rand(50, 1)
    model = Scores()
    assert np.array_equal(model.fit_predict(X), model.labels_)
    labels, confidence = model.predict(X, return_confidence=True)
    assert labels.shape == confidence.shape == (50,)
    proba, confidence = model.predict_proba(X, return_confidence=True)
    assert proba.shape == (50, 2)
    assert model._predict_rank([[2.0]])[0] == 50
    assert model._predict_rank([[2.0]], normalized=True)[0] == 1.0
    with pytest.raises(ValueError, match="method"):
        model.predict_proba(X, method="magic")
