"""The estimator contract, checked for every detector."""

import inspect
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import roc_auc_score

from nsa_test_lab.factory import MODEL_CLASSES

MODELS = sorted(MODEL_CLASSES)
pytestmark = pytest.mark.parametrize("name", MODELS)


def make(name, **params):
    return MODEL_CLASSES[name](**{"random_state": 0, **params})


def test_fit_sets_pyod_attributes(name, data):
    X_train, _, _ = data
    model = make(name, contamination=0.1)
    assert model.fit(X_train) is model
    assert model.decision_scores_.shape == (len(X_train),)
    assert np.isfinite(model.decision_scores_).all()
    assert set(np.unique(model.labels_)) <= {0, 1}
    assert model.labels_.mean() <= 0.1 + 1e-9
    assert np.array_equal(model.labels_,
                          model.decision_scores_ > model.threshold_)


def test_predictions(name, data):
    X_train, X_test, _ = data
    model = make(name).fit(X_train)
    scores = model.decision_function(X_test)
    assert np.array_equal(model.predict(X_test), scores > model.threshold_)
    for method in ("linear", "unify"):
        proba = model.predict_proba(X_test, method=method)
        assert proba.shape == (len(X_test), 2)
        assert np.allclose(proba.sum(axis=1), 1)
        assert proba.min() >= 0
    confidence = model.predict_confidence(X_test)
    assert ((confidence >= 0) & (confidence <= 1)).all()


def test_detects_outliers(name, data):
    X_train, X_test, y_test = data
    scores = make(name).fit(X_train).decision_function(X_test)
    assert roc_auc_score(y_test, scores) > 0.9


def test_training_scores_match_decision_function(name, data):
    """Without calibration folds, as in PyOD."""
    X_train, _, _ = data
    model = make(name, calibration_folds=None).fit(X_train)
    assert np.allclose(model.decision_scores_,
                       model.decision_function(X_train))


def test_scores_do_not_depend_on_the_batch(name, data):
    X_train, X_test, _ = data
    model = make(name).fit(X_train)
    full = model.decision_function(X_test[:20])
    single = [model.decision_function(row[None, :])[0] for row in X_test[:20]]
    assert np.allclose(full, single)


def test_points_far_outside_are_nonself(name, data):
    X_train, _, _ = data
    model = make(name).fit(X_train)
    far = np.array([[1e3, 1e3], [-1e3, 0.0], [0.0, 1e6]])
    assert model.is_nonself(far).all()
    assert model.predict(far).all()


def test_reproducible_and_refittable(name, data):
    X_train, X_test, _ = data
    model = make(name).fit(X_train)
    first = model.decision_function(X_test)
    assert np.array_equal(
        first, make(name).fit(X_train).decision_function(X_test))
    # Fitting other data in between must leave no trace.
    model.fit(np.random.RandomState(1).rand(50, 4))
    assert np.array_equal(first, model.fit(X_train).decision_function(X_test))


def test_accepts_random_state_instance(name, data):
    make(name, random_state=np.random.RandomState(0)).fit(data[0])


def test_clone_params_and_pickle(name, data):
    X_train, X_test, _ = data
    model = make(name, contamination=0.2)
    before = model.get_params()
    model.fit(X_train)
    assert model.get_params() == before
    assert clone(model).get_params() == before
    restored = pickle.loads(pickle.dumps(model))
    assert np.array_equal(restored.decision_function(X_test),
                          model.decision_function(X_test))


def test_every_parameter_is_stored_and_documented(name):
    cls = MODEL_CLASSES[name]
    parameters = [p for p in inspect.signature(cls.__init__).parameters.values()
                  if p.name != "self"]
    assert all(p.kind is p.POSITIONAL_OR_KEYWORD for p in parameters)
    model = cls()
    documentation = " ".join(c.__doc__ or "" for c in cls.__mro__)
    for parameter in parameters:
        assert getattr(model, parameter.name) == parameter.default
        assert parameter.name in documentation


def test_input_validation(name, data):
    X_train, _, _ = data
    with pytest.raises(NotFittedError):
        make(name).decision_function(X_train)
    model = make(name).fit(X_train)
    with pytest.raises(ValueError, match="features"):
        model.decision_function(np.ones((2, 3)))
    with pytest.raises(ValueError):
        model.decision_function([[np.nan, 0.0]])
    with pytest.raises(ValueError):
        make(name).fit([[np.nan, 0.0], [1.0, 2.0]])
    for value in (0, 0.6, -1, True, "auto"):
        with pytest.raises(ValueError, match="contamination"):
            make(name, contamination=value).fit(X_train)


@pytest.mark.parametrize("case", [
    "one_row", "two_rows", "duplicates", "identical", "constant_column",
    "one_feature", "large_values", "collinear", "more_features_than_rows"])
def test_degenerate_data(name, case, rng):
    X = {
        "one_row": rng.rand(1, 3),
        "two_rows": rng.rand(2, 3),
        "duplicates": np.repeat(rng.rand(3, 2), 10, axis=0),
        "identical": np.ones((10, 3)),
        "constant_column": np.c_[rng.rand(40, 2), np.ones(40)],
        "one_feature": rng.rand(50, 1),
        "large_values": rng.rand(40, 2) * 1e12,
        "collinear": np.c_[np.arange(30.0), np.arange(30.0)],
        "more_features_than_rows": rng.rand(20, 40),
    }[case]
    model = make(name).fit(X)
    assert np.isfinite(model.decision_function(X)).all()
    assert np.isfinite(model.predict_proba(X, method="unify")).all()
