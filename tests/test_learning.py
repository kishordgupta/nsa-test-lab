"""Semi-supervised and online behaviour."""

import numpy as np
import pytest

import nsa_test_lab as nsa
from nsa_test_lab.factory import MODEL_CLASSES, MODEL_INFO

SEMI = sorted(n for n, i in MODEL_INFO.items() if i.semi_supervised)
ONLINE = sorted(n for n, i in MODEL_INFO.items() if i.online)


@pytest.fixture
def labelled(data, rng):
    X_train, _, _ = data
    attacks = rng.normal([0.0, 0.0], 0.15, size=(20, 2))
    X = np.vstack([X_train, attacks])
    y = np.r_[np.zeros(len(X_train), int), np.ones(20, int)]
    return X, y, attacks


def test_expected_groups():
    assert ONLINE == ["NSSAC", "OALFBNSA", "OALIDetector"]
    assert SEMI == ["HNSAIDSA", "NSAII", "NSNAD", "NSSAC", "OALFBNSA",
                    "OALIDetector"]


@pytest.mark.parametrize("name", SEMI)
def test_labelled_anomalies_are_not_self(name, labelled):
    """Regression: 0.x added labelled attacks to the normal profile."""
    X, y, attacks = labelled
    model = MODEL_CLASSES[name](random_state=0).fit(X, y)
    assert len(model.space_.samples) == np.sum(y == 0)
    assert len(model.decision_scores_) == len(X)
    assert model.is_nonself(attacks).mean() > 0.9
    assert model.decision_function(X[y == 0]).mean() < 0


@pytest.mark.parametrize("name", SEMI)
def test_label_validation(name, data):
    X = data[0]
    cls = MODEL_CLASSES[name]
    with pytest.raises(ValueError, match="lengths"):
        cls().fit(X, [0, 1])
    with pytest.raises(ValueError, match="0 .self. and 1"):
        cls().fit(X, np.full(len(X), 2))
    with pytest.raises(ValueError, match="at least one self"):
        cls().fit(X, np.ones(len(X), int))


def test_unsupervised_detectors_ignore_labels(data):
    X = data[0]
    y = np.r_[np.ones(5, int), np.zeros(len(X) - 5, int)]
    a = nsa.VDetector(random_state=0).fit(X, y).decision_scores_
    b = nsa.VDetector(random_state=0).fit(X).decision_scores_
    assert np.array_equal(a, b)


def test_known_attacks_come_first(labelled):
    X, y, _ = labelled
    for cls in (nsa.HNSAIDSA, nsa.NSAII):
        model = cls(random_state=0).fit(X, y)
        assert 0 < model.n_known_detectors_ < model.n_detectors_


@pytest.mark.parametrize("name", ONLINE)
def test_learns_new_self(name, data, rng):
    X_train, _, _ = data
    model = MODEL_CLASSES[name](random_state=0).fit(X_train)
    fresh = rng.normal([0.0, 0.0], 0.1, size=(60, 2))
    assert model.is_nonself(fresh).mean() > 0.9
    radius, scale = model.space_.self_radius, model.scaler_.scale_.copy()
    assert model.partial_fit(fresh) is model
    assert not model.is_nonself(fresh).any()
    assert not model.is_nonself(X_train).any()
    assert model.space_.self_radius == radius
    assert np.array_equal(model.scaler_.scale_, scale)
    assert len(model.decision_scores_) == len(X_train) + len(fresh)
    assert model.is_nonself([[0.0, 5.0], [100.0, 100.0]]).all()


@pytest.mark.parametrize("name", ONLINE)
def test_learns_self_outside_the_original_box(name, data, rng):
    model = MODEL_CLASSES[name](random_state=0).fit(data[0])
    fresh = rng.normal([12.0, 12.0], 0.1, size=(40, 2))
    assert model.is_nonself(fresh).all()
    model.partial_fit(fresh)
    assert not model.is_nonself(fresh).any()


@pytest.mark.parametrize("name", ONLINE)
def test_partial_fit_before_fit(name, data):
    X_train, X_test, _ = data
    a = MODEL_CLASSES[name](random_state=0).partial_fit(X_train)
    b = MODEL_CLASSES[name](random_state=0).fit(X_train)
    assert np.array_equal(a.decision_function(X_test),
                          b.decision_function(X_test))


@pytest.mark.parametrize("name", ONLINE)
def test_confirmed_nonself_is_learned(name, data):
    """Feedback flips a point that sits just inside the self margin."""
    X_train, _, _ = data
    model = MODEL_CLASSES[name](self_radius=0.1, random_state=0).fit(X_train)
    grid = np.stack(np.meshgrid(*[np.linspace(-5, 5, 80)] * 2), -1)
    grid = grid.reshape(-1, 2)
    gap = model.space_.nearest(model._transform(grid))[0][:, 0]
    missed = grid[~model.is_nonself(grid) & (gap > 0.07)]
    assert len(missed)
    point = missed[:1]
    model.partial_fit(point, [1])
    assert model.is_nonself(point)[0]
    assert model.decision_function(X_train).max() <= 1e-9


def test_partial_fit_label_validation(data):
    model = nsa.NSSAC(random_state=0).fit(data[0])
    with pytest.raises(ValueError, match="0 or 1"):
        model.partial_fit(data[0], [0])


def test_nssac_resizes_and_moves(data, rng):
    model = nsa.NSSAC(random_state=0).fit(data[0])
    model.partial_fit(rng.normal([0.0, 0.0], 0.3, size=(100, 2)))
    assert model.n_resized_ > 0
    gap = model.space_.clearance(model.detectors_)
    assert (model.detector_radii_ <= gap + 1e-9).all()
