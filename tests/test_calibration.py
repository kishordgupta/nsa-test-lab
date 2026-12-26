"""How ``threshold_`` is set, and what ``predict`` flags on new data."""

import warnings

import numpy as np
import pytest
from sklearn.base import clone

import nsa_test_lab as nsa
from nsa_test_lab.factory import MODEL_CLASSES, MODEL_INFO
from nsa_test_lab.utils import generate_data

MODELS = sorted(MODEL_CLASSES)
ONLINE = sorted(n for n, i in MODEL_INFO.items() if i.online)


@pytest.fixture(scope="module")
def normal():
    """Normal samples only: 300 to train on and 1000 unseen."""
    X = generate_data(n_train=1300, random_state=0)[0]
    return X[:300], X[300:]


@pytest.mark.parametrize("name", MODELS)
def test_predict_keeps_the_false_alarm_rate(name, normal):
    """Regression: 1.0 flagged up to 60% of new normal data at 10%."""
    X_train, X_new = normal
    model = MODEL_CLASSES[name](contamination=0.1, random_state=0)
    model.fit(X_train)
    assert model.predict(X_new).mean() <= 0.15
    assert model.labels_.mean() <= 0.1 + 1e-9


@pytest.mark.parametrize("name", ["OALIDetector", "VDetector", "VORNSA"])
def test_training_scores_alone_raise_false_alarms(name, normal):
    X_train, X_new = normal
    model = MODEL_CLASSES[name](contamination=0.1, calibration_folds=None,
                                random_state=0).fit(X_train)
    assert model.predict(X_new).mean() > 0.15


@pytest.mark.parametrize("contamination", [0.02, 0.05, 0.2])
def test_false_alarm_rate_follows_contamination(contamination, normal):
    X_train, X_new = normal
    rate = nsa.VDetector(contamination=contamination, random_state=0).fit(
        X_train).predict(X_new).mean()
    assert contamination / 3 <= rate <= 1.5 * contamination


@pytest.mark.parametrize("name", MODELS)
def test_folds_do_not_change_the_detectors(name, data):
    X_train, X_test, _ = data
    model = MODEL_CLASSES[name](random_state=0)
    plain = clone(model).set_params(calibration_folds=None).fit(X_train)
    model.fit(X_train)
    assert np.array_equal(model.decision_function(X_test),
                          plain.decision_function(X_test))
    assert np.array_equal(model.is_nonself(X_test), plain.is_nonself(X_test))


@pytest.mark.parametrize("name", MODELS)
def test_held_out_scores_are_reproducible(name, data):
    X_train = data[0]
    a = MODEL_CLASSES[name](random_state=0).fit(X_train)
    b = MODEL_CLASSES[name](random_state=0).fit(X_train)
    assert np.array_equal(a.decision_scores_, b.decision_scores_)
    assert a.threshold_ == b.threshold_
    assert np.isfinite(a.decision_scores_).all()


def test_training_rows_score_higher_when_held_out(normal):
    X_train = normal[0]
    model = nsa.VDetector(random_state=0).fit(X_train)
    seen = model.decision_function(X_train)
    assert model.decision_scores_.mean() > seen.mean()
    assert model.threshold_ > np.percentile(seen, 90)


@pytest.mark.parametrize("folds", [2, 3, 10, 1000])
def test_number_of_folds(folds, data):
    X_train = data[0]
    model = nsa.VDetector(calibration_folds=folds, random_state=0).fit(X_train)
    assert model.decision_scores_.shape == (len(X_train),)


@pytest.mark.parametrize("folds", [0, 1, -3, 2.5, True, "5"])
def test_invalid_folds(folds, data):
    with pytest.raises(ValueError, match="calibration_folds"):
        nsa.VDetector(calibration_folds=folds).fit(data[0])


@pytest.mark.parametrize("name", MODELS)
@pytest.mark.parametrize("n_samples", [1, 2, 3])
def test_very_small_training_sets(name, n_samples, data):
    X = data[0][:n_samples]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = MODEL_CLASSES[name](random_state=0).fit(X)
    assert model.decision_scores_.shape == (n_samples,)
    assert model.predict(X).shape == (n_samples,)


def test_random_state_instance_and_global_state(data):
    X_train = data[0]
    shared = np.random.RandomState(4)
    first = nsa.VDetector(random_state=shared).fit(X_train)
    again = nsa.VDetector(random_state=shared).fit(X_train)
    assert not np.array_equal(first.detectors_, again.detectors_)
    np.random.seed(7)
    a = nsa.VDetector().fit(X_train)
    np.random.seed(7)
    b = nsa.VDetector().fit(X_train)
    assert np.array_equal(a.detectors_, b.detectors_)
    assert a.threshold_ == b.threshold_


def test_falls_back_when_a_fold_cannot_be_fitted(data):
    class Fragile(nsa.VDetector):
        def _generate(self, space, rng):
            if len(space.samples) < 200:
                raise ValueError("No detector survived negative selection.")
            return super()._generate(space, rng)

    X_train = data[0]
    with pytest.warns(UserWarning, match="training scores"):
        model = Fragile(random_state=0).fit(X_train)
    assert np.allclose(model.decision_scores_,
                       model.decision_function(X_train))


def test_labelled_rows_are_held_out_too(data, rng):
    X_train = data[0]
    attacks = rng.normal([0.0, 0.0], 0.15, size=(20, 2))
    X = np.vstack([X_train, attacks])
    y = np.r_[np.zeros(len(X_train), int), np.ones(20, int)]
    model = nsa.NSNAD(random_state=0).fit(X, y)
    assert model.decision_scores_.shape == (len(X),)
    assert len(model.nonself_samples_) == 20
    assert len(model.space_.samples) == len(X_train)
    # One labelled attack is enough: every fold still has self samples.
    single = nsa.NSNAD(random_state=0).fit(X[:len(X_train) + 1],
                                           y[:len(X_train) + 1])
    assert np.isfinite(single.decision_scores_).all()


@pytest.mark.parametrize("name", ONLINE)
def test_partial_fit_keeps_rows_held_out(name, data, rng):
    X_train = data[0]
    model = MODEL_CLASSES[name](random_state=0).fit(X_train)
    fresh = rng.normal([0.0, 0.0], 0.1, size=(60, 2))
    model.partial_fit(fresh)
    if name != "OALIDetector":  # It learns from self samples only.
        model.partial_fit(fresh[:1] + 0.01, [1])
    seen = model.decision_function(np.vstack([X_train, fresh]))
    assert model.decision_scores_.shape == seen.shape
    assert model.decision_scores_.mean() > seen.mean()
    assert len(model._twins_) == 5
    for index, twin in enumerate(model._twins_):
        assert len(twin.space_.samples) == np.sum(model._fold_ != index)
        assert np.array_equal(twin.space_.low, model.space_.low)


@pytest.mark.parametrize("name", ONLINE)
def test_partial_fit_without_folds_scores_seen_rows(name, data, rng):
    X_train = data[0]
    model = MODEL_CLASSES[name](calibration_folds=None, random_state=0)
    model.fit(X_train)
    fresh = rng.normal([0.0, 0.0], 0.1, size=(60, 2))
    model.partial_fit(fresh)
    assert np.allclose(
        model.decision_scores_,
        model.decision_function(np.vstack([X_train, fresh])))


@pytest.mark.parametrize("name", ONLINE)
@pytest.mark.parametrize("shift", [0.0, 6.0])
def test_online_false_alarm_rate(name, shift):
    """Also after half of the normal data has moved to a new region."""
    X = generate_data(n_train=1500, random_state=1)[0]
    later = X + [shift, 0.0]
    model = MODEL_CLASSES[name](contamination=0.1, random_state=0)
    model.fit(X[:300])
    for start in range(300, 600, 100):
        model.partial_fit(later[start:start + 100])
    unseen = np.vstack([X[600:1050], later[1050:]])
    assert 0.03 <= model.predict(unseen).mean() <= 0.15


@pytest.mark.parametrize("name", ONLINE)
def test_online_detectors_survive_pickling_and_refitting(name, data, rng):
    import pickle

    X_train, X_test, _ = data
    model = MODEL_CLASSES[name](random_state=0).fit(X_train)
    copy = pickle.loads(pickle.dumps(model))
    fresh = rng.normal([0.0, 0.0], 0.1, size=(40, 2))
    model.partial_fit(fresh)
    copy.partial_fit(fresh)
    assert np.array_equal(model.decision_scores_, copy.decision_scores_)
    model.fit(X_train)
    assert len(model._fold_) == len(X_train)
    # Folds are optional after the fact, too.
    model.set_params(calibration_folds=None).partial_fit(fresh)
    assert np.allclose(model.decision_scores_, model.decision_function(
        np.vstack([X_train, fresh])))
    # Folds that missed an update are not used again.
    model.set_params(calibration_folds=5).partial_fit(fresh)
    assert np.allclose(model.decision_scores_, model.decision_function(
        np.vstack([X_train, fresh, fresh])))
