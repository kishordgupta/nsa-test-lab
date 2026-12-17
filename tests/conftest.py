import numpy as np
import pytest

from nsa_test_lab.utils import generate_data


@pytest.fixture(scope="session")
def data():
    return generate_data(n_train=200, n_test=200, contamination=0.2,
                         random_state=3)


@pytest.fixture(scope="session")
def moons():
    from sklearn.datasets import make_moons

    X, _ = make_moons(300, noise=0.05, random_state=0)
    return X


@pytest.fixture
def rng():
    return np.random.RandomState(0)
