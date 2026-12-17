"""Adapt a detector to new normal behaviour and to confirmed attacks."""

import numpy as np

from nsa_test_lab import NSSAC
from nsa_test_lab.utils import generate_data

if __name__ == "__main__":
    rng = np.random.RandomState(42)
    X_train, _, _ = generate_data(random_state=42)
    model = NSSAC(random_state=42).fit(X_train)

    new_normal = rng.normal([0.0, 0.0], 0.1, size=(50, 2))
    print("Alarms before update:", model.is_nonself(new_normal).mean())
    model.partial_fit(new_normal)
    print("Alarms after update: ", model.is_nonself(new_normal).mean())

    attack = np.array([[0.6, 0.6]])
    model.partial_fit(attack, y=[1])
    print("Attack recognised:   ", model.is_nonself(attack)[0])
