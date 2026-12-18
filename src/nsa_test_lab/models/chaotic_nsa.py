"""NSA with chaotic candidate generation."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["ChaoticNSA"]


class ChaoticNSA(BaseSphereNSA):
    """Chaos-based NSA.

    Candidates follow the logistic map ``x <- 4 x (1 - x)`` in every
    dimension instead of a random number generator. The map is ergodic, so
    the sequence visits the whole box without repeating. Promising detectors
    are then refined by a chaotic local search.

    Parameters
    ----------
    optimization_iter : int, optional (default=10)
        Rounds of chaotic local search.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    I. Aydin, M. Karakose and E. Akin, "Chaotic-based hybrid negative
    selection algorithm and its applications in fault and anomaly detection,"
    Expert Systems with Applications, 2010.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=10, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter

    def _generate(self, space, rng):
        state = rng.uniform(0.05, 0.95, size=space.n_features)
        length = self._budget + self.optimization_iter
        orbit = np.empty((length, space.n_features))
        for i in range(length):
            state = 4.0 * state * (1.0 - state)
            # Guard the two fixed points that floating point can reach.
            state = np.where((state < 1e-12) | (state > 1 - 1e-12),
                             0.345678, state)
            orbit[i] = state
        # The map favours the borders; this change of variable undoes that.
        orbit = 2.0 / np.pi * np.arcsin(np.sqrt(orbit))
        points = space.low + orbit * (space.high - space.low)
        centers, radii = self._mature(space, points[:self._budget])
        for wave in orbit[self._budget:]:
            shift = (np.roll(wave, 1) - 0.5) * radii[:, None]
            moved = space.clip(centers + shift)
            size = space.clearance(moved)
            better = size > radii
            centers[better], radii[better] = moved[better], size[better]
        return centers, radii
