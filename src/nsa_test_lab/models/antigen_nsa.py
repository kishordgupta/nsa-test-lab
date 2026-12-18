"""NSA guided by the density of the antigen space."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["AntigenNSA"]


class AntigenNSA(BaseSphereNSA):
    """Antigen-space-density NSA.

    Anomalies that matter are usually near normal behaviour, not in remote
    corners of the space. Candidates are resampled in proportion to the
    density of antigens (training samples) around them, so most detectors
    mature in non-self space next to dense self regions.

    Parameters
    ----------
    density_weight : float in [0, 1], optional (default=0.7)
        Share of candidates drawn by density. The rest stay uniform so remote
        space is still covered.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    T. Yang, W. Chen and T. Li, "An antigen space density based real-value
    negative selection algorithm," Applied Soft Computing, 2017.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 density_weight=0.7, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.density_weight = density_weight

    def _generate(self, space, rng):
        if not 0 <= self.density_weight <= 1:
            raise ValueError("density_weight must be in [0, 1]")
        pool = space.sample(rng, 2 * self._budget)
        pool = pool[space.clearance(pool) > 0]
        if not len(pool):
            return pool, np.empty(0)
        distance, _ = space.nearest(pool, k=10)
        nearest = distance[:, 0]
        bandwidth = max(float(np.quantile(nearest, 0.2)), space.self_radius)
        log_density = np.logaddexp.reduce(
            -0.5 * (distance / bandwidth) ** 2, axis=1)
        density = np.exp(log_density - log_density.max())
        weight = (self.density_weight * density / density.sum()
                  + (1 - self.density_weight) / len(pool))
        # Gumbel keys give a weighted random order without replacement.
        keys = np.log(weight) + rng.gumbel(size=len(pool))
        order = np.argsort(-keys)[:self._budget]
        return self._mature(space, pool[order])
