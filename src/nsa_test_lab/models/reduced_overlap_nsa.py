"""NSA that limits the overlap between detectors."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["RENNSA"]


class RENNSA(BaseSphereNSA):
    """Reduced-overlap NSA.

    The overlap of two detectors is how deep they interpenetrate relative to
    the smaller diameter: 0 when separate, 1 when one contains the other.
    Candidates are accepted from largest to smallest, and only while their
    overlap with every accepted detector is at most ``max_overlap``.

    Parameters
    ----------
    max_overlap : float in (0, 1], optional (default=0.4)
        Largest allowed pairwise overlap.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    Y. Ren, X. Wang and C. Zhang, "A novel fault diagnosis method based on
    improved negative selection algorithm," IEEE Transactions on
    Instrumentation and Measurement, 2020.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, max_overlap=0.4,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.max_overlap = max_overlap

    def _generate(self, space, rng):
        points = space.sample(rng, self._budget)
        radii = space.clearance(points)
        order = np.argsort(-radii)
        points, radii = points[order], radii[order]
        allowed = radii > 0
        chosen = []
        for index in range(len(points)):
            if len(chosen) >= self.n_detectors:
                break
            if not allowed[index]:
                continue
            chosen.append(index)
            gap = np.linalg.norm(points - points[index], axis=1)
            allowed &= overlap(gap, radii[index], radii) <= self.max_overlap
        return points[chosen], radii[chosen]


def overlap(gap, radius_a, radius_b):
    """Penetration depth relative to the smaller diameter, in [0, 1]."""
    smaller = np.maximum(np.minimum(radius_a, radius_b), 1e-12)
    return np.clip((radius_a + radius_b - gap) / (2 * smaller), 0.0, 1.0)
