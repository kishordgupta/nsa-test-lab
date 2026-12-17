"""Improved variable-radius NSA with a coverage check before tolerance."""

from __future__ import annotations

import numpy as np

from ..utils.space import sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["IVRNSA"]


class IVRNSA(BaseSphereNSA):
    """Variable-radius NSA that skips tolerance checks for covered space.

    A candidate is first compared with the mature detectors. Only candidates
    outside all of them go through the costly comparison with self. A new
    detector also removes older detectors that it contains entirely.

    Attributes
    ----------
    n_tolerance_checks_ : int
        Candidates compared with the self set.
    n_skipped_ : int
        Candidates rejected by mature detectors without that comparison.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for parameters.

    References
    ----------
    P. Wu and X. Zheng, "An improved variable-radius real-valued negative
    selection algorithm," Journal of Information and Computational Science,
    2012.
    """

    _block = 32

    def _generate(self, space, rng):
        centers = np.empty((0, space.n_features))
        radii = np.empty(0)
        self.n_tolerance_checks_ = self.n_skipped_ = 0
        for _ in range(0, self._budget, self._block):
            points = space.sample(rng, self._block)
            fresh = points[sphere_margin(points, centers, radii) < 0]
            self.n_skipped_ += len(points) - len(fresh)
            self.n_tolerance_checks_ += len(fresh)
            for center, radius in zip(fresh, space.clearance(fresh)):
                if radius <= 0:
                    continue
                gap = np.linalg.norm(centers - center, axis=1)
                if np.any(gap <= radii):
                    continue
                keep = gap + radii > radius
                centers = np.vstack([centers[keep], center])
                radii = np.r_[radii[keep], radius]
                if len(centers) >= self.n_detectors:
                    return centers, radii
        return centers, radii
