"""Grid-based real-valued NSA with ordered candidate filtering."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["GBRNSA"]


class GBRNSA(BaseSphereNSA):
    """Grid-based real-valued NSA with two filtering steps.

    Candidates are collected in small batches and processed from largest to
    smallest. A candidate whose center is already covered is suppressed, and
    an older detector lying entirely inside a new one is removed. Both steps
    reduce redundant detectors without losing coverage.

    Parameters
    ----------
    batch_size : int, optional (default=64)
        Candidates sorted and filtered together.

    Attributes
    ----------
    n_suppressed_, n_removed_ : int
        Candidates suppressed and detectors removed.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    Notes
    -----
    The published grid speeds up nearest-self queries. Here a spatial index
    from scikit-learn does that and returns the same distances.

    References
    ----------
    R. Zhang, T. Li and X. Xiao, "A real-valued negative selection algorithm
    based on grid for anomaly detection," Abstract and Applied Analysis,
    2013.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, batch_size=64,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.batch_size = batch_size

    def _generate(self, space, rng):
        centers = np.empty((0, space.n_features))
        radii = np.empty(0)
        self.n_suppressed_ = self.n_removed_ = 0
        for start in range(0, self._budget, self.batch_size):
            points = space.sample(rng, min(self.batch_size,
                                           self._budget - start))
            size = space.clearance(points)
            for index in np.argsort(-size):
                if size[index] <= 0:
                    break
                gap = np.linalg.norm(centers - points[index], axis=1)
                if np.any(gap <= radii):
                    self.n_suppressed_ += 1
                    continue
                keep = gap + radii > size[index]
                self.n_removed_ += int(np.sum(~keep))
                centers = np.vstack([centers[keep], points[index]])
                radii = np.r_[radii[keep], size[index]]
                if len(centers) >= self.n_detectors:
                    return centers, radii
        return centers, radii
