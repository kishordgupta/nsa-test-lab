"""Outlier-robust NSA inspired by immune suppression."""

from __future__ import annotations

import numpy as np

from ..utils.space import sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["ORNSA"]


class ORNSA(BaseSphereNSA):
    """Outlier-robust NSA with suppressing self detectors.

    Self samples are split into internal, boundary and outlier selves.
    Detectors ignore the outliers, so a few bad training rows no longer carve
    holes in the covered space. Boundary selves become suppressor detectors:
    a sample is non-self only if a detector matches it and no suppressor does.

    Parameters
    ----------
    outlier_fraction : float in (0, 1], optional (default=0.05)
        Most isolated share of the training rows that may be outliers. Rows
        are only treated as outliers if they are also far from the rest.

    Attributes
    ----------
    self_type_ : ndarray of shape (n_self,)
        0 for internal, 1 for boundary and 2 for outlier selves.
    suppressors_ : ndarray
        Centers of the suppressor detectors, with radius ``self_radius``.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    G. Li, T. Li, J. Zeng and H. Li, "An outlier robust negative selection
    algorithm inspired by immune suppression," Journal of Computers, 2010.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 outlier_fraction=0.05, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.outlier_fraction = outlier_fraction

    def _generate(self, space, rng):
        isolation = space.neighbor_distance(5)
        outlier = isolation > max(
            np.quantile(isolation, 1 - self.outlier_fraction),
            2.0 * np.median(isolation))
        kept = np.flatnonzero(~outlier)
        points = space.sample(rng, self._budget)

        # Distance to the nearest kept self, looking past flagged outliers.
        k = min(len(space.samples), int(outlier.sum()) + 1)
        distance, index = space.nearest(points, k)
        first = np.argmax(~outlier[index], axis=1)
        rows = np.arange(len(points))
        radii = distance[rows, first] - space.self_radius
        centers, radii = self._mature(space, points, radii)

        self.self_type_ = np.where(outlier, 2, 0)
        if len(centers):
            distance, index = space.nearest(centers, k)
            first = np.argmax(~outlier[index], axis=1)
            boundary = np.unique(index[np.arange(len(centers)), first])
            self.self_type_[boundary] = 1
        self.suppressors_ = space.samples[
            kept[self.self_type_[kept] == 1]]
        return centers, radii

    def _score(self, Z):
        match = super()._score(Z)
        suppression = sphere_margin(
            Z, self.suppressors_, np.full(len(self.suppressors_),
                                          self.space_.self_radius))
        return np.minimum(match, -suppression)
