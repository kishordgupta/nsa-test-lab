"""Dual negative selection based on pattern recognition receptors."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from ..utils.space import sphere_margin, unit_vectors
from .cb_nsa import CBNSA

__all__ = ["PRR2NSA"]


class PRR2NSA(CBNSA):
    """Dual NSA with antigen-presenting cells (APCs) and T-cells.

    APC detectors are balls enclosing clusters of self. Anything outside all
    of them is non-self at once. T-cell detectors are generated inside the
    APC balls by negative selection, and catch anomalies hiding between self
    samples. A candidate T-cell must first differ from existing T-cells and
    then tolerate self, which gives the method its "dual" selection.

    Attributes
    ----------
    cluster_centers_, cluster_radii_ : ndarray
        APC detectors. The radii include the self radius.
    detectors_, detector_radii_ : ndarray
        T-cell detectors.

    See :class:`CBNSA` for parameters.

    References
    ----------
    X. Zheng, Y. Zhou and Y. Fang, "The dual negative selection algorithm
    based on pattern recognition receptor theory and its application in
    two-class data classification," Journal of Computers, 2013.
    """

    def _cluster(self, samples, rng):
        n_clusters = min(self.n_clusters, len(np.unique(samples, axis=0)))
        return KMeans(n_clusters, n_init=5, random_state=rng).fit_predict(
            samples)

    def _generate(self, space, rng):
        centers, radii = self._enclose(space.samples,
                                       self._cluster(space.samples, rng))
        self.cluster_centers_ = centers
        self.cluster_radii_ = radii + space.self_radius
        pick = rng.randint(len(centers), size=self._budget)
        reach = self.cluster_radii_[pick] * rng.uniform(
            size=self._budget) ** (1 / space.n_features)
        points = centers[pick] + reach[:, None] * unit_vectors(
            rng, (self._budget, space.n_features))
        return self._mature(space, points)

    def _set_detectors(self, centers, radii):
        # Compact clusters may leave no room for T-cells. The APC detectors
        # alone are then a valid model.
        self.detectors_ = centers
        self.detector_radii_ = radii
        self.n_detectors_ = len(centers)

    def _score(self, Z):
        outside = -sphere_margin(Z, self.cluster_centers_,
                                 self.cluster_radii_)
        return np.maximum(super()._score(Z), outside)
