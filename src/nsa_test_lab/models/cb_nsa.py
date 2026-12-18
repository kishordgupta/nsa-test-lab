"""NSA with a hierarchically clustered self set."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, KMeans

from .base_nsa import BaseSphereNSA

__all__ = ["CBNSA"]

# Agglomerative clustering needs memory quadratic in the number of rows.
_MAX_AGGLOMERATIVE = 2000


class CBNSA(BaseSphereNSA):
    """Clustering-based NSA.

    The self set is clustered hierarchically, and each cluster is replaced by
    its enclosing ball. Candidates are checked against a handful of balls
    instead of every self sample. Detectors stay tolerant of all self samples
    because the balls contain them.

    Parameters
    ----------
    n_clusters : int, optional (default=12)
        Number of self clusters. Fewer clusters are faster but protect more
        empty space.

    Attributes
    ----------
    cluster_centers_, cluster_radii_ : ndarray
        Enclosing balls of the self clusters.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    W. Chen, T. Li, X. Liu and B. Zhang, "A negative selection algorithm
    based on hierarchical clustering of self set," Science China Information
    Sciences, 2013.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_clusters=12,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_clusters = n_clusters

    def _cluster(self, samples, rng):
        n_unique = len(np.unique(samples, axis=0))
        n_clusters = min(self.n_clusters, n_unique)
        if n_clusters == len(samples) or n_clusters < 2:
            return np.arange(len(samples)) % max(n_clusters, 1)
        model = AgglomerativeClustering(n_clusters=n_clusters)
        if len(samples) <= _MAX_AGGLOMERATIVE:
            return model.fit_predict(samples)
        # Merge micro-clusters instead of rows for large self sets.
        micro = KMeans(min(_MAX_AGGLOMERATIVE // 4, n_unique), n_init=1,
                       random_state=rng).fit(samples)
        return model.fit_predict(micro.cluster_centers_)[micro.labels_]

    def _enclose(self, samples, labels):
        centers, radii = [], []
        for label in np.unique(labels):
            members = samples[labels == label]
            centers.append(members.mean(axis=0))
            radii.append(np.linalg.norm(members - centers[-1], axis=1).max())
        return np.asarray(centers), np.asarray(radii)

    def _generate(self, space, rng):
        self.cluster_centers_, self.cluster_radii_ = self._enclose(
            space.samples, self._cluster(space.samples, rng))
        points = space.sample(rng, self._budget)
        radii = (cdist(points, self.cluster_centers_)
                 - self.cluster_radii_).min(axis=1) - space.self_radius
        return self._mature(space, points, radii)
