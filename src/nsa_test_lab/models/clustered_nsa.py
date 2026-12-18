"""Clustered NSA with fruit fly optimisation."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from ..utils.optimize import compete
from ..utils.space import unit_vectors
from .base_nsa import BaseSphereNSA

__all__ = ["CNSA"]


class CNSA(BaseSphereNSA):
    """Clustered NSA whose detectors are placed by fruit fly optimisation.

    Self is clustered and the detector budget is shared between clusters by
    size. Every detector is a swarm of flies that starts near its cluster and
    flies in random directions. The whole swarm moves to the fly with the
    best "smell", the non-self space it would cover that others do not.

    Parameters
    ----------
    n_clusters : int, optional (default=12)
        Number of self clusters.
    optimization_iter : int, optional (default=15)
        Flight rounds.
    n_flies : int, optional (default=6)
        Flies per swarm.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    R. Chikh and S. Chikhi, "Clustered negative selection algorithm and fruit
    fly optimization for email spam detection," Journal of Ambient
    Intelligence and Humanized Computing, 2019.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_clusters=12,
                 optimization_iter=15, n_flies=6, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_clusters = n_clusters
        self.optimization_iter = optimization_iter
        self.n_flies = n_flies

    def _generate(self, space, rng):
        n_clusters = min(self.n_clusters,
                         len(np.unique(space.samples, axis=0)))
        model = KMeans(n_clusters, n_init=5, random_state=rng).fit(
            space.samples)
        self.cluster_centers_ = model.cluster_centers_
        share = np.bincount(model.labels_, minlength=n_clusters)
        home = rng.choice(n_clusters, size=self.n_detectors,
                          p=share / share.sum())
        spread = np.linalg.norm(
            space.samples - self.cluster_centers_[model.labels_], axis=1)
        reach = max(float(spread.max()), space.self_radius)
        shape = (self.n_detectors, space.n_features)
        swarm = space.clip(self.cluster_centers_[home]
                           + reach * rng.uniform(0.5, 2, (shape[0], 1))
                           * unit_vectors(rng, shape))
        probes = space.nonself_probes(rng, 1024)
        for iteration in range(self.optimization_iter):
            step = reach * 0.9 ** iteration
            best, best_smell = swarm.copy(), None
            for _ in range(self.n_flies):
                fly = space.clip(swarm + step * rng.uniform(
                    size=(shape[0], 1)) * unit_vectors(rng, shape))
                current, smell = compete(space, probes, swarm, fly)
                if best_smell is None:
                    best_smell = current
                better = smell > best_smell
                best[better] = fly[better]
                best_smell = np.maximum(best_smell, smell)
            swarm = best
        points = np.vstack([swarm, space.sample(rng, self._budget)])
        return self._mature(space, points)
