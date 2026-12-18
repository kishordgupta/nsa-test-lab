"""Real-valued negative selection with fixed-radius, migrating detectors."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["RNSA"]


class RNSA(BaseSphereNSA):
    """Real-valued NSA with equal-radius detectors that move and age.

    Detectors start at random positions. One that touches self moves away
    from its nearest self samples and ages; when too old it is replaced. One
    that tolerates self moves away from overlapping detectors. Step sizes
    decay so the population settles.

    Parameters
    ----------
    radius : float or None, optional (default=None)
        Common detector radius in scaled space. ``None`` picks the radius at
        which ``n_detectors`` spheres tile the box, capped so that tolerant
        positions exist.
    max_iter : int, optional (default=30)
        Number of movement rounds.
    max_age : int, optional (default=5)
        Consecutive rounds a detector may touch self before replacement.

    Other parameters are described in
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    References
    ----------
    F. Gonzalez and D. Dasgupta, "Anomaly detection using real-valued
    negative selection," Genetic Programming and Evolvable Machines, 2003.
    """

    def __init__(self, contamination=0.1, n_detectors=128, radius=None,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 max_iter=30, max_age=5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.radius = radius
        self.max_iter = max_iter
        self.max_age = max_age

    def _generate(self, space, rng):
        radius = space.packing_radius(rng, self.n_detectors, self.radius)
        centers = space.sample(rng, self.n_detectors)
        age = np.zeros(len(centers), dtype=int)
        for iteration in range(self.max_iter):
            step = radius * np.exp(-iteration / self.max_iter)
            touching = space.clearance(centers) < radius
            age = np.where(touching, age + 1, 0)
            move = np.zeros_like(centers)
            if touching.any():
                move[touching] = space.away_from_self(centers[touching], k=3)
            gap = centers[:, None, :] - centers[None, :, :]
            distance = np.linalg.norm(gap, axis=2)
            weight = np.exp(-(distance / (2 * radius)) ** 2)
            np.fill_diagonal(weight, 0.0)
            push = np.einsum("ij,ijk->ik", weight, gap)
            norms = np.linalg.norm(push, axis=1, keepdims=True)
            push = push / np.where(norms > 1e-12, norms, 1.0)
            overlapping = ~touching & (
                (distance + np.eye(len(centers)) * 1e9).min(axis=1)
                < 2 * radius)
            move[overlapping] = push[overlapping]
            centers = space.clip(centers + step * move)
            old = age > self.max_age
            centers[old] = space.sample(rng, old.sum())
            age[old] = 0
        return self._fill(space, rng, centers, radius)

    def _fill(self, space, rng, centers, radius):
        """Drop non-tolerant detectors and refill from random candidates."""
        centers = centers[space.clearance(centers) >= radius]
        spent = 0
        while len(centers) < self.n_detectors and spent < self._budget:
            fresh = space.sample(rng, min(512, self._budget - spent))
            spent += len(fresh)
            fresh = fresh[space.clearance(fresh) >= radius]
            centers = np.vstack([centers, fresh])[:self.n_detectors]
        return centers, np.full(len(centers), radius)
