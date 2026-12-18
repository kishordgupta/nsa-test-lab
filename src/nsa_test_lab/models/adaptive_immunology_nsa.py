"""NSA driven by adaptive immunoregulation."""

from __future__ import annotations

import numpy as np

from ..utils.space import select_uncovered
from .adaptive_nsa import adaptive_radii
from .base_nsa import BaseSphereNSA

__all__ = ["AINSA"]


class AINSA(BaseSphereNSA):
    """Adaptive-immunoregulation NSA.

    The self radius of every self sample is computed from its neighbourhood.
    Candidate positions are then regulated like antibodies: contact with self
    stimulates movement away from it, and a high concentration of similar
    detectors suppresses a candidate and pushes it towards open space.

    Parameters
    ----------
    optimization_iter : int, optional (default=15)
        Regulation rounds.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    H. Deng and T. Yang, "A negative selection algorithm based on adaptive
    immunoregulation," ICCIA, 2020.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 optimization_iter=15, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter

    def _generate(self, space, rng):
        self_radii = adaptive_radii(space)
        k = min(8, len(space.samples))

        def allowed(points):
            distance, index = space.nearest(points, k)
            radius = (distance - self_radii[index]).min(axis=1)
            # Bound for selves beyond the k nearest, which were not checked.
            return radius if k == len(space.samples) else np.minimum(
                radius, distance[:, -1] - self_radii.max())

        points = space.sample(rng, 2 * self.n_detectors)
        for iteration in range(self.optimization_iter):
            size = allowed(points)
            decay = 1.0 - iteration / self.optimization_iter
            gap = points[:, None, :] - points[None, :, :]
            distance = np.linalg.norm(gap, axis=2)
            reach = np.maximum(size, space.self_radius)
            affinity = np.exp(-(distance / reach[None, :]) ** 2)
            np.fill_diagonal(affinity, 0.0)
            concentration = affinity.sum(axis=1)
            suppression = np.einsum("ij,ijk->ik", affinity, gap)
            norms = np.linalg.norm(suppression, axis=1, keepdims=True)
            suppression /= np.where(norms > 1e-12, norms, 1.0)
            stimulation = space.away_from_self(points, k=3)
            weight = np.where(size > 0, concentration
                              / (1 + concentration), 0.0)[:, None]
            move = np.where((size > 0)[:, None], weight * suppression,
                            stimulation)
            moved = space.clip(points + decay * reach[:, None] * 0.5 * move)
            accept = (allowed(moved) > 0) | (size <= 0)
            points[accept] = moved[accept]
        # Random candidates top up the regulated ones near the boundary.
        points = np.vstack([points, space.sample(rng, self._budget)])
        size = allowed(points)
        keep = select_uncovered(points, size, self.n_detectors)
        return points[keep], size[keep]
