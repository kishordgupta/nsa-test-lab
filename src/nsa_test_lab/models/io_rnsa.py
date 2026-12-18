"""Immune-optimisation NSA with layered candidate generation."""

from __future__ import annotations

import numpy as np

from ..utils.space import select_uncovered, unit_vectors
from .base_nsa import BaseSphereNSA

__all__ = ["IORNSA"]


class IORNSA(BaseSphereNSA):
    """Immune-optimisation real-valued NSA.

    Candidates are generated in layers around the self samples, from far to
    near. In each layer the candidates with the largest radii are cloned and
    mutated, and the survivors that cover new space join the detector set.
    Far layers give few large detectors; near layers close the holes at the
    self boundary.

    Parameters
    ----------
    n_levels : int, optional (default=6)
        Number of layers.
    n_clones : int, optional (default=4)
        Clones of each selected candidate.

    Attributes
    ----------
    level_sizes_ : list of int
        Detectors matured in each layer, far to near.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    X. Xiao, T. Li and R. Zhang, "An immune optimization based real-valued
    negative selection algorithm," Applied Intelligence, 2015.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, n_levels=6,
                 n_clones=4, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_levels = n_levels
        self.n_clones = n_clones

    def _generate(self, space, rng):
        far = float(np.linalg.norm(space.high - space.low)) / 2
        near = max(space.self_radius, 1e-3 * far)
        shells = np.geomspace(far, near, self.n_levels)
        centers = np.empty((0, space.n_features))
        radii = np.empty(0)
        self.level_sizes_ = []
        budget = max(32, self._budget // (self.n_levels
                                          * (1 + self.n_clones // 2)))
        for level, shell in enumerate(shells):
            origin = space.samples[rng.randint(len(space.samples),
                                               size=budget)]
            reach = shell * rng.uniform(1, 2, size=(budget, 1))
            points = space.clip(
                origin + reach * unit_vectors(rng, origin.shape))
            # Clone the better half; better candidates mutate less.
            affinity = space.clearance(points)
            elite = points[np.argsort(-affinity)[:(budget + 1) // 2]]
            rank = np.linspace(0.1, 0.5, len(elite))
            clones = np.repeat(elite, self.n_clones, axis=0)
            scale = np.repeat(rank, self.n_clones)[:, None] * shell
            clones = space.clip(clones + scale * unit_vectors(
                rng, clones.shape))
            points = np.vstack([points, clones])
            points = points[rng.permutation(len(points))]
            size = space.clearance(points)
            quota = (self.n_detectors - len(centers)) // (
                self.n_levels - level)
            keep = select_uncovered(points, size, quota,
                                    mature=(centers, radii))
            centers = np.vstack([centers, points[keep]])
            radii = np.r_[radii, size[keep]]
            self.level_sizes_.append(len(keep))
        return centers, radii
