"""NSA refined over a hierarchy of self clusters."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseSphereNSA

__all__ = ["HCRNSA"]


class HCRNSA(BaseSphereNSA):
    """Hierarchical-clustering NSA that works from coarse to fine.

    The first level covers the box around one large self ball. Each further
    level halves the ball radius and samples only around the previous level's
    balls, so detectors are spent near the self region where coarse levels
    left gaps.

    Parameters
    ----------
    n_levels : int, optional (default=5)
        Maximum number of hierarchy levels.

    Attributes
    ----------
    level_sizes_ : list of (int, int)
        Self balls and detectors at every level.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    W. Chen, X. Liu, T. Li, Y. Shi, X. Zheng and H. Zhao, "A negative
    selection algorithm based on hierarchical clustering of self set and its
    application in anomaly detection," IJCIS, 2011.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, n_levels=5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_levels = n_levels

    def _generate(self, space, rng):
        levels = self._hierarchy(space)
        centers = np.empty((0, space.n_features))
        radii = np.empty(0)
        self.level_sizes_ = []
        for depth, (ball_centers, ball_radii) in enumerate(levels):
            left = len(levels) - depth
            quota = (self.n_detectors - len(centers)) // left
            budget = max(64, self._budget // len(levels))
            if depth == 0:
                points = space.sample(rng, budget)
            else:
                parents, parent_radii = levels[depth - 1]
                pick = rng.randint(len(parents), size=budget)
                reach = parent_radii[pick] + 2 * space.self_radius
                points = space.clip(parents[pick] + reach[:, None]
                                    * rng.uniform(-1, 1, size=(
                                        budget, space.n_features)))
                if left == 1:
                    # Coarse balls can block remote space; revisit it.
                    points = np.vstack([points, space.sample(rng, budget)])
            size = (cdist(points, ball_centers) - ball_radii).min(
                axis=1) - space.self_radius
            added = 0
            for point, radius in zip(points, size):
                if added >= quota:
                    break
                if radius <= 0 or np.any(np.linalg.norm(
                        centers - point, axis=1) <= radii):
                    continue
                centers = np.vstack([centers, point])
                radii = np.r_[radii, radius]
                added += 1
            self.level_sizes_.append((len(ball_centers), added))
        return centers, radii

    def _hierarchy(self, space):
        samples = space.samples
        center = samples.mean(axis=0)
        radius = float(np.linalg.norm(samples - center, axis=1).max())
        groups = [np.arange(len(samples))]
        levels = [(center[None, :], np.array([radius]))]
        target = radius
        while (len(levels) < self.n_levels and target > space.self_radius
               and len(groups) < len(samples)):
            target /= 2
            groups = [child for group in groups
                      for child in self._split(samples, group, target)]
            centers = np.array([samples[g].mean(axis=0) for g in groups])
            radii = np.array([
                np.linalg.norm(samples[g] - c, axis=1).max()
                for g, c in zip(groups, centers)])
            levels.append((centers, radii))
        return levels

    @staticmethod
    def _split(samples, members, radius):
        groups = []
        while len(members):
            gap = np.linalg.norm(samples[members] - samples[members[0]],
                                 axis=1)
            groups.append(members[gap <= radius])
            members = members[gap > radius]
        return groups
