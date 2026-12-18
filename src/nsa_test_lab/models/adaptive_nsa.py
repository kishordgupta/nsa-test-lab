"""Self-adaptive NSA: adaptive self profile and growing detectors."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseSphereNSA

__all__ = ["ANSA"]


class ANSA(BaseSphereNSA):
    """NSA that adapts the self radii and grows its detectors.

    The self profile is built from part of the self set. Each chosen sample
    gets a radius matched to its local density and large enough to contain
    the samples it stands for. Detectors then move away from the profile
    while doing so lets them grow.

    Parameters
    ----------
    growth_steps : int, optional (default=10)
        Attempts to move and enlarge each detector.

    Attributes
    ----------
    profile_centers_, profile_radii_ : ndarray
        The adaptive self profile.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    J. Zeng et al., "A self-adaptive negative selection algorithm used for
    anomaly detection," Progress in Natural Science, 2009.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, growth_steps=10,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.growth_steps = growth_steps

    def _generate(self, space, rng):
        radii = adaptive_radii(space)
        chosen = _cover(space.samples, radii)
        self.profile_centers_ = space.samples[chosen]
        self.profile_radii_ = radii[chosen]

        def allowed(points):
            gap = cdist(points, self.profile_centers_) - self.profile_radii_
            nearest = gap.argmin(axis=1)
            return gap[np.arange(len(points)), nearest], nearest

        points = space.sample(rng, self._budget)
        size, nearest = allowed(points)
        points, size, nearest = (a[size > 0] for a in (points, size, nearest))
        step = 0.5 * float(np.median(size)) if len(size) else 0.0
        for _ in range(self.growth_steps):
            away = points - self.profile_centers_[nearest]
            away /= np.maximum(np.linalg.norm(away, axis=1, keepdims=True),
                               1e-12)
            # Half the candidates grow; the rest keep covering the boundary.
            moved = points.copy()
            moved[::2] = space.clip(points[::2] + step * away[::2])
            new_size, new_nearest = allowed(moved)
            better = new_size > size
            points[better] = moved[better]
            size[better], nearest[better] = (new_size[better],
                                             new_nearest[better])
            step *= 0.7
        return self._mature(space, points, size)


def adaptive_radii(space, k=3, low=0.5, high=2.0):
    """Self radius per sample: wider where the self set is sparse."""
    local = space.neighbor_distance(k)
    scale = np.median(local)
    ratio = local / scale if scale > 1e-12 else np.ones_like(local)
    return space.self_radius * np.clip(ratio, low, high)


def _cover(points, radii):
    """Choose samples whose own balls cover the whole self set."""
    uncovered = np.ones(len(points), dtype=bool)
    chosen = []
    for index in np.argsort(-radii):
        if not uncovered[index]:
            continue
        chosen.append(index)
        gap = np.linalg.norm(points - points[index], axis=1)
        uncovered &= gap > radii[index]
        uncovered[index] = False
        if not uncovered.any():
            break
    return np.asarray(chosen)
