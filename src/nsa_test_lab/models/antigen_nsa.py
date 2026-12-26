"""NSA guided by the density of the antigen space."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["AntigenNSA"]


class AntigenNSA(BaseSphereNSA):
    """Antigen-space-density NSA (ASD-RNSA).

    Samples with many features often lie in subspaces of low dimension: the
    features that are exactly zero after scaling define the subspace of a
    sample, and the number of training samples in a subspace is its density.
    Detectors are generated only inside the subspaces that hold training
    samples, with the features outside the subspace kept at zero.

    A candidate that tolerates self is still suppressed when it lies inside
    a mature detector and, seen from that detector's centre, points towards
    the detector's nearest self sample within ``suppression_angle``. Other
    candidates inside a detector are kept, because they extend the coverage
    away from self. Generation in a subspace stops once the number of
    suppressed candidates reaches ``suppression_rate`` times the number of
    its detectors. This replaces the coverage estimate of the V-detector,
    which stops too early when there are many features.

    Parameters
    ----------
    suppression_angle : float in [0, 180], optional (default=90.0)
        Largest angle, in degrees, between the direction to the candidate
        and the direction to the nearest self sample at which a covered
        candidate is suppressed. 180 suppresses every covered candidate.
    suppression_rate : float, optional (default=1.0)
        Ratio of suppressed candidates to detectors at which generation in
        a subspace stops.

    Attributes
    ----------
    subspaces_ : ndarray of bool, shape (n_subspaces, n_features)
        Features that are free in each subspace, densest subspace first.
    subspace_density_ : ndarray of shape (n_subspaces,)
        Training samples in each subspace.
    subspace_detectors_ : ndarray of shape (n_subspaces,)
        Detectors generated in each subspace.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    Notes
    -----
    The paper has no upper limit on the number of detectors. Here
    ``n_detectors`` and the candidate budget are shared out over the
    subspaces in proportion to their density.

    A feature is zero after scaling when it has the lowest value seen in
    training, so data without exact zeros gives one large subspace and a few
    small ones. If no subspace has room for a detector, as when all training
    samples are equal, detectors are generated in the full space.

    References
    ----------
    T. Yang, W. Chen and T. Li, "An antigen space density based real-value
    negative selection algorithm," Applied Soft Computing, vol. 61, 2017.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 suppression_angle=90.0, suppression_rate=1.0,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.suppression_angle = suppression_angle
        self.suppression_rate = suppression_rate

    def _check_params(self):
        super()._check_params()
        if not 0 <= self.suppression_angle <= 180:
            raise ValueError("suppression_angle must be in [0, 180], got: "
                             f"{self.suppression_angle!r}")
        if not self.suppression_rate > 0:
            raise ValueError("suppression_rate must be positive, got: "
                             f"{self.suppression_rate!r}")

    def _generate(self, space, rng):
        masks, density = np.unique(np.abs(space.samples) > 1e-12, axis=0,
                                   return_counts=True)
        order = np.argsort(-density, kind="stable")
        self.subspaces_, self.subspace_density_ = masks[order], density[order]
        quota = _shares(self.subspace_density_, self.n_detectors)
        budget = _shares(self.subspace_density_, self._budget)
        limit = np.cos(np.deg2rad(self.suppression_angle))
        mature = ([], [], [])
        self.subspace_detectors_ = np.array([
            self._fill(space, rng, mask, n_keep, n_try, mature, limit)
            for mask, n_keep, n_try in zip(self.subspaces_, quota, budget)])
        if not mature[0]:
            # No subspace has room for a detector, as when all samples are
            # equal: use the full space.
            self._fill(space, rng, np.ones(space.n_features, dtype=bool),
                       self.n_detectors, self._budget, mature, limit)
        return (np.reshape(mature[0], (-1, space.n_features)),
                np.asarray(mature[1], dtype=float))

    def _fill(self, space, rng, mask, n_keep, n_try, mature, limit):
        """Generate detectors in one subspace; return how many were kept."""
        centers, radii, toward = mature
        kept = suppressed = 0
        points = space.sample(rng, n_try) * mask
        if not len(points):
            return 0  # A sparse subspace can have no share of the budget.
        distance, index = space.nearest(points)
        size = distance[:, 0] - space.self_radius
        for point, radius, nearest in zip(points, size, index[:, 0]):
            if kept >= n_keep:
                break
            if radius <= 0:
                continue
            if _suppressed(point, centers, radii, toward, limit):
                suppressed += 1
                if kept and suppressed >= self.suppression_rate * kept:
                    break
                continue
            to_self = space.samples[nearest] - point
            centers.append(point)
            radii.append(radius)
            toward.append(to_self / np.linalg.norm(to_self))
            kept += 1
        return kept


def _suppressed(point, centers, radii, toward, limit):
    """Whether a mature detector covers ``point`` on its side towards self."""
    if not centers:
        return False
    gap = point - np.asarray(centers)
    distance = np.linalg.norm(gap, axis=1)
    inside = distance < np.asarray(radii)
    if not inside.any():
        return False
    cosine = np.einsum("ij,ij->i", gap[inside], np.asarray(toward)[inside])
    cosine = cosine / np.maximum(distance[inside], 1e-300)
    # A candidate at the centre itself has no direction and adds nothing.
    return bool(((cosine >= limit) | (distance[inside] <= 0)).any())


def _shares(weights, total):
    """Split ``total`` into whole parts in proportion to ``weights``."""
    exact = total * weights / weights.sum()
    parts = np.floor(exact).astype(int)
    rest = np.argsort(-(exact - parts), kind="stable")
    parts[rest[:total - parts.sum()]] += 1
    return parts
