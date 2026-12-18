"""Hybrid NSA trained on both self and known non-self samples."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from ..utils.space import greedy_cover, sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["HNSAIDSA"]


class HNSAIDSA(BaseSphereNSA):
    """Hybrid NSA with normal and abnormal detectors (semi-supervised).

    Normal detectors cover the self region. Abnormal detectors come from two
    sources: clusters of known attacks, when labels are given, and ordinary
    negative selection for attacks not seen before. A sample takes the side
    whose detectors match it more strongly.

    Pass ``y`` to :meth:`fit` with 0 for self and 1 for known non-self.
    Without ``y`` every row is treated as self.

    Parameters
    ----------
    n_clusters : int, optional (default=12)
        Maximum number of detectors built from known non-self samples.

    Attributes
    ----------
    self_detectors_, self_detector_radius_
        Centers and common radius of the normal detectors.
    n_known_detectors_ : int
        Detectors built from labelled non-self. They come first in
        ``detectors_``.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    R. Chikh and S. Chikhi, "A new negative selection algorithm for
    adaptive network intrusion detection system," International Journal of
    Information Security and Privacy, 2014.
    """

    _uses_labels = True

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

    def _known_detectors(self, space, rng):
        """Balls around clusters of known non-self that tolerate self."""
        known = self.nonself_samples_
        known = known[space.clearance(known) > 0] if len(known) else known
        if not len(known):
            return np.empty((0, space.n_features)), np.empty(0)
        count = min(self.n_clusters, self.n_detectors,
                    len(np.unique(known, axis=0)))
        model = KMeans(count, n_init=5, random_state=rng).fit(known)
        centers, radii = [], []
        for label, center in enumerate(model.cluster_centers_):
            members = known[model.labels_ == label]
            spread = np.linalg.norm(members - center, axis=1).max()
            limit = space.clearance(center[None, :])[0]
            if limit <= 0:
                # The cluster straddles self; fall back to one of its members.
                center = members[space.clearance(members).argmax()]
                limit = space.clearance(center[None, :])[0]
            centers.append(center)
            radii.append(min(limit, max(spread, space.self_radius)))
        return np.asarray(centers), np.asarray(radii)

    def _unknown_detectors(self, space, rng, limit):
        points = space.sample(rng, self._budget)
        centers, radii = self._mature(space, points)
        return centers[:limit], radii[:limit]

    def _generate(self, space, rng):
        self._train_self_detectors(space)
        known, known_radii = self._known_detectors(space, rng)
        self.n_known_detectors_ = len(known)
        centers, radii = self._unknown_detectors(
            space, rng, self.n_detectors - len(known))
        return np.vstack([known, centers]), np.r_[known_radii, radii]

    def _train_self_detectors(self, space):
        self.self_detector_radius_ = 1.5 * space.self_radius
        self.self_detectors_ = space.samples[
            greedy_cover(space.samples, self.self_detector_radius_)]

    def _score(self, Z):
        normal = sphere_margin(
            Z, self.self_detectors_,
            np.full(len(self.self_detectors_), self.self_detector_radius_))
        return super()._score(Z) - normal
