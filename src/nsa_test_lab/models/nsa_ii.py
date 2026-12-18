"""NSA-II: static self and non-self detectors."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseSphereNSA
from .hnsa_idsa import HNSAIDSA

__all__ = ["NSAII"]


class NSAII(HNSAIDSA):
    """Semi-supervised NSA with equal-radius self and non-self detectors.

    Differs from :class:`HNSAIDSA` in using one static radius for every
    non-self detector, random generation instead of clustering, and a vote:
    the score is how strongly detectors of each kind respond on average,
    not only the single best match.

    Pass ``y`` to :meth:`fit` with 0 for self and 1 for known non-self.

    Parameters
    ----------
    radius : float or None, optional (default=None)
        Common non-self detector radius; ``None`` as in
        :class:`~nsa_test_lab.models.rnsa.RNSA`.

    Notes
    -----
    The review below lists NSA-II as using self and non-self detectors of
    static size with random generation, and gives no primary reference. This
    class follows that description; the voting rule is our choice.

    References
    ----------
    K. D. Gupta and D. Dasgupta, "Negative selection algorithm research and
    applications in the last decade: A review," IEEE Transactions on
    Artificial Intelligence, 2022.
    """

    _votes = 3

    def __init__(self, contamination=0.1, n_detectors=128, radius=None,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        # Skips HNSAIDSA.__init__: this variant has no ``n_clusters``.
        BaseSphereNSA.__init__(self, contamination=contamination,
                               n_detectors=n_detectors,
                               self_radius=self_radius,
                               max_candidates=max_candidates,
                               sampling_margin=sampling_margin,
                               random_state=random_state,
                               calibration_folds=calibration_folds)
        self.radius = radius

    def _generate(self, space, rng):
        radius = space.packing_radius(rng, self.n_detectors, self.radius)
        self._train_self_detectors(space)
        known = self.nonself_samples_
        if len(known):
            known = known[space.clearance(known) >= radius]
            known = known[rng.permutation(len(known))][
                :self.n_detectors // 2]
        self.n_known_detectors_ = len(known)
        points = space.sample(rng, self._budget)
        points = points[space.clearance(points) >= radius]
        centers = np.vstack([known, points])[:self.n_detectors]
        return centers, np.full(len(centers), radius)

    def _score(self, Z):
        def response(centers, radius):
            k = min(self._votes, len(centers))
            margin = np.empty(len(Z))
            for start in range(0, len(Z), 4096):
                gap = cdist(Z[start:start + 4096], centers)
                nearest = np.partition(gap, k - 1, axis=1)[:, :k]
                margin[start:start + 4096] = radius - nearest.mean(axis=1)
            return margin

        return (response(self.detectors_, self.detector_radii_[0])
                - response(self.self_detectors_, self.self_detector_radius_))
