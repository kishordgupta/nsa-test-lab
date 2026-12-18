"""NSA with further training (self detectors)."""

from __future__ import annotations

import numpy as np

from ..utils.space import greedy_cover, sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["FtNSA"]


class FtNSA(BaseSphereNSA):
    """NSA with a further training stage that covers the self region.

    Initial training covers non-self space with variable-radius detectors.
    Further training replaces the self samples with a smaller set of self
    detectors. A sample is assigned to whichever kind of detector matches it
    more strongly, so holes between detectors no longer default to normal and
    the self samples are not needed at test time.

    Parameters
    ----------
    self_detector_scale : float, optional (default=1.5)
        Radius of the self detectors as a multiple of the self radius.

    Attributes
    ----------
    self_detectors_ : ndarray
        Centers of the self detectors.
    self_detector_radius_ : float
        Their common radius.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    M. Gong, J. Zhang, J. Ma and L. Jiao, "An efficient negative selection
    algorithm with further training for anomaly detection," Knowledge-Based
    Systems, 2012.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 self_detector_scale=1.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.self_detector_scale = self_detector_scale

    def _generate(self, space, rng):
        radius = self.self_detector_scale * space.self_radius
        self.self_detectors_ = space.samples[
            greedy_cover(space.samples, radius)]
        self.self_detector_radius_ = radius
        return self._mature(space, space.sample(rng, self._budget))

    def _score(self, Z):
        self_match = sphere_margin(
            Z, self.self_detectors_,
            np.full(len(self.self_detectors_), self.self_detector_radius_))
        return super()._score(Z) - self_match
