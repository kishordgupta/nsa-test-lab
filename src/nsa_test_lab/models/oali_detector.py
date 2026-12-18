"""Interface detector with online adaptive learning."""

from __future__ import annotations

import numpy as np

from ..utils.space import greedy_cover, sphere_margin
from ._online import OnlineMixin
from .base_nsa import BaseNSA

__all__ = ["OALIDetector"]


class OALIDetector(OnlineMixin, BaseNSA):
    """Interface detector (I-detector) with online adaptive learning.

    Instead of filling non-self space, the model keeps the interface between
    self and non-self: a compact set of self balls whose outer surface
    separates the two. This leaves no holes. :meth:`partial_fit` adds a ball
    only for new self samples outside the interface, and drops balls refuted
    by confirmed non-self samples.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    self_radius : float or None, optional (default=None)
        Radius around each self sample in scaled space; ``None`` estimates
        it from the data.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Accepted for a uniform interface; the result is deterministic.
    resolution : float in (0, 1], optional (default=0.5)
        Spacing of the kept balls relative to the self radius. Lower values
        keep more balls and follow the data more closely.

    Attributes
    ----------
    detectors_ : ndarray
        Centers of the interface balls.
    detector_radii_ : ndarray
        Their radii.

    Notes
    -----
    The decision is a thresholded distance to a condensed self set, so it is
    close to a nearest-neighbour detector.

    References
    ----------
    D. Li, S. Liu and H. Zhang, "A negative selection algorithm with online
    adaptive learning under small samples for anomaly detection,"
    Neurocomputing, 2015.
    """

    _uses_labels = True

    def __init__(self, contamination=0.1, self_radius=None,
                 sampling_margin=0.5, resolution=0.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.resolution = resolution

    def _fit_detectors(self, space, rng):
        self.detectors_ = np.empty((0, space.n_features))
        self.detector_radii_ = np.empty(0)
        self._update(space, space.samples, self.nonself_samples_)

    def _update(self, space, fresh_self, fresh_nonself):
        if len(fresh_self):
            spacing = self.resolution * space.self_radius
            known = sphere_margin(fresh_self, self.detectors_,
                                  np.full(len(self.detectors_), spacing))
            fresh_self = fresh_self[known < 0]
        if len(fresh_self):
            fresh_self = fresh_self[greedy_cover(fresh_self, spacing)]
            self.detectors_ = np.vstack([self.detectors_, fresh_self])
            self.detector_radii_ = np.r_[
                self.detector_radii_,
                np.full(len(fresh_self), space.self_radius)]
        if len(self.nonself_samples_):
            # Shrink balls that contain confirmed non-self samples.
            limit = np.array([
                np.linalg.norm(self.nonself_samples_ - c, axis=1).min()
                for c in self.detectors_])
            self.detector_radii_ = np.minimum(
                self.detector_radii_, 0.99 * limit)
        self.n_detectors_ = len(self.detectors_)

    def _score(self, Z):
        return -sphere_margin(Z, self.detectors_, self.detector_radii_)
