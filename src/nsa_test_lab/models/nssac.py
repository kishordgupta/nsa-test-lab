"""Negative-selection-based self-adaptive classifier."""

from __future__ import annotations

import numpy as np

from ..utils.space import sphere_margin
from ._online import OnlineMixin
from .v_detector import VDetector

__all__ = ["NSSAC"]


class NSSAC(OnlineMixin, VDetector):
    """Self-adaptive classifier with detectors that move and resize.

    Starts as a V-detector. Feedback through :meth:`partial_fit` then changes
    the detectors themselves: those that match new self samples shrink, or
    move away if nothing is left, and confirmed non-self samples that no
    detector matches get a new detector.

    ``y`` may be passed to :meth:`fit` as well, with 0 for self and 1 for
    known non-self. See :class:`~nsa_test_lab.models.v_detector.VDetector`
    for parameters. Feedback can raise the number of detectors above
    ``n_detectors``.

    Attributes
    ----------
    n_resized_, n_moved_, n_added_ : int
        Detectors changed since :meth:`fit`.

    References
    ----------
    S. N. S. Fakhari and A. M. E. Moghadam, "NSSAC: Negative selection-based
    self adaptive classifier," INISTA, 2011.
    """

    _uses_labels = True

    def _fit_detectors(self, space, rng):
        self.n_resized_ = self.n_moved_ = self.n_added_ = 0
        super()._fit_detectors(space, rng)
        self._add_nonself(space, self.nonself_samples_)

    def _update(self, space, fresh_self, fresh_nonself):
        if len(fresh_self):
            limit = space.clearance(self.detectors_)
            too_big = self.detector_radii_ > limit
            lost = limit <= 0
            self.n_resized_ += int(np.sum(too_big & ~lost))
            self.detector_radii_ = np.minimum(self.detector_radii_, limit)
            for _ in range(10):
                stuck = self.detector_radii_ <= 0
                if not stuck.any():
                    break
                step = 2 * space.self_radius + 1e-6
                moved = space.clip(
                    self.detectors_[stuck] + step
                    * space.away_from_self(self.detectors_[stuck]))
                self.detectors_[stuck] = moved
                self.detector_radii_[stuck] = space.clearance(moved)
            alive = self.detector_radii_ > 0
            self.n_moved_ += int(np.sum(lost & alive))
            if alive.any():
                self.detectors_ = self.detectors_[alive]
                self.detector_radii_ = self.detector_radii_[alive]
        self._add_nonself(space, fresh_nonself)
        self.n_detectors_ = len(self.detectors_)

    def _add_nonself(self, space, samples):
        for sample in samples:
            point = sample[None, :]
            if sphere_margin(point, self.detectors_,
                             self.detector_radii_)[0] > 0:
                continue
            distance = space.nearest(point)[0][0, 0]
            if distance <= 1e-9:
                continue  # Contradicts a self sample; keep self tolerance.
            # Inside a self ball the detector may only fill half the gap.
            radius = max(distance - space.self_radius, distance / 2)
            self.detectors_ = np.vstack([self.detectors_, point])
            self.detector_radii_ = np.r_[self.detector_radii_, radius]
            self.n_added_ += 1
        self.n_detectors_ = len(self.detectors_)
