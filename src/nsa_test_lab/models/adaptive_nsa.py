"""Self-adaptive NSA: self radii and detectors that follow feedback."""

from __future__ import annotations

import numpy as np

from ..utils.space import select_uncovered, sphere_margin, variable_clearance
from ._online import OnlineMixin
from .base_nsa import BaseSphereNSA

__all__ = ["ANSA"]


class ANSA(OnlineMixin, BaseSphereNSA):
    """Self-adaptive NSA: the self set and the detectors change over time.

    The first self set is assumed to be incomplete. Every self sample has
    its own radius, and both the radii and the detectors follow the samples
    that are confirmed later through :meth:`partial_fit`:

    - A self sample learned after :meth:`fit` gets the radius
      ``self_growth * self_radius``.
    - A confirmed non-self sample inside the radius of a self sample divides
      that radius by ``self_shrink``.
    - A confirmed non-self sample that no detector recognises becomes a new
      detector centred on it.
    - A detector that reaches into the ball of a self sample is shrunk, and
      a detector whose centre lies inside one is removed.

    The radius of a new detector is its distance to the nearest self ball.
    ``y`` may be passed to :meth:`fit` as well, with 0 for self and 1 for
    confirmed non-self.

    Parameters
    ----------
    self_growth : float, optional (default=1.5)
        Radius of a self sample learned after :meth:`fit`, relative to the
        initial self radius. At least 1.
    self_shrink : float, optional (default=2.0)
        Divisor applied to the radius of a self sample that contains a
        confirmed non-self sample. Greater than 1.

    Attributes
    ----------
    self_radii_ : ndarray of shape (n_self_samples,)
        Radius of every self sample in ``space_.samples``.
    n_added_, n_resized_, n_removed_ : int
        Detectors added, shrunk and removed since :meth:`fit`.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.
    Feedback can raise the number of detectors above ``n_detectors``.

    Notes
    -----
    The method adapts over time. After :meth:`fit` alone, without confirmed
    non-self samples, its detectors are those of a variable-radius NSA
    without a coverage test.

    The paper divides a self radius once for each confirmed non-self sample.
    Here the division is repeated until the sample is outside the ball, so
    that it can be recognised afterwards.

    References
    ----------
    J. Zeng et al., "A self-adaptive negative selection algorithm used for
    anomaly detection," Progress in Natural Science, vol. 19, 2009.
    """

    _uses_labels = True

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, self_growth=1.5,
                 self_shrink=2.0, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.self_growth = self_growth
        self.self_shrink = self_shrink

    def _check_params(self):
        super()._check_params()
        if not self.self_growth >= 1:
            raise ValueError("self_growth must be at least 1, got: "
                             f"{self.self_growth!r}")
        if not self.self_shrink > 1:
            raise ValueError("self_shrink must be greater than 1, got: "
                             f"{self.self_shrink!r}")

    def _fit_detectors(self, space, rng):
        self.n_added_ = self.n_resized_ = self.n_removed_ = 0
        self.self_radii_ = np.full(len(space.samples), space.self_radius)
        self._shrink_self(space, self.nonself_samples_)
        points = space.sample(rng, self._budget)
        radii = self._clearance(space, points)
        keep = select_uncovered(points, radii, self.n_detectors)
        self._set_detectors(points[keep], radii[keep])
        self._add_detectors(space, self.nonself_samples_)

    def _update(self, space, fresh_self, fresh_nonself):
        self.self_radii_ = np.r_[self.self_radii_, np.full(
            len(fresh_self), self.self_growth * space.self_radius)]
        self._shrink_self(space, fresh_nonself)
        limit = self._clearance(space, self.detectors_)
        alive = limit > 0
        self.n_removed_ += int(np.sum(~alive))
        self.n_resized_ += int(np.sum(alive & (limit < self.detector_radii_)))
        self.detectors_ = self.detectors_[alive]
        self.detector_radii_ = np.minimum(self.detector_radii_, limit)[alive]
        self._add_detectors(space, fresh_nonself)

    def _clearance(self, space, points):
        return variable_clearance(points, space.samples, self.self_radii_)

    def _shrink_self(self, space, nonself):
        """Divide the radius of self samples that hold confirmed non-self."""
        for point in nonself:
            distance = np.linalg.norm(space.samples - point, axis=1)
            # A non-self sample equal to a self sample cannot be separated.
            inside = (distance < self.self_radii_) & (distance > 1e-12)
            steps = np.ceil(np.log(self.self_radii_[inside] / distance[inside])
                            / np.log(self.self_shrink))
            self.self_radii_[inside] /= self.self_shrink ** steps

    def _add_detectors(self, space, nonself):
        """Centre a new detector on every unrecognised non-self sample."""
        for point in nonself:
            point = point[None, :]
            if sphere_margin(point, self.detectors_,
                             self.detector_radii_)[0] > 0:
                continue
            radius = self._clearance(space, point)[0]
            if radius <= 0:
                continue
            self.detectors_ = np.vstack([self.detectors_, point])
            self.detector_radii_ = np.r_[self.detector_radii_, radius]
            self.n_added_ += 1
        self.n_detectors_ = len(self.detectors_)

    def _score(self, Z):
        if not len(self.detectors_):
            # Every detector was removed, so nothing is recognised.
            return -1.0 - np.maximum(self._clearance(self.space_, Z), 0)
        return super()._score(Z)
