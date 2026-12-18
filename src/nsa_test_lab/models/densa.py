"""NSA with a Gaussian-mixture self region and a dynamic detector count."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from .v_detector import VDetector

__all__ = ["DENSA"]


class DENSA(VDetector):
    """NSA with flexible self boundaries and a dynamic number of detectors.

    A Gaussian mixture models the self region, so its boundary follows the
    shape of the data instead of being a union of equal balls. The region is
    a set of ellipsoids scaled to hold ``1 - boundary_quantile`` of their
    samples. Detectors extend exactly to the nearest ellipsoid or self
    sample. Generation stops when coverage is certified.

    Parameters
    ----------
    n_components : int, optional (default=5)
        Maximum number of mixture components; BIC picks the best count.
    boundary_quantile : float in [0, 1), optional (default=0.05)
        Share of self samples allowed outside their own ellipsoid.

    Attributes
    ----------
    mixture_ : GaussianMixture
        Fitted self model.

    See :class:`VDetector` for the other parameters.

    References
    ----------
    S. Fouladvand, A. Osareh, B. Shadgar, M. Pavone and S. Sharafi, "DENSA:
    An effective negative selection algorithm with flexible boundaries for
    self-space and dynamic number of detectors," Engineering Applications of
    Artificial Intelligence, 2017.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, n_components=5,
                 boundary_quantile=0.05, target_coverage=0.99,
                 confidence=0.95, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         target_coverage=target_coverage,
                         confidence=confidence, random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_components = n_components
        self.boundary_quantile = boundary_quantile

    def _generate(self, space, rng):
        if not 0 <= self.boundary_quantile < 1:
            raise ValueError("boundary_quantile must be in [0, 1)")
        samples = space.samples
        n, d = samples.shape
        limit = min(self.n_components, len(np.unique(samples, axis=0)))
        candidates = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for k in range(1, limit + 1):
                # Full covariances need enough samples per component.
                kind = "full" if n >= 2 * k * (d + 1) else "diag"
                model = GaussianMixture(k, covariance_type=kind,
                                        reg_covar=1e-4, random_state=rng)
                model.fit(samples if n > 1 else np.repeat(samples, 2, 0))
                candidates.append((model.bic(samples), k, model))
        self.mixture_ = min(candidates, key=lambda item: item[:2])[2]
        self._build_ellipsoids(samples)
        return super()._generate(space, rng)

    def _build_ellipsoids(self, samples):
        model = self.mixture_
        owner = model.predict(samples)
        self.ellipsoids_ = []
        for j, mean in enumerate(model.means_):
            covariance = model.covariances_[j]
            if model.covariance_type == "diag":
                covariance = np.diag(covariance)
            values, vectors = np.linalg.eigh(covariance)
            sigma = np.sqrt(np.maximum(values, 1e-12))
            members = samples[owner == j]
            if not len(members):
                continue
            z = (members - mean) @ vectors / sigma
            scale = np.quantile(np.linalg.norm(z, axis=1),
                                1 - self.boundary_quantile)
            axes = np.maximum(scale * sigma, 1e-6)
            self.ellipsoids_.append((mean, vectors, axes))

    def _radii(self, space, centers):
        radii = space.nearest(centers)[0][:, 0]
        for mean, vectors, axes in self.ellipsoids_:
            radii = np.minimum(radii, ellipsoid_distance(
                (centers - mean) @ vectors, axes))
        return radii


def ellipsoid_distance(points, axes, n_iter=60):
    """Distance from each point to an axis-aligned ellipsoid at the origin.

    Returns -1 for points inside. The nearest surface point is
    ``a_i^2 y_i / (t + a_i^2)`` for the root ``t`` of a decreasing scalar
    function, found by bisection.
    """
    out = np.full(len(points), -1.0)
    outside = np.sum((points / axes) ** 2, axis=1) > 1
    y = points[outside]
    if not len(y):
        return out
    squared = axes ** 2
    low = np.zeros(len(y))
    high = np.linalg.norm(y, axis=1) * axes.max()
    for _ in range(n_iter):
        t = (low + high) / 2
        value = np.sum((axes * y / (t[:, None] + squared)) ** 2, axis=1)
        low = np.where(value > 1, t, low)
        high = np.where(value > 1, high, t)
    nearest = squared * y / (low[:, None] + squared)
    out[outside] = np.linalg.norm(y - nearest, axis=1)
    return out
