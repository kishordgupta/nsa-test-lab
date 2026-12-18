"""V-detector: variable-radius detectors with a coverage stopping rule."""

from __future__ import annotations

import numpy as np
from scipy.stats import beta

from ..utils.space import select_uncovered, sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["VDetector"]


class VDetector(BaseSphereNSA):
    """Variable-radius NSA that stops at a statistically tested coverage.

    Each detector takes the largest radius that avoids every self ball, and
    candidates inside existing detectors are skipped. Generation stops at
    ``n_detectors`` or once fresh random probes show, with the requested
    confidence, that ``target_coverage`` of non-self space is covered.

    Parameters
    ----------
    target_coverage : float in (0, 1], optional (default=0.99)
        Covered share of non-self space at which generation stops. 1.0 never
        stops early.
    confidence : float in (0, 1), optional (default=0.95)
        Simultaneous confidence of the coverage tests.

    Attributes
    ----------
    coverage_reached_ : bool
        Whether the coverage target was certified.
    coverage_lower_bound_ : float
        Lower confidence bound from the last completed test.

    Other parameters are described in
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    Notes
    -----
    The published test is replaced by an exact binomial bound that spends its
    error budget across rounds, because repeated uncorrected tests overstate
    coverage.

    References
    ----------
    Z. Ji and D. Dasgupta, "Real-valued negative selection algorithm with
    variable-sized detectors," GECCO, 2004.

    Z. Ji and D. Dasgupta, "V-detector: An efficient negative selection
    algorithm with 'probably adequate' detector coverage," Information
    Sciences, 2009.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 target_coverage=0.99, confidence=0.95, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.target_coverage = target_coverage
        self.confidence = confidence

    def _check_params(self):
        super()._check_params()
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be in (0, 1), got: "
                             f"{self.confidence!r}")

    def _radii(self, space, centers):
        return space.clearance(centers)

    def _generate(self, space, rng):
        centers = np.empty((0, space.n_features))
        radii = np.empty(0)
        self.coverage_reached_, self.coverage_lower_bound_ = False, 0.0
        batch, spent, rounds = 512, 0, 0
        while spent < self._budget and len(centers) < self.n_detectors:
            points = space.sample(rng, min(batch, self._budget - spent))
            spent += len(points)
            size = self._radii(space, points)
            points, size = points[size > 0], size[size > 0]
            if not len(points):
                continue
            # Detectors are frozen while tested, so the probes are unbiased.
            covered = sphere_margin(points, centers, radii) >= 0
            rounds += 1
            hits, total = int(covered.sum()), len(points)
            alpha = (1 - self.confidence) / (rounds * (rounds + 1))
            self.coverage_lower_bound_ = float(
                beta.ppf(alpha, hits, total - hits + 1)) if hits else 0.0
            if (self.target_coverage < 1
                    and self.coverage_lower_bound_ >= self.target_coverage):
                self.coverage_reached_ = True
                break
            keep = select_uncovered(points, size,
                                    self.n_detectors - len(centers),
                                    mature=(centers, radii))
            centers = np.vstack([centers, points[keep]])
            radii = np.r_[radii, size[keep]]
        return centers, radii
