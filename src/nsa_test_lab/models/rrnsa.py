"""Randomised real-valued negative selection (Monte Carlo + annealing)."""

from __future__ import annotations

import numpy as np

from ..utils.optimize import anneal
from .rnsa import RNSA

__all__ = ["RRNSA"]


class RRNSA(RNSA):
    """Randomised RNSA: estimate how many detectors are needed, then spread.

    Monte Carlo sampling estimates the volume of non-self space, which gives
    the number of fixed-radius detectors needed to cover it. Simulated
    annealing then spreads them to minimise overlap.

    Parameters
    ----------
    n_detectors : int, optional (default=128)
        Upper limit on the estimated number of detectors.
    radius : float or None, optional (default=None)
        Common detector radius; see :class:`RNSA`.
    optimization_iter : int, optional (default=15)
        Annealing sweeps.

    Attributes
    ----------
    nonself_fraction_ : float
        Monte Carlo estimate of the non-self share of the box.
    energy_ : tuple of float
        Overlap energy before and after annealing.

    References
    ----------
    F. Gonzalez, D. Dasgupta and L. F. Nino, "A randomized real-valued
    negative selection algorithm," ICARIS, 2003.
    """

    def __init__(self, contamination=0.1, n_detectors=128, radius=None,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 optimization_iter=15, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         radius=radius, self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter

    def _generate(self, space, rng):
        radius = space.packing_radius(rng, self.n_detectors, self.radius)
        probes = space.sample(rng, 2048)
        self.nonself_fraction_ = float(np.mean(space.clearance(probes) > 0))
        # A sphere of this radius circumscribes a cube of side 2r/sqrt(d).
        sides = np.maximum(space.high - space.low, 1e-12)
        log_count = (np.sum(np.log(sides))
                     + np.log(max(self.nonself_fraction_, 1e-12))
                     - space.n_features * np.log(
                         2 * radius / np.sqrt(space.n_features)))
        target = self.n_detectors
        if log_count < np.log(self.n_detectors):
            target = max(1, int(np.ceil(np.exp(log_count))))
        centers, radii = self._fill(space, rng, np.empty((0, space.n_features)),
                                    radius)
        centers = centers[:target]
        if len(centers) > 1:
            centers, before, after = anneal(space, rng, centers, radius,
                                            self.optimization_iter)
            self.energy_ = (before, after)
        return centers, radii[:target]
