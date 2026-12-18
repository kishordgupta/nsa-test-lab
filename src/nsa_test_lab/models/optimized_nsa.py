"""Real-valued NSA optimised by re-heating simulated annealing."""

from __future__ import annotations

import numpy as np

from ..utils.optimize import anneal
from .rnsa import RNSA

__all__ = ["OptimizedNSA"]


class OptimizedNSA(RNSA):
    """Redistribute a fixed number of detectors with re-heating annealing.

    Random tolerant detectors are moved to reduce their overlap while their
    number stays constant. The temperature is raised again several times to
    escape local optima. Finally each radius grows to the largest tolerant
    value.

    Parameters
    ----------
    optimization_iter : int, optional (default=15)
        Annealing sweeps per temperature cycle.
    n_reheats : int, optional (default=2)
        Times the temperature is raised again.

    Attributes
    ----------
    energy_ : tuple of float
        Overlap energy before and after optimisation.

    References
    ----------
    A. Xu et al., "Optimization and application of real-valued negative
    selection algorithm," Procedia Engineering, 2011.
    """

    def __init__(self, contamination=0.1, n_detectors=128, radius=None,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 optimization_iter=15, n_reheats=2, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         radius=radius, self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter
        self.n_reheats = n_reheats

    def _generate(self, space, rng):
        radius = space.packing_radius(rng, self.n_detectors, self.radius)
        centers, radii = self._fill(space, rng,
                                    np.empty((0, space.n_features)), radius)
        if len(centers) > 1:
            centers, before, after = anneal(
                space, rng, centers, radius, self.optimization_iter,
                reheats=self.n_reheats)
            self.energy_ = (before, after)
        return centers, np.maximum(radii, space.clearance(centers))
