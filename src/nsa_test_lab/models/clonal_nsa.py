"""NSA optimised by clonal selection."""

from __future__ import annotations

import numpy as np

from ..utils.optimize import compete
from ._population import PopulationNSA

__all__ = ["ClonalNSA"]


class ClonalNSA(PopulationNSA):
    """Clonal-optimisation NSA.

    Detectors are ranked by affinity, the non-self space they cover alone.
    Good detectors are cloned with small mutations and poor ones with large
    mutations. The best clone competes with its parent, and the worst
    detectors are replaced by new random ones (receptor editing).

    Parameters
    ----------
    n_clones : int, optional (default=5)
        Clones per detector and round.
    replace_fraction : float in [0, 1), optional (default=0.1)
        Share of detectors challenged by random newcomers each round.

    Other parameters are ``n_detectors``, ``optimization_iter`` and those of
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    References
    ----------
    X. Z. Gao, S. J. Ovaska, X. Wang and M.-Y. Chow, "Clonal optimization of
    negative selection algorithm with applications in motor fault detection,"
    IEEE SMC, 2006.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, n_clones=5, replace_fraction=0.1,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         optimization_iter=optimization_iter,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_clones = n_clones
        self.replace_fraction = replace_fraction

    def _propose(self, space, rng, population, progress):
        affinity, _ = compete(space, self._work.probes, population, population)
        rank = np.empty(len(population))
        rank[np.argsort(-affinity)] = np.linspace(0, 1, len(population))
        scale = (0.02 + 0.2 * rank)[:, None] * (space.high - space.low)
        best, best_fit = population.copy(), np.full(len(population), -np.inf)
        for _ in range(self.n_clones):
            clone = space.clip(
                population + scale * rng.normal(size=population.shape))
            _, fit = compete(space, self._work.probes, population, clone)
            better = fit > best_fit
            best[better], best_fit[better] = clone[better], fit[better]
        worst = rank > 1 - self.replace_fraction
        best[worst] = space.sample(rng, int(worst.sum()))
        return best
