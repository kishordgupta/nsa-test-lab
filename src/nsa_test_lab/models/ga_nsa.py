"""NSA optimised by a genetic algorithm."""

from __future__ import annotations

import numpy as np

from ..utils.optimize import coverage_credit
from ._population import PopulationNSA

__all__ = ["GANSA"]


class GANSA(PopulationNSA):
    """Genetic-algorithm NSA.

    Detectors are real-coded chromosomes. Parents win binary tournaments on
    the non-self space they cover, children come from blend crossover and
    Gaussian mutation, and each child competes with the detector it replaces.

    Parameters
    ----------
    crossover_rate : float in [0, 1], optional (default=0.8)
        Chance of crossover; otherwise the detector is only mutated.
    mutation_scale : float, optional (default=0.1)
        Initial mutation size relative to the box. It decays to zero.

    Other parameters are ``n_detectors``, ``optimization_iter`` and those of
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    References
    ----------
    X. Z. Gao, S. J. Ovaska and X. Wang, "Genetic algorithms-based detector
    generation in negative selection algorithm," IEEE SMCals, 2006.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, crossover_rate=0.8, mutation_scale=0.1,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         optimization_iter=optimization_iter,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.crossover_rate = crossover_rate
        self.mutation_scale = mutation_scale

    def _propose(self, space, rng, population, progress):
        n = len(population)
        radii = space.clearance(population)
        fitness = np.where(radii > 0, coverage_credit(
            space, self._work.probes, population, radii), -1.0) \
            if len(self._work.probes) else radii
        pairs = rng.randint(n, size=(2, n, 2))
        winners = np.take_along_axis(
            pairs, fitness[pairs].argmax(axis=2)[..., None], axis=2)[..., 0]
        first, second = population[winners[0]], population[winners[1]]
        blend = rng.uniform(-0.5, 1.5, size=population.shape)
        crossed = first + blend * (second - first)
        use = rng.uniform(size=(n, 1)) < self.crossover_rate
        children = np.where(use, crossed, population)
        scale = self.mutation_scale * (1 - progress) * (
            space.high - space.low)
        return children + rng.normal(size=children.shape) * scale
