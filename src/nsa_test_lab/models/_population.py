"""Shared loop for detectors found by population-based optimisation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from ..utils.optimize import compete
from .base_nsa import BaseSphereNSA

__all__ = ["PopulationNSA"]


class PopulationNSA(BaseSphereNSA):
    """Template: optimise detector positions, then mature them.

    Subclasses implement :meth:`_propose`, which returns one new position per
    detector. A proposal replaces its parent only if it covers more non-self
    space that the rest of the population leaves open.

    Parameters
    ----------
    optimization_iter : int, optional (default=15)
        Optimisation rounds.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter

    def _start(self, space, rng):
        """Store optimiser state on ``self._work``; called once per fit."""

    def _propose(self, space, rng, population, progress):
        raise NotImplementedError

    def _fitness(self, space, parents, children):
        return compete(space, self._work.probes, parents, children)

    def _generate(self, space, rng):
        population = space.sample(rng, self.n_detectors)
        self._work = SimpleNamespace(
            probes=space.nonself_probes(rng, 1024))
        self._start(space, rng)
        try:
            for iteration in range(self.optimization_iter):
                progress = iteration / self.optimization_iter
                children = space.clip(
                    self._propose(space, rng, population, progress))
                parent, child = self._fitness(space, population, children)
                better = child > parent
                population[better] = children[better]
        finally:
            del self._work
        # Optimised detectors come first. Random candidates then fill the
        # gaps along the self boundary that large detectors cannot reach.
        points = np.vstack([population, space.sample(rng, self._budget)])
        return self._mature(space, points)
