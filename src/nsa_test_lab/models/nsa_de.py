"""NSA optimised by differential evolution."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

from ._population import PopulationNSA

__all__ = ["NSADE"]


class NSADE(PopulationNSA):
    """Differential-evolution NSA with a local outlier factor objective.

    Detector positions evolve by DE/rand/1/bin. Their fitness combines the
    local outlier factor with respect to self, which pushes detectors away
    from normal data, with the non-self space they cover alone.

    Parameters
    ----------
    differential_weight : float, optional (default=0.5)
        Scale of the difference vectors.
    crossover_rate : float in [0, 1], optional (default=0.7)
        Chance of taking each coordinate from the mutant.

    Other parameters are ``n_detectors``, ``optimization_iter`` and those of
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    References
    ----------
    I. Idris, A. Selamat and S. Omatu, "Hybrid email spam detection model
    with negative selection algorithm and differential evolution,"
    Engineering Applications of Artificial Intelligence, 2014.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, differential_weight=0.5,
                 crossover_rate=0.7, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         optimization_iter=optimization_iter,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.differential_weight = differential_weight
        self.crossover_rate = crossover_rate

    def _start(self, space, rng):
        n = len(space.samples)
        self._work.lof = None
        if n > 2:
            # Jitter keeps duplicate rows from giving infinite densities.
            jitter = rng.normal(scale=1e-6, size=space.samples.shape)
            self._work.lof = LocalOutlierFactor(
                n_neighbors=min(20, n - 1), novelty=True).fit(
                    space.samples + jitter)
            self._work.cap = np.quantile(self._factor(self._work.probes), 0.5) \
                if len(self._work.probes) else 1.0

    def _factor(self, points):
        return -self._work.lof.score_samples(points)

    def _propose(self, space, rng, population, progress):
        n, d = population.shape
        a, b, c = (population[rng.randint(n, size=n)] for _ in range(3))
        mutant = a + self.differential_weight * (b - c)
        cross = rng.uniform(size=(n, d)) < self.crossover_rate
        cross[np.arange(n), rng.randint(d, size=n)] = True
        return np.where(cross, mutant, population)

    def _fitness(self, space, parents, children):
        parent, child = super()._fitness(space, parents, children)
        if self._work.lof is None:
            return parent, child
        scale = 0.1 / self._work.cap / len(parents)
        # Capped: beyond the typical factor, distance alone gains nothing.
        return (parent + scale * np.minimum(self._factor(parents), self._work.cap),
                child + scale * np.minimum(self._factor(children), self._work.cap))
