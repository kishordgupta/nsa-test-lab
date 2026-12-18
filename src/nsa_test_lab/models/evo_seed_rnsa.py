"""Fixed-radius NSA whose random seeds are evolved."""

from __future__ import annotations

import numpy as np

from ..utils.space import sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["EvoSeedRNSA"]


class EvoSeedRNSA(BaseSphereNSA):
    """Evolve the random seeds that generate the detector set.

    A chromosome is a list of seeds, and each seed deterministically expands
    into one group of random detectors. A genetic algorithm searches for the
    seeds whose detectors cover the most non-self space. Searching over a few
    integers avoids evolving every detector coordinate.

    Parameters
    ----------
    radius : float or None, optional (default=None)
        Common detector radius; ``None`` as in
        :class:`~nsa_test_lab.models.rnsa.RNSA`.
    optimization_iter : int, optional (default=15)
        Generations.
    population_size : int, optional (default=10)
        Chromosomes per generation.
    n_groups : int, optional (default=4)
        Seeds per chromosome.

    Attributes
    ----------
    seeds_ : ndarray of shape (n_groups,)
        Best chromosome.
    fitness_history_ : list of float
        Best coverage per generation. It never decreases.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    J. Zhang and W. Luo, "EvoSeedRNSAII: An improved evolutionary algorithm for
    generating detectors in the real-valued negative selection algorithms,"
    Applied Soft Computing, 2014.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, radius=None, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, population_size=10,
                 n_groups=4, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.radius = radius
        self.optimization_iter = optimization_iter
        self.population_size = population_size
        self.n_groups = n_groups

    def _express(self, space, seeds, radius):
        """Expand seeds into tolerant detector centers."""
        groups = min(self.n_groups, self.n_detectors)
        sizes = np.full(groups, self.n_detectors // groups)
        sizes[:self.n_detectors % groups] += 1
        pool = max(64, self._budget // groups)
        parts = []
        for seed, size in zip(seeds, sizes):
            points = space.sample(np.random.RandomState(seed), pool)
            parts.append(points[space.clearance(points) >= radius][:size])
        return np.vstack(parts)

    def _generate(self, space, rng):
        radius = space.packing_radius(rng, self.n_detectors, self.radius)
        probes = space.nonself_probes(rng, 1024)

        def fitness(seeds):
            centers = self._express(space, seeds, radius)
            if not len(centers) or not len(probes):
                return -np.inf
            margin = sphere_margin(probes, centers,
                                   np.full(len(centers), radius))
            # The mean margin separates sets that cover no probe at all.
            return float(np.mean(margin >= 0) + 1e-3 * np.mean(margin))

        top = 2 ** 31 - 1
        population = rng.randint(top, size=(self.population_size,
                                            min(self.n_groups,
                                                self.n_detectors)))
        scores = np.array([fitness(c) for c in population])
        self.fitness_history_ = [float(scores.max())]
        for _ in range(self.optimization_iter):
            children = []
            for _ in range(self.population_size):
                pair = [max(rng.randint(len(population), size=2),
                            key=lambda i: scores[i]) for _ in range(2)]
                mask = rng.uniform(size=population.shape[1]) < 0.5
                child = np.where(mask, *population[pair])
                mutate = rng.uniform(size=len(child)) < 1.0 / len(child)
                child[mutate] = rng.randint(top, size=mutate.sum())
                children.append(child)
            children = np.asarray(children)
            merged = np.vstack([population, children])
            merged_scores = np.r_[scores, [fitness(c) for c in children]]
            best = np.argsort(-merged_scores, kind="stable")[
                :self.population_size]
            population, scores = merged[best], merged_scores[best]
            self.fitness_history_.append(float(scores[0]))
        self.seeds_ = population[0]
        centers = self._express(space, self.seeds_, radius)
        return centers, np.full(len(centers), radius)
