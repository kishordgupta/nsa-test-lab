"""NSA driven by adaptive immunoregulation."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ..utils.space import (
    select_uncovered,
    sphere_margin,
    unit_vectors,
    variable_clearance,
)
from .base_nsa import BaseSphereNSA

__all__ = ["AINSA"]


class AINSA(BaseSphereNSA):
    """Adaptive-immunoregulation NSA.

    Known non-self samples (antigens) regulate both the self radius and the
    detectors (antibodies). Pass them to :meth:`fit` through ``y``, with 0
    for self and 1 for non-self.

    Self radius regulation: a tenth of the self samples and of the antigens
    is held out. The radius starts at the smallest distance between the
    other self samples and the other antigens. It is raised or lowered in
    steps until the self balls cover at least ``self_rate`` of the held-out
    self samples and leave at least ``nonself_rate`` of the held-out
    antigens uncovered.

    Antibody regulation: of the random candidates, the ``population_size``
    closest to self start as antibodies. In every round each antibody is
    cloned, more often the closer it is to self. A clone mutates with a
    probability that grows with the number of antigens its parent
    recognises. Antibodies that react to self or lie inside another
    antibody are removed, and at most the ``n_detectors`` largest are kept.
    The rounds end at ``target_coverage`` of non-self space or after
    ``optimization_iter`` rounds.

    Parameters
    ----------
    population_size : int, optional (default=16)
        Number of initial antibodies.
    n_clones : int, optional (default=5)
        Clones of the antibody closest to self. The farthest gets one.
    optimization_iter : int, optional (default=100)
        Maximum number of regulation rounds.
    target_coverage : float in (0, 1], optional (default=0.99)
        Estimated share of non-self space at which regulation stops.
    self_rate : float in (0, 1], optional (default=0.9)
        Share of held-out self samples that the self region must cover.
    nonself_rate : float in (0, 1], optional (default=0.9)
        Share of held-out antigens that the self region must leave out.

    Attributes
    ----------
    coverage_history_ : list of float
        Estimated coverage of non-self space before each round.
    self_radius_regulated_ : bool
        Whether the self radius was set by regulation.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    Notes
    -----
    Without antigens the method cannot regulate the self radius, which is
    then set as in the other detectors, and every clone mutates with
    probability one half. The radius is also left alone when ``self_radius``
    is given or when there are fewer than two self samples or antigens to
    hold out.

    The paper forms the self region for the regulation from a tenth of the
    self samples. Here it is formed from all self samples that are not held
    out, because the regulated radius is then used with all of them.

    The paper does not fix the mutation. Here a mutated clone moves away
    from its parent in a random direction, by one to two times the parent's
    distance to self, so it lands outside the parent. The probability is
    ``(1 + k) / (2 + k)`` for a parent that recognises ``k`` antigens.

    References
    ----------
    H. Deng and T. Yang, "A negative selection algorithm based on adaptive
    immunoregulation," ICCIA, 2020.
    """

    _uses_labels = True

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, population_size=16,
                 n_clones=5, optimization_iter=100, target_coverage=0.99,
                 self_rate=0.9, nonself_rate=0.9, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.population_size = population_size
        self.n_clones = n_clones
        self.optimization_iter = optimization_iter
        self.target_coverage = target_coverage
        self.self_rate = self_rate
        self.nonself_rate = nonself_rate

    def _generate(self, space, rng):
        antigens = self.nonself_samples_
        # Drawn in every fit, so that the folds replay the same candidates.
        seed = rng.randint(2 ** 31 - 1)
        if self.self_radius is None and not space.regulated:
            radius = self._regulate(space.samples, antigens,
                                    np.random.RandomState(seed))
            if radius is not None:
                space.self_radius, space.regulated = radius, True
        self.self_radius_regulated_ = space.regulated

        pool = space.sample(rng, self._budget)
        size = space.clearance(pool)
        pool, size = pool[size > 0], size[size > 0]
        closest = np.argsort(size, kind="stable")[:self.population_size]
        centers, radii = self._mature(space, pool[closest], size[closest])
        probes = space.nonself_probes(rng, 1024)
        self.coverage_history_ = []
        for _ in range(self.optimization_iter):
            if not len(centers) or not len(probes):
                break
            covered = float(np.mean(
                sphere_margin(probes, centers, radii) >= 0))
            self.coverage_history_.append(covered)
            if covered >= self.target_coverage:
                break
            rank = np.argsort(np.argsort(radii, kind="stable"))
            clones = np.ceil(
                self.n_clones * (1 - rank / len(radii))).astype(int)
            recognised = (cdist(antigens, centers) <= radii).sum(axis=0)
            chance = (1 + recognised) / (2 + recognised)
            parent = np.repeat(np.arange(len(centers)), clones)
            parent = parent[rng.uniform(size=len(parent)) < chance[parent]]
            step = (radii[parent] + space.self_radius) * rng.uniform(
                1, 2, size=len(parent))
            mutants = space.clip(centers[parent] + step[:, None]
                                 * unit_vectors(rng, (len(parent),
                                                      space.n_features)))
            points = np.vstack([centers, mutants])
            sizes = np.r_[radii, space.clearance(mutants)]
            # Largest first, so that an antibody inside another is removed.
            order = np.argsort(-sizes, kind="stable")
            order = order[select_uncovered(points[order], sizes[order],
                                           self.n_detectors)]
            centers, radii = points[order], sizes[order]
        return centers, radii

    def _regulate(self, samples, antigens, rng):
        """Search the self radius on held-out self samples and antigens."""
        n_self = max(len(samples) // 10, 1)
        n_anti = max(len(antigens) // 10, 1)
        if len(samples) < 2 * n_self or len(antigens) < 2 * n_anti:
            return None
        order = rng.permutation(len(samples))
        held_self, region = samples[order[:n_self]], samples[order[n_self:]]
        order = rng.permutation(len(antigens))
        held_anti, known = antigens[order[:n_anti]], antigens[order[n_anti:]]
        to_self = variable_clearance(held_self, region, 0.0)
        to_anti = variable_clearance(held_anti, region, 0.0)
        radius = float(variable_clearance(known, region, 0.0).min())
        step, last = radius / 10, 0
        for _ in range(100):
            covers = np.mean(to_self <= radius) >= self.self_rate
            leaves_out = np.mean(to_anti > radius) >= self.nonself_rate
            if covers == leaves_out or step <= 1e-12:
                break  # Both rates are met, or they cannot be met together.
            move = 1 if leaves_out else -1
            if move == -last:
                step /= 2
            radius, last = radius + move * step, move
        return radius if radius > 1e-12 else None
