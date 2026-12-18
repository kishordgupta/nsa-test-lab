"""NSA optimised by particle swarms."""

from __future__ import annotations

import numpy as np

from ._population import PopulationNSA

__all__ = ["NSAPSO"]


class NSAPSO(PopulationNSA):
    """Particle-swarm NSA.

    Every detector is a particle with a velocity, a personal best position
    and the best position among its ring neighbours. The ring topology keeps
    the swarm from collapsing onto a single global best, since a detector set
    needs many good positions.

    Parameters
    ----------
    inertia : float, optional (default=0.7)
        Share of the velocity kept between rounds.
    cognitive, social : float, optional (default=1.4)
        Pull towards the personal and the neighbourhood best.

    Other parameters are ``n_detectors``, ``optimization_iter`` and those of
    :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA`.

    References
    ----------
    I. Idris and A. Selamat, "Improved email spam detection model with
    negative selection algorithm and particle swarm optimization," Applied
    Soft Computing, 2014.
    """

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, inertia=0.7, cognitive=1.4, social=1.4,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         optimization_iter=optimization_iter,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.inertia = inertia
        self.cognitive = cognitive
        self.social = social

    def _start(self, space, rng):
        span = space.high - space.low
        shape = (self.n_detectors, space.n_features)
        self._work.position = None
        self._work.velocity = 0.1 * span * rng.uniform(-1, 1, shape)
        self._work.limit = 0.2 * span

    def _propose(self, space, rng, best, progress):
        # ``best`` holds personal bests: the template only accepts gains.
        if self._work.position is None:
            self._work.position = best.copy()
        gain = np.maximum(space.clearance(best), 0)
        ring = np.arange(len(best))
        neighbours = np.stack([np.roll(ring, 1), ring, np.roll(ring, -1)])
        leader = neighbours[gain[neighbours].argmax(axis=0), ring]
        r1, r2 = rng.uniform(size=(2, *best.shape))
        self._work.velocity = np.clip(
            self.inertia * self._work.velocity
            + self.cognitive * r1 * (best - self._work.position)
            + self.social * r2 * (best[leader] - self._work.position),
            -self._work.limit, self._work.limit)
        self._work.position = space.clip(self._work.position + self._work.velocity)
        return self._work.position.copy()
