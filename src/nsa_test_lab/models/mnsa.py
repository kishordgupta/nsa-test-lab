"""Multiple negative selection with co-stimulation."""

from __future__ import annotations

import numpy as np

from ..utils.space import SelfSpace, sphere_margin
from .base_nsa import BaseSphereNSA

__all__ = ["MNSA"]


class MNSA(BaseSphereNSA):
    """Multiple NSA: an alarm needs a second signal.

    Several detector populations are matured independently on random parts of
    the self set. As in immune co-stimulation, a match by one population is
    not enough: the score is the margin that at least a ``costimulation``
    share of the populations agrees on, which lowers false alarms.

    Parameters
    ----------
    n_estimators : int, optional (default=5)
        Number of populations.
    costimulation : float in (0, 1], optional (default=0.5)
        Share of populations that must agree.
    subsample : float in (0, 1], optional (default=0.7)
        Share of self samples given to each population.

    Attributes
    ----------
    populations_ : list of (centers, radii)
        Detectors of every population.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    M. E. Pamukov and V. K. Poulkov, "Multiple negative selection algorithm:
    Improving detection error rates in IoT intrusion detection systems,"
    IDAACS, 2017.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_estimators=5,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 costimulation=0.5, subsample=0.7, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_estimators = n_estimators
        self.costimulation = costimulation
        self.subsample = subsample

    def _generate(self, space, rng):
        n = len(space.samples)
        size = max(1, int(np.ceil(self.subsample * n)))
        self.populations_ = []
        for _ in range(self.n_estimators):
            part = SelfSpace(
                space.samples[rng.choice(n, size=size, replace=False)],
                space.self_radius)
            self.populations_.append(
                self._mature(part, space.sample(rng, self._budget)))
        centers, radii = zip(*self.populations_)
        return np.vstack(centers), np.concatenate(radii)

    def _score(self, Z):
        margins = np.sort([sphere_margin(Z, *population)
                           for population in self.populations_], axis=0)[::-1]
        votes = int(np.ceil(self.costimulation * len(margins)))
        return margins[votes - 1]
