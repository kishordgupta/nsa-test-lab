"""NSA with optimised detector radii."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseSphereNSA

__all__ = ["ODNSA"]


class ODNSA(BaseSphereNSA):
    """Optimised-detector NSA.

    The radius of every detector is tuned to cover as much non-self space as
    possible at the lowest overlap. Detectors that cover nothing of their own
    are then dropped and their slots reused for uncovered space.

    Parameters
    ----------
    optimization_iter : int, optional (default=15)
        Maximum passes over the detectors; stops early once stable.
    overlap_cost : float, optional (default=0.2)
        Cost of covering a probe twice, relative to the gain of covering it
        once.

    Attributes
    ----------
    cost_history_ : list of float
        Objective after each pass; it never increases.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    F. Selahshoor, H. Jazayeriy and H. Omranpour, "Intrusion detection
    systems using real-valued negative selection algorithm with optimized
    detectors," ICSPIS, 2019.
    """

    _scales = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5])

    def __init__(self, contamination=0.1, n_detectors=128,
                 optimization_iter=15, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, overlap_cost=0.2, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.optimization_iter = optimization_iter
        self.overlap_cost = overlap_cost

    def _generate(self, space, rng):
        centers, largest = self._mature(space,
                                        space.sample(rng, self._budget))
        probes = space.nonself_probes(rng, 2048)
        self.cost_history_ = []
        if not len(centers) or not len(probes):
            return centers, largest
        distance = cdist(probes, centers)
        radii = largest.copy()
        count = (distance <= radii).sum(axis=1)
        for _ in range(self.optimization_iter):
            changed = False
            for j in range(len(centers)):
                others = count - (distance[:, j] <= radii[j])
                hits = distance[:, [j]] <= largest[j] * self._scales
                gain = np.where(others == 0, 1.0, -self.overlap_cost)
                value = gain @ hits
                best = largest[j] * self._scales[int(value.argmax())]
                if best != radii[j]:
                    changed = True
                    radii[j] = best
                count = others + (distance[:, j] <= radii[j])
            covered = np.mean(count > 0)
            repeated = np.mean(np.maximum(count - 1, 0))
            self.cost_history_.append(
                float(self.overlap_cost * repeated - covered))
            if not changed:
                break
        # Replace detectors without exclusive coverage by fresh ones.
        hits = distance <= radii
        useful = hits[count == 1].any(axis=0)
        if useful.any():
            fresh = space.sample(rng, self._budget)
            points = np.vstack([centers[useful], fresh])
            size = np.r_[radii[useful], space.clearance(fresh)]
            return self._mature(space, points, size)
        return centers, radii
