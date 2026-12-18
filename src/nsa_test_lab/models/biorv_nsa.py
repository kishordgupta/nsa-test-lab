"""NSA with bidirectional inhibition."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA
from .boundary_v_detector import edge_vectors
from .reduced_overlap_nsa import overlap

__all__ = ["BIORVNSA"]


class BIORVNSA(BaseSphereNSA):
    """Bidirectional-inhibition optimisation r-variable NSA.

    Inhibition works in two directions. *Self-set edge inhibition* shrinks
    the radius of self samples on the edge of the self region, which opens
    the pockets next to the boundary. *Detector self-inhibition* removes
    detectors that mostly repeat a larger one.

    Parameters
    ----------
    edge_inhibition : float in [0, 1], optional (default=0.5)
        Largest relative reduction of the self radius at the edge.
    max_overlap : float in (0, 1], optional (default=0.7)
        Detectors overlapping a larger one by more than this are removed.

    Attributes
    ----------
    n_inhibited_ : int
        Candidates removed by detector self-inhibition.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    L. Cui, D. Pi and C. Chen, "BIORV-NSA: Bidirectional inhibition
    optimization r-variable negative selection algorithm and its
    application," Applied Soft Computing, 2015.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 edge_inhibition=0.5, max_overlap=0.7, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.edge_inhibition = edge_inhibition
        self.max_overlap = max_overlap

    def _generate(self, space, rng):
        if not 0 <= self.edge_inhibition <= 1:
            raise ValueError("edge_inhibition must be in [0, 1]")
        edge = np.linalg.norm(edge_vectors(space), axis=1)
        self_radii = space.self_radius * (1 - self.edge_inhibition * edge)

        points = space.sample(rng, self._budget)
        k = min(8, len(space.samples))
        distance, index = space.nearest(points, k)
        radii = (distance - self_radii[index]).min(axis=1)
        if k < len(space.samples):
            radii = np.minimum(radii, distance[:, -1] - self_radii.max())

        chosen, alive = [], radii > 0
        self.n_inhibited_ = 0
        for i in range(len(points)):
            if len(chosen) >= self.n_detectors:
                break
            if not alive[i]:
                continue
            chosen.append(i)
            gap = np.linalg.norm(points - points[i], axis=1)
            repeated = alive & (radii <= radii[i]) & (
                overlap(gap, radii[i], radii) > self.max_overlap)
            repeated[chosen] = False
            self.n_inhibited_ += int(repeated.sum())
            alive &= ~repeated
        # A late, large detector may still dominate earlier, smaller ones.
        chosen = np.asarray(chosen, dtype=int)
        keep = []
        for i in chosen[np.argsort(-radii[chosen])]:
            gap = np.linalg.norm(points[keep] - points[i], axis=1)
            if not np.any(overlap(gap, radii[keep], radii[i])
                          > self.max_overlap):
                keep.append(i)
        self.n_inhibited_ += len(chosen) - len(keep)
        return points[keep], radii[keep]
