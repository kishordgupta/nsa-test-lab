"""Boundary-aware V-detector."""

from __future__ import annotations

import numpy as np

from .v_detector import VDetector

__all__ = ["BoundaryVDetector"]


class BoundaryVDetector(VDetector):
    """V-detector that treats the self samples collectively, not one by one.

    A self ball that protrudes from the self region takes space that belongs
    to non-self. Self samples on the edge of the self region therefore get no
    protective radius on their outward side, which lets detectors reach the
    boundary. Interior samples keep the full radius.

    Parameters
    ----------
    edge_threshold : float, optional (default=0.5)
        A sample is on the edge when the mean unit vector to its neighbours
        is at least this long (0 is fully surrounded, 1 is fully one-sided).

    Attributes
    ----------
    boundary_self_ : ndarray of shape (n_self,)
        Mask of self samples treated as boundary samples.

    References
    ----------
    Z. Ji et al., "A boundary-aware negative selection algorithm,"
    9th International Conference on Artificial Intelligence and Soft
    Computing, ACTA Press, 2005.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5,
                 target_coverage=0.99, confidence=0.95, edge_threshold=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         target_coverage=target_coverage,
                         confidence=confidence, random_state=random_state,
                         calibration_folds=calibration_folds)
        self.edge_threshold = edge_threshold

    def _generate(self, space, rng):
        inward = edge_vectors(space)
        self.boundary_self_ = (
            np.linalg.norm(inward, axis=1) >= self.edge_threshold)
        self._inward = inward
        try:
            return super()._generate(space, rng)
        finally:
            del self._inward

    def _radii(self, space, centers):
        k = min(8, len(space.samples))
        distance, index = space.nearest(centers, k)
        offset = centers[:, None, :] - space.samples[index]
        outward = np.einsum("ijk,ijk->ij", offset, self._inward[index]) < 0
        relaxed = self.boundary_self_[index] & outward
        allowed = distance - np.where(relaxed, 0.0, space.self_radius)
        # Selves beyond the k nearest are at least this far away.
        beyond = distance[:, -1] - (0.0 if k == len(space.samples)
                                    else space.self_radius)
        return np.minimum(allowed.min(axis=1), beyond)


def edge_vectors(space, k=8):
    """Mean unit vector from each self sample to its ``k`` neighbours.

    It is short for surrounded samples and points inward for edge samples.
    """
    k = min(k, len(space.samples) - 1)
    if k < 1:
        return np.zeros_like(space.samples)
    index = space.nearest(space.samples, k + 1)[1][:, 1:]
    offset = space.samples[index] - space.samples[:, None, :]
    norms = np.linalg.norm(offset, axis=2, keepdims=True)
    return (offset / np.where(norms > 1e-12, norms, 1.0)).mean(axis=1)
