"""Matrix NSA: detectors that test an annular range of matching values."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseNSA

__all__ = ["MatrixNSA"]


class MatrixNSA(BaseNSA):
    """Matrix NSA with separate rules for generation and for detection.

    Samples and detectors are real-valued matrices that are compared by a
    matching coefficient. A random detector is discarded when its coefficient
    with any self matrix is below a threshold. A surviving detector stores
    the smallest and the largest coefficient it has with the self set. A
    sample is non-self when, for any detector, its coefficient falls outside
    that range, so every detector tests a ring around itself, not a ball.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of detectors to keep.
    self_radius : float or None, optional (default=None)
        Generation threshold as a distance in scaled space: candidates closer
        than this to a self sample are discarded. ``None`` estimates it from
        the data.
    max_candidates : int or None, optional (default=None)
        Candidate budget; ``None`` uses ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side. Points beyond
        it are always scored as non-self.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    detectors_ : ndarray of shape (n_detectors_, n_features)
        Detector matrices, one per row.
    ring_low_, ring_high_ : ndarray of shape (n_detectors_,)
        Smallest and largest matching coefficient of each detector with the
        self set.
    matching_threshold_ : float
        Generation threshold on the scale of the matching coefficient.
    n_detectors_ : int
        Number of detectors kept.

    Notes
    -----
    In the paper a matrix holds consecutive state vectors of a system, one
    column per time step. Here one row of ``X`` is one matrix. To use a time
    window, stack the consecutive samples into one row before fitting.

    The row coefficient of the paper (eq. 1) divides the squared difference
    of a row by a term that is printed ambiguously. Features are scaled to
    [0, 1] here, so the row coefficient is the root mean squared difference.
    The matrix coefficient (eq. 2) is then the Euclidean distance divided by
    the square root of the number of entries, and it does not depend on how
    the entries are arranged in rows and columns.

    The score is the largest amount by which a coefficient leaves a ring.

    References
    ----------
    Z. Yi, X. Mu, L. Zhang and P. Zhao, "A matrix negative selection
    algorithm for anomaly detection," IEEE CEC, 2008.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.max_candidates = max_candidates

    @staticmethod
    def _coefficient(matrices, detectors):
        """Matching coefficient of every matrix with every detector."""
        return cdist(matrices, detectors) / np.sqrt(matrices.shape[1])

    def _fit_detectors(self, space, rng):
        budget = self.max_candidates or max(2000, 20 * self.n_detectors)
        self.matching_threshold_ = float(
            space.self_radius / np.sqrt(space.n_features))
        # Every entry lies in the range of the self data of its feature.
        candidates = rng.uniform(size=(budget, space.n_features))
        low = np.full(budget, np.inf)
        high = np.zeros(budget)
        for start in range(0, len(space.samples), 1024):
            block = self._coefficient(space.samples[start:start + 1024],
                                      candidates)
            low = np.minimum(low, block.min(axis=0))
            high = np.maximum(high, block.max(axis=0))
        keep = np.flatnonzero(low >= self.matching_threshold_)
        keep = keep[:self.n_detectors]
        if not len(keep):
            raise ValueError("No detector survived negative selection. "
                             "Reduce self_radius or increase max_candidates.")
        self.detectors_ = candidates[keep]
        self.ring_low_, self.ring_high_ = low[keep], high[keep]
        self.n_detectors_ = len(keep)

    def _score(self, Z):
        out = np.empty(len(Z))
        for start in range(0, len(Z), 1024):
            value = self._coefficient(Z[start:start + 1024], self.detectors_)
            out[start:start + 1024] = np.maximum(
                self.ring_low_ - value, value - self.ring_high_).max(axis=1)
        return out
