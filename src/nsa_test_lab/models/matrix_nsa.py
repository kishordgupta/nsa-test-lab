"""NSA on a matrix representation of the samples."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["MatrixNSA"]


class MatrixNSA(BaseNSA):
    """Matrix NSA.

    Each sample becomes a (features x levels) matrix with one row per
    feature, marking the level its value falls into. The affinity of two
    matrices is their normalised inner product, so many samples and detectors
    are compared in one matrix multiplication. Each detector's activation
    threshold is set just above its highest affinity to any self sample.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Number of detectors to keep.
    n_grid : int, optional (default=8)
        Levels per feature.
    max_candidates : int or None, optional (default=None)
        Candidate budget; ``None`` uses ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    detectors_ : ndarray of shape (n_detectors_, n_features)
        Level of each feature for every detector.
    affinity_thresholds_ : ndarray of shape (n_detectors_,)
        Affinity above which a detector fires.

    Notes
    -----
    Only the abstract idea of the published method was available to us. The
    graded rows (1 for the same level, 0.5 for a neighbouring one) and the
    per-detector thresholds are our choices.

    References
    ----------
    Z. Yi, X. Mu, L. Zhang and P. Zhao, "A matrix negative selection
    algorithm for anomaly detection," IEEE CEC, 2008.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_grid=8,
                 max_candidates=None, sampling_margin=0.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.n_grid = n_grid
        self.max_candidates = max_candidates

    def _levels(self, Z):
        side = np.maximum(self.space_.high - self.space_.low, 1e-12)
        level = np.floor((Z - self.space_.low) / side * self.n_grid)
        return np.clip(level, 0, self.n_grid - 1).astype(int)

    def _matrix(self, levels, graded):
        """Flattened (features x levels) matrices, one row per sample."""
        gap = np.abs(levels[:, :, None] - np.arange(self.n_grid))
        rows = np.maximum(1 - gap / 2, 0) if graded else gap == 0
        return rows.reshape(len(levels), -1).astype(float)

    def _affinity(self, Z, detectors):
        samples = self._matrix(self._levels(Z), graded=True)
        return samples @ self._matrix(detectors, graded=False).T / Z.shape[1]

    def _fit_detectors(self, space, rng):
        budget = self.max_candidates or max(2000, 20 * self.n_detectors)
        candidates = np.unique(
            self._levels(space.sample(rng, budget)), axis=0)
        highest = np.zeros(len(candidates))
        for start in range(0, len(space.samples), 1024):
            block = self._affinity(space.samples[start:start + 1024],
                                   candidates)
            highest = np.maximum(highest, block.max(axis=0))
        # Affinities move in steps of 0.5 / d, so this sits between steps.
        thresholds = highest + 0.25 / space.n_features
        tolerant = np.flatnonzero(thresholds < 1)
        if not len(tolerant):
            raise ValueError("No detector survived negative selection. "
                             "Increase n_grid or sampling_margin.")
        keep = rng.permutation(tolerant)[:self.n_detectors]
        self.detectors_ = candidates[keep]
        self.affinity_thresholds_ = thresholds[keep]
        self.n_detectors_ = len(keep)

    def _score(self, Z):
        out = np.empty(len(Z))
        for start in range(0, len(Z), 1024):
            affinity = self._affinity(Z[start:start + 1024], self.detectors_)
            out[start:start + 1024] = (
                affinity - self.affinity_thresholds_).max(axis=1)
        return out
