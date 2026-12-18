"""Negative selection with the complete set of r-chunk detectors."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["RChunkNSA"]


class RChunkNSA(BaseNSA):
    """r-chunk NSA with full detector coverage.

    Each feature is discretised into symbols, and a chunk is a run of
    ``chunk_size`` features at a fixed position. Every chunk value absent
    from the self set is a detector. Storing the self chunks is equivalent to
    storing all those detectors, so nothing is sampled and no detectable
    pattern is missed. Permuting the features gives further chunk positions,
    which removes holes that one ordering cannot see.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    chunk_size : int, optional (default=2)
        Features per chunk, capped at the number of features.
    n_grid : int, optional (default=10)
        Symbols per feature within the training range. Values outside the
        range map to extra symbols.
    n_permutations : int, optional (default=8)
        Feature orders, including the original one.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for the permutations.

    Attributes
    ----------
    windows_ : ndarray of shape (n_windows, chunk_size)
        Feature indices of every chunk position.
    self_chunks_ : list of ndarray
        Distinct self chunks per position.

    Notes
    -----
    The score is the average distance, in symbols, from each chunk of the
    sample to the nearest self chunk. It is zero for training samples, so
    :meth:`predict` flags any sample with an unseen chunk.

    References
    ----------
    J. Balthrop, F. Esponda, S. Forrest and M. Glickman, "Coverage and
    generalization in an artificial immune system," GECCO, 2002.
    """

    def __init__(self, contamination=0.1, chunk_size=2, n_grid=10,
                 n_permutations=8, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.chunk_size = chunk_size
        self.n_grid = n_grid
        self.n_permutations = n_permutations

    def _symbols(self, Z):
        # Far values would all be equally unusual; the clip bounds them.
        symbols = np.ceil(np.clip(Z, -10, 11) * self.n_grid - 1e-9)
        # Zero, the training minimum, belongs to the first interval.
        return np.where((symbols == 0) & (Z >= -1e-9), 1, symbols)

    def _fit_detectors(self, space, rng):
        d = space.n_features
        size = min(self.chunk_size, d)
        windows = set()
        for index in range(self.n_permutations):
            order = np.arange(d) if index == 0 else rng.permutation(d)
            windows.update(tuple(sorted(order[i:i + size]))
                           for i in range(d - size + 1))
        self.windows_ = np.array(sorted(windows))
        symbols = self._symbols(space.samples)
        self.self_chunks_ = [np.unique(symbols[:, window], axis=0)
                             for window in self.windows_]

    def _score(self, Z):
        symbols = self._symbols(Z)
        total = np.zeros(len(Z))
        for window, chunks in zip(self.windows_, self.self_chunks_):
            seen, inverse = np.unique(symbols[:, window], axis=0,
                                      return_inverse=True)
            gap = np.empty(len(seen))
            for start in range(0, len(seen), 512):
                gap[start:start + 512] = np.abs(
                    seen[start:start + 512, None, :] - chunks).sum(
                        axis=2).min(axis=1)
            total += gap[np.ravel(inverse)]
        return total / len(self.windows_)
