"""Grid-based NSA whose detectors are empty cells."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from .base_nsa import BaseNSA

__all__ = ["GridNSA"]

_MAX_ENUMERATED = 20000


class GridNSA(BaseNSA):
    """Grid-based NSA.

    Every feature is divided into ``n_grid`` intervals. Cells without self
    samples are candidate detectors, and ``n_detectors`` of them are kept. A
    sample matches a detector when it falls into that cell.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of cells to keep.
    n_grid : int, optional (default=8)
        Intervals per feature.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for choosing cells.

    Attributes
    ----------
    detectors_ : ndarray of shape (n_detectors_, n_features)
        Integer coordinates of the detector cells.
    n_nonself_cells_ : int or None
        Empty cells in the grid, or None when the grid is too large to
        enumerate and cells are sampled.

    Notes
    -----
    The number of cells grows as ``n_grid ** n_features``, so this detector
    suits a handful of features. Use :class:`RChunkNSA` or
    :class:`MatrixNSA` for more.

    References
    ----------
    K. D. Gupta and D. Dasgupta, "Negative selection algorithm research and
    applications in the last decade: A review," IEEE Transactions on
    Artificial Intelligence, 2022.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_grid=8,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.n_grid = n_grid

    def _position(self, Z):
        """Coordinates in units of cells, from 0 to ``n_grid``."""
        side = np.maximum(self.space_.high - self.space_.low, 1e-12)
        return (Z - self.space_.low) / side * self.n_grid

    def _cells(self, Z):
        return np.clip(np.floor(self._position(Z)), 0,
                       self.n_grid - 1).astype(int)

    def _fit_detectors(self, space, rng):
        d = space.n_features
        occupied = np.unique(self._cells(space.samples), axis=0)
        taken = {tuple(cell) for cell in occupied}
        if d * np.log(self.n_grid) <= np.log(_MAX_ENUMERATED):
            grid = np.indices((self.n_grid,) * d).reshape(d, -1).T
            free = np.array([c for c in grid if tuple(c) not in taken],
                            dtype=int).reshape(-1, d)
            self.n_nonself_cells_ = len(free)
        else:
            draws = rng.randint(self.n_grid, size=(8 * self.n_detectors, d))
            draws = np.unique(draws, axis=0)
            free = np.array([c for c in draws if tuple(c) not in taken],
                            dtype=int).reshape(-1, d)
            self.n_nonself_cells_ = None
        if not len(free):
            raise ValueError("Every grid cell contains self samples. "
                             "Increase n_grid or sampling_margin.")
        keep = rng.permutation(len(free))[:self.n_detectors]
        self.detectors_ = free[np.sort(keep)]
        self.n_detectors_ = len(self.detectors_)

    def _score(self, Z):
        """Half a cell minus the Chebyshev distance to the nearest detector."""
        position = self._position(Z)
        out = np.empty(len(Z))
        for start in range(0, len(Z), 8192):
            gap = cdist(position[start:start + 8192], self.detectors_ + 0.5,
                        "chebyshev")
            out[start:start + 8192] = 0.5 - gap.min(axis=1)
        return out
