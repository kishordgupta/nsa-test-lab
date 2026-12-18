"""Boundary-fixed NSA."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["FBNSA"]

_MAX_BLOCK = 2 ** 20


class FBNSA(BaseNSA):
    """Boundary-fixed NSA: one layer of cells around the self region.

    The space is divided into cells. Cells holding self samples form the self
    region, and the cells touching it form a closed layer of detectors.
    Everything at or beyond that layer is non-self. The result depends only
    on the training samples, so there is no random generation and no detector
    count to tune.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    self_radius : float or None, optional (default=None)
        Radius around each self sample in scaled space; ``None`` estimates
        it from the data.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Accepted for a uniform interface; the result is deterministic.
    detector_size : {'constant', 'variable'}, optional (default='constant')
        ``'constant'`` uses equal cells (CFB-NSA). ``'variable'`` adapts the
        cell edges of each feature to its quantiles, giving small cells where
        self is dense (VFB-NSA).
    cell_size : float or None, optional (default=None)
        Cell width in scaled space; the target mean width when variable.
        ``None`` uses twice the self radius.

    Attributes
    ----------
    self_cells_ : ndarray of shape (n_self_cells, n_features)
        Integer coordinates of the self cells.
    detectors_ : ndarray of shape (n_detectors_, n_features)
        Integer coordinates of the boundary cells that share a face with a
        self cell.

    References
    ----------
    D. Li, S. Liu and H. Zhang, "Negative selection algorithm with constant
    detectors for anomaly detection," Applied Soft Computing, 2015.
    """

    def __init__(self, contamination=0.1, detector_size="constant",
                 cell_size=None, self_radius=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.detector_size = detector_size
        self.cell_size = cell_size

    def _fit_detectors(self, space, rng):
        if self.detector_size not in ("constant", "variable"):
            raise ValueError("detector_size must be 'constant' or "
                             f"'variable', got: {self.detector_size!r}")
        width = self.cell_size or max(2 * space.self_radius, 1e-6)
        self.edges_ = []
        for j in range(space.n_features):
            low, high = space.low[j], space.high[j]
            count = int(np.clip(np.ceil((high - low) / width), 1, 10000))
            edges = np.linspace(low, high, count + 1)
            if self.detector_size == "variable" and count > 2:
                edges = self._quantile_edges(space.samples[:, j], low, high,
                                             count, width)
            self.edges_.append(edges)
        self._learn_cells(space.samples)

    @staticmethod
    def _quantile_edges(values, low, high, count, width):
        """Blend even and quantile edges, keeping cells between w/4 and 2w."""
        inner = np.quantile(values, np.linspace(0, 1, count + 1))
        edges = [low]
        for edge in np.sort(np.r_[inner, high]):
            if edge - edges[-1] < width / 4:
                continue
            parts = int(np.ceil((edge - edges[-1]) / (2 * width)))
            edges.extend(np.linspace(edges[-1], edge, parts + 1)[1:])
        edges[-1] = high
        return np.asarray(edges)

    def _cells(self, Z):
        return np.column_stack([
            np.clip(np.searchsorted(edges, Z[:, j], side="right") - 1, 0,
                    len(edges) - 2)
            for j, edges in enumerate(self.edges_)])

    def _learn_cells(self, samples):
        self.self_cells_ = np.unique(self._cells(samples), axis=0)
        self._known = {tuple(cell) for cell in self.self_cells_}
        # For every self cell, which of its 2d faces border non-self?
        n, d = self.self_cells_.shape
        self._open = np.zeros((n, d, 2), dtype=bool)
        layer = set()
        for i, cell in enumerate(self.self_cells_):
            for j in range(d):
                for side, step in enumerate((-1, 1)):
                    other = list(cell)
                    other[j] += step
                    key = tuple(other)
                    if key not in self._known:
                        self._open[i, j, side] = True
                        if 0 <= other[j] < len(self.edges_[j]) - 1:
                            layer.add(key)
        self.detectors_ = np.array(sorted(layer), dtype=int).reshape(-1, d)
        self.n_detectors_ = len(self.detectors_)
        self._low = np.column_stack([
            e[self.self_cells_[:, j]] for j, e in enumerate(self.edges_)])
        self._high = np.column_stack([
            e[self.self_cells_[:, j] + 1] for j, e in enumerate(self.edges_)])

    def _score(self, Z):
        """Signed distance to the surface of the self region."""
        n, d = self.self_cells_.shape
        out = np.empty(len(Z))
        size = max(1, _MAX_BLOCK // (n * d))
        for start in range(0, len(Z), size):
            points = Z[start:start + size, None, :]
            below, above = self._low - points, points - self._high
            gap = np.maximum(np.maximum(below, above), 0)
            distance = np.linalg.norm(gap, axis=2)
            index = distance.argmin(axis=1)
            rows = np.arange(len(index))
            depth = -np.stack([below, above], axis=-1)[rows, index]
            depth = np.where(self._open[index], depth, np.inf)
            depth = depth.reshape(len(index), -1).min(axis=1)
            # A cell with no open face is at least one cell width deep.
            width = (self._high - self._low)[index].min(axis=1)
            inside = distance[rows, index] <= 0
            out[start:start + size] = np.where(
                inside, -np.minimum(depth, width), distance[rows, index])
        return out
