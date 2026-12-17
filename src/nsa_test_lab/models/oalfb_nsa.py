"""Boundary-fixed NSA with online adaptive learning."""

from __future__ import annotations

import numpy as np

from ._online import OnlineMixin
from .fb_nsa import FBNSA

__all__ = ["OALFBNSA"]

_MAX_CLAIMED = 5000


class OALFBNSA(OnlineMixin, FBNSA):
    """Boundary-fixed NSA that keeps adapting under small samples.

    :meth:`partial_fit` extends the self region with the cells of new self
    samples and rebuilds the detector layer around it. Confirmed non-self
    samples carve their cells back out, unless a self sample shares the cell.

    See :class:`~nsa_test_lab.models.fb_nsa.FBNSA` for parameters.

    Notes
    -----
    With few samples the cells may not join up, so self samples also claim
    the cells their self ball reaches along every axis. Those claimed cells
    are the ones non-self feedback can take back. On large or wide data only
    the most isolated samples claim extra cells, which bounds the cost.

    References
    ----------
    D. Li, S. Liu and H. Zhang, "A boundary-fixed negative selection
    algorithm with online adaptive learning under small samples for anomaly
    detection," Engineering Applications of Artificial Intelligence, 2016.
    """

    _uses_labels = True

    def _fit_detectors(self, space, rng):
        super()._fit_detectors(space, rng)
        self._relearn(space)

    def _relearn(self, space):
        samples = space.samples
        limit = max(1, _MAX_CLAIMED // (2 * space.n_features))
        sparse = np.argsort(-space.neighbor_distance(1), kind="stable")
        isolated = samples[sparse[:limit]]
        offsets = space.self_radius * np.eye(space.n_features)
        halo = np.vstack([isolated + sign * offset for offset in offsets
                          for sign in (-1, 1)])
        if len(self.nonself_samples_):
            refuted = {tuple(c) for c in self._cells(self.nonself_samples_)}
            keep = [tuple(c) not in refuted for c in self._cells(halo)]
            halo = halo[keep]
        self._learn_cells(np.vstack([samples, halo]))

    def _update(self, space, fresh_self, fresh_nonself):
        self._extend_edges(space)
        self._relearn(space)

    def _extend_edges(self, space):
        """Add cells where new self samples enlarged the box."""
        for j, edges in enumerate(self.edges_):
            width = float(np.median(np.diff(edges)))
            below = int(np.ceil(max(edges[0] - space.low[j], 0) / width))
            above = int(np.ceil(max(space.high[j] - edges[-1], 0) / width))
            self.edges_[j] = np.r_[
                edges[0] - width * np.arange(below, 0, -1), edges,
                edges[-1] + width * np.arange(1, above + 1)]
