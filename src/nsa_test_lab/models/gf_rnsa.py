"""NSA on a grid file of the feature space."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseSphereNSA

__all__ = ["GFRNSA"]


class GFRNSA(BaseSphereNSA):
    """Grid-file NSA.

    The space is split in half along its longest side until a cell holds at
    most ``leaf_size`` self samples. Every cell, including empty ones, then
    gets an equal share of candidates. Regions crowded with self samples are
    split finely and so receive more, smaller detectors than open space.

    Parameters
    ----------
    leaf_size : int, optional (default=8)
        Largest number of self samples in a cell.

    Attributes
    ----------
    cells_ : ndarray of shape (n_cells, 2, n_features)
        Lower and upper corner of every cell.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    References
    ----------
    W. Chen, X. Ding, T. Li and T. Yang, "Negative selection algorithm based
    on grid file of the feature space," Knowledge-Based Systems, 2014.
    """

    def __init__(self, contamination=0.1, n_detectors=128, leaf_size=8,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.leaf_size = leaf_size

    def _split(self, space):
        cells = []
        stack = [(space.low, space.high, space.samples)]
        smallest = max(space.self_radius, 1e-6)
        while stack:
            low, high, members = stack.pop()
            axis = int(np.argmax(high - low))
            if (len(members) <= self.leaf_size
                    or high[axis] - low[axis] <= smallest):
                cells.append((low, high))
                continue
            middle = (low[axis] + high[axis]) / 2
            left = members[:, axis] < middle
            left_high, right_low = high.copy(), low.copy()
            left_high[axis] = right_low[axis] = middle
            stack.append((low, left_high, members[left]))
            stack.append((right_low, high, members[~left]))
        return np.asarray(cells)

    def _generate(self, space, rng):
        self.cells_ = self._split(space)
        order = rng.permutation(len(self.cells_))
        # Round-robin over cells, so an early stop stays balanced.
        pick = np.resize(order, self._budget)
        low, high = self.cells_[pick, 0], self.cells_[pick, 1]
        return self._mature(space, rng.uniform(low, high))
