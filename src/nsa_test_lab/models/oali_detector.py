"""Interface detector with online adaptive learning."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_array

from ._online import OnlineMixin
from .base_nsa import BaseNSA

__all__ = ["OALIDetector"]


class OALIDetector(OnlineMixin, BaseNSA):
    """Interface detector (I-detector) with online adaptive learning.

    The model stores the surface of the self region and nothing of non-self
    space. The space is cut into equal hypercubes. A cube that holds self
    samples and has a neighbour without any is a boundary cube, and the self
    samples in it are the boundary samples. Each one keeps its position
    information: along which axes, and in which direction, its cube faces
    empty space.

    A sample within the self radius of its nearest boundary sample is self.
    Any other sample is non-self only if it lies on the outer side of both of
    its two nearest boundary samples, that is, beyond each of them in a
    direction in which that sample faces empty space. Self samples inside the
    region are not stored.

    :meth:`partial_fit` learns unlabelled samples the way the paper does at
    test time: a sample within the self radius of the interface, on its outer
    side, becomes a new boundary sample.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    self_radius : float or None, optional (default=None)
        Radius around each boundary sample, in scaled space, inside which a
        sample is self. ``None`` estimates it from the data.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    n_grid : int or None, optional (default=None)
        Hypercubes per unit length of every scaled feature. ``None`` makes
        the side of a cube twice the self radius.
    max_iter : int, optional (default=10)
        Passes over the unlabelled rows of one :meth:`partial_fit` call. Rows
        that were rejected are tested again after the interface has grown.
    random_state : int, RandomState instance or None, optional (default=None)
        Accepted for a uniform interface; the detector itself is
        deterministic.

    Attributes
    ----------
    boundary_samples_ : ndarray of shape (n_boundary_samples_, n_features)
        Boundary self samples in scaled space.
    open_below_, open_above_ : ndarray of bool, same shape
        Position information: whether the cube of a boundary sample faces
        empty space towards lower or higher values of each feature.
    n_boundary_samples_ : int
        Number of boundary samples.
    n_grid_ : int
        Hypercubes per unit length in use.
    n_learned_ : int
        Unlabelled rows accepted by the last :meth:`partial_fit` call.

    Notes
    -----
    The paper counts a cube as non-empty when its centre is within the self
    radius of a self sample. Those cubes cannot be listed when there are many
    features, so here a cube is non-empty when it holds a self sample.

    The published test is approximate: a self sample inside the region can be
    judged non-self when its two nearest boundary samples both face empty
    space in its direction. Training samples are therefore not guaranteed a
    score of at most 0.

    With many features almost every cube that holds a sample is a boundary
    cube. All training samples are then boundary samples and the decision
    comes close to a nearest-neighbour rule.

    The paper adjusts the position information around a new boundary sample.
    :meth:`partial_fit` derives it again from all self samples seen so far.

    References
    ----------
    D. Li, S. Liu and H. Zhang, "A negative selection algorithm with online
    adaptive learning under small samples for anomaly detection,"
    Neurocomputing, vol. 149, 2015.
    """

    def __init__(self, contamination=0.1, self_radius=None,
                 sampling_margin=0.5, n_grid=None, max_iter=10,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_grid = n_grid
        self.max_iter = max_iter

    def partial_fit(self, X, y=None):
        """Learn from new samples without starting over.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New samples.
        y : array-like of shape (n_samples,), optional
            0 for confirmed self and -1 for unlabelled. ``None`` means all
            rows are confirmed self. An unlabelled row is learned only when
            the detector judges it to be a new boundary sample.

        Returns
        -------
        self : object

        Notes
        -----
        The method learns from self samples only, so a label of 1 (confirmed
        non-self) raises ``ValueError``.
        """
        X = check_array(X, dtype=np.float64)
        label = (np.zeros(len(X), dtype=int) if y is None
                 else np.asarray(y).ravel())
        if len(label) != len(X) or not np.isin(label, (0, -1)).all():
            raise ValueError(
                "y must contain one 0 (self) or -1 (unlabelled) per row of "
                "X; OALIDetector learns from self samples only")
        confirmed, pending = X[label == 0], X[label == -1]
        if not hasattr(self, "space_"):
            if not len(confirmed):
                raise ValueError("The first call needs confirmed self "
                                 "samples (label 0)")
            self.fit(confirmed)
            confirmed = confirmed[:0]
        accepted = self._new_boundary_rows(confirmed, pending)
        self.n_learned_ = int(accepted.sum())
        fresh = np.vstack([confirmed, pending[accepted]])
        return super().partial_fit(fresh) if len(fresh) else self

    def _new_boundary_rows(self, confirmed, pending):
        """Mark the unlabelled rows that extend the interface."""
        accepted = np.zeros(len(pending), dtype=bool)
        if not len(pending):
            return accepted
        radius = self.space_.self_radius
        points = self._transform(pending)
        known = self.space_.samples
        if len(confirmed):
            known = np.vstack([known, self._transform(confirmed)])
        for _ in range(self.max_iter):
            boundary, below, above = interface(
                np.vstack([known, points[accepted]]), self.n_grid_)
            distance, outer = _position(points, boundary, below, above)
            fresh = ~accepted & (distance <= radius) & (outer > 0)
            if not fresh.any():
                break
            accepted |= fresh
        return accepted

    def _fit_detectors(self, space, rng):
        self.n_grid_ = int(self.n_grid or np.clip(
            np.round(0.5 / max(space.self_radius, 1e-12)), 2, 4096))
        self.n_learned_ = 0
        self._update(space, space.samples, self.nonself_samples_)

    def _update(self, space, fresh_self, fresh_nonself):
        (self.boundary_samples_, self.open_below_,
         self.open_above_) = interface(space.samples, self.n_grid_)
        self.n_boundary_samples_ = len(self.boundary_samples_)
        self._neighbors_ = _neighbors(self.boundary_samples_)

    def _score(self, Z):
        distance, outer = _position(Z, self.boundary_samples_,
                                    self.open_below_, self.open_above_,
                                    self._neighbors_)
        return np.minimum(distance - self.space_.self_radius, outer)


def interface(samples, n_grid):
    """Return the boundary samples and their position information.

    Returns ``(boundary, open_below, open_above)``. The two masks say, per
    feature, whether the hypercube of a boundary sample has no self sample in
    the neighbouring cube towards lower or higher values.
    """
    cells = np.floor(samples * n_grid).astype(np.int64)
    cubes, member = np.unique(cells, axis=0, return_inverse=True)
    member = np.ravel(member)
    below = np.ones(cubes.shape, dtype=bool)
    above = np.ones(cubes.shape, dtype=bool)
    block = max(1, 2 ** 21 // len(cubes))
    for start in range(0, len(cubes), block):
        part = cubes[start:start + block]
        # Face neighbours differ by one step along a single axis.
        first, second = np.nonzero(cdist(part, cubes, "cityblock") == 1)
        step = cubes[second] - part[first]
        axis = np.abs(step).argmax(axis=1)
        up = step[np.arange(len(axis)), axis] > 0
        above[start + first[up], axis[up]] = False
        below[start + first[~up], axis[~up]] = False
    on_surface = (below | above).any(axis=1)[member]
    cube = member[on_surface]
    return samples[on_surface], below[cube], above[cube]


def _neighbors(boundary):
    return NearestNeighbors(n_neighbors=min(2, len(boundary))).fit(boundary)


def _position(points, boundary, below, above, neighbors=None):
    """Distance to the interface and how far outside it each point lies.

    Returns the distance to the nearest boundary sample, and the smaller of
    the outward offsets from the two nearest ones. The outward offset from a
    boundary sample is the largest step beyond it along a direction in which
    it faces empty space. It is positive on the outer side.
    """
    neighbors = neighbors or _neighbors(boundary)
    distance, index = neighbors.kneighbors(points)
    outer = np.full(len(points), np.inf)
    for column in index.T:
        offset = points - boundary[column]
        beyond = np.maximum(
            np.where(above[column], offset, -np.inf).max(axis=1),
            np.where(below[column], -offset, -np.inf).max(axis=1))
        outer = np.minimum(outer, beyond)
    return distance[:, 0], outer
