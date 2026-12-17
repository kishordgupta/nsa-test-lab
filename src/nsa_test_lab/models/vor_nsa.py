"""NSA with detectors computed from the Voronoi diagram."""

from __future__ import annotations

import numpy as np
from scipy.spatial import QhullError, Voronoi

from .base_nsa import BaseSphereNSA

__all__ = ["VORNSA"]


class VORNSA(BaseSphereNSA):
    """Voronoi-diagram NSA.

    Detectors are computed, not drawn and discarded. Vertices of the Voronoi
    diagram of the self samples are the points locally farthest from self, so
    they are the best places for large detectors. In two and three dimensions
    the whole diagram is built. In any dimension, further vertices of the
    diagram clipped to the box are reached by growing a ball from a starting
    point until self samples or box faces pin it down.

    Parameters
    ----------
    max_candidates : int or None, optional (default=None)
        Number of balls to grow. ``None`` uses ``4 * n_detectors``.

    See :class:`~nsa_test_lab.models.base_nsa.BaseSphereNSA` for the others.

    Notes
    -----
    The published method also has a MapReduce version for large test sets,
    which is not implemented.

    References
    ----------
    F. Zhu, W. Chen, H. Yang, T. Li, T. Yang and F. Zhang, "A quick negative
    selection algorithm for one-class classification in big data era,"
    Mathematical Problems in Engineering, 2017.
    """

    @property
    def _budget(self):
        return self.max_candidates or 4 * self.n_detectors

    def _generate(self, space, rng):
        sites = np.unique(space.samples, axis=0)
        vertices = [grow_ball(point, sites, space.low, space.high, rng)
                    for point in space.sample(rng, self._budget)]
        if space.n_features in (2, 3) and len(sites) > space.n_features + 1:
            try:
                points = Voronoi(sites).vertices
                inside = np.all((points >= space.low)
                                & (points <= space.high), axis=1)
                vertices.extend(points[inside])
            except QhullError:
                pass  # Collinear or coplanar self: grown balls suffice.
        vertices = np.asarray(vertices)
        radii = space.clearance(vertices)
        order = np.argsort(-radii, kind="stable")
        return self._mature(space, vertices[order], radii[order])


def grow_ball(point, sites, low, high, rng):
    """Walk from ``point`` to a vertex of the box-clipped Voronoi diagram.

    The walk keeps every touched site equidistant and every touched box face
    active, and always increases the distance to the touched sites. Each step
    touches one more site or face, so it ends after at most ``d`` steps.
    """
    d = len(point)
    tol = 1e-10
    x = point.copy()
    anchor = sites[np.argmin(np.sum((sites - x) ** 2, axis=1))]
    touched = np.all(sites == anchor, axis=1)
    basis = np.empty((0, d))  # Orthonormal rows: directions no longer free.

    def project(vector):
        # Twice, because one Gram-Schmidt pass loses precision.
        for _ in range(2):
            vector = vector - (basis @ vector) @ basis
        return vector

    while len(basis) < d:
        direction = project(x - anchor)
        if np.linalg.norm(direction) < tol:
            direction = project(rng.normal(size=d))
        direction /= np.linalg.norm(direction)

        slope = 2 * (sites - anchor) @ direction
        excess = (np.sum((sites - x) ** 2, axis=1)
                  - np.sum((anchor - x) ** 2))
        step = np.full(len(sites), np.inf)
        ahead = ~touched & (slope > tol)
        step[ahead] = np.maximum(excess[ahead], 0) / slope[ahead]
        with np.errstate(divide="ignore", invalid="ignore"):
            wall = np.where(direction > tol, (high - x) / direction,
                            np.where(direction < -tol, (low - x) / direction,
                                     np.inf))
        site, face = int(step.argmin()), int(wall.argmin())
        if step[site] < wall[face]:
            x = x + step[site] * direction
            touched[site] = True
            row = sites[site] - anchor
        else:
            x = x + max(wall[face], 0.0) * direction
            x[face] = high[face] if direction[face] > 0 else low[face]
            row = np.eye(d)[face]
        row = project(row / np.linalg.norm(row))
        size = np.linalg.norm(row)
        if size < tol:
            break  # Numerically no new constraint: already at a vertex.
        basis = np.vstack([basis, row / size])
    return np.clip(x, low, high)
