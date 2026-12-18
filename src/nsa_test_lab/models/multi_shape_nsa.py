"""NSA with detectors of several shapes."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ..utils.space import sphere_margin
from .base_nsa import BaseNSA

__all__ = ["MultiShapeNSA"]


class MultiShapeNSA(BaseNSA):
    """NSA that mixes spheres, boxes and ellipsoids.

    Spheres fit poorly into corners and along flat or elongated boundaries.
    For each candidate position this detector builds one shape of every kind
    as large as self allows, then greedily keeps the shapes that cover the
    most uncovered non-self space.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of detectors over all shapes.
    shapes : tuple of str, optional (default=('sphere', 'box', 'ellipsoid'))
        Shapes to use.
    stretch : float, optional (default=3.0)
        Aspect ratio of the ellipsoids, which are elongated along the nearby
        self boundary.
    self_radius : float or None, optional (default=None)
        Radius around each self sample, in [0, 1]-scaled space, that
        detectors may not enter. ``None`` estimates it from the data.
    max_candidates : int or None, optional (default=None)
        Budget of candidate detectors. ``None`` uses
        ``max(500, 4 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side. Points beyond
        it are always scored as non-self.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    shape_counts_ : dict
        Number of detectors kept per shape.
    spheres_ : tuple (centers, radii)
    boxes_ : tuple (lower corners, upper corners)
    ellipsoids_ : tuple (centers, short-axis directions, short radii)

    References
    ----------
    S. Balachandran, D. Dasgupta, F. Nino and D. Garrett, "A framework for
    evolving multi-shaped detectors in negative selection," IEEE FOCI, 2007.
    """

    _known_shapes = ("sphere", "box", "ellipsoid")

    def __init__(self, contamination=0.1, n_detectors=128,
                 shapes=("sphere", "box", "ellipsoid"), stretch=3.0,
                 self_radius=None, max_candidates=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.shapes = shapes
        self.stretch = stretch
        self.max_candidates = max_candidates

    def _fit_detectors(self, space, rng):
        unknown = set(self.shapes) - set(self._known_shapes)
        if unknown or not len(self.shapes):
            raise ValueError(f"shapes must be a non-empty subset of "
                             f"{self._known_shapes}, got: {self.shapes!r}")
        if self.stretch < 1:
            raise ValueError("stretch must be at least 1")
        budget = self.max_candidates or max(500, 4 * self.n_detectors)
        points = space.sample(rng, budget)
        points = points[space.clearance(points) > 0]
        if not len(points):
            raise ValueError("No detector survived negative selection. "
                             "Reduce self_radius or increase max_candidates.")
        built = {shape: getattr(self, f"_build_{shape}")(space, rng, points)
                 for shape in self._known_shapes if shape in self.shapes}

        probes = space.nonself_probes(rng, 2048)
        margins = np.hstack([getattr(self, f"_margins_{s}")(probes, *p)
                             for s, p in built.items()])
        owner = np.repeat(list(built), len(points))
        local = np.tile(np.arange(len(points)), len(built))
        hits = margins >= 0
        chosen, open_probes = [], np.ones(len(probes), dtype=bool)
        tie = 1e-6 * np.tanh(margins.max(axis=0)) if len(probes) else 0.0
        available = np.ones(len(owner), dtype=bool)
        for _ in range(min(self.n_detectors, len(owner))):
            gain = hits[open_probes].sum(axis=0) + tie
            gain = np.where(available, gain, -np.inf)
            best = int(np.argmax(gain))
            chosen.append(best)
            available[best] = False
            open_probes &= ~hits[:, best]
            if not open_probes.any():
                break
        chosen = np.asarray(chosen)
        self.shape_counts_ = {}
        for shape in self._known_shapes:
            index = local[chosen[owner[chosen] == shape]]
            self.shape_counts_[shape] = len(index)
            parts = built.get(shape)
            kept = tuple(a[index] for a in parts) if parts else None
            name = {"sphere": "spheres_", "box": "boxes_",
                    "ellipsoid": "ellipsoids_"}[shape]
            setattr(self, name, kept)
        self.n_detectors_ = len(chosen)

    # -- construction: the largest tolerant shape at each point -----------
    def _build_sphere(self, space, rng, points):
        return points, space.clearance(points)

    def _build_box(self, space, rng, points):
        lower, upper = points.copy(), points.copy()
        samples, pad = space.samples, space.self_radius
        for i, point in enumerate(points):
            # Start from the largest cube, then push each face outwards.
            half = max(np.abs(samples - point).max(axis=1).min() - pad, 0.0)
            low = np.maximum(point - half, space.low)
            high = np.minimum(point + half, space.high)
            for axis in rng.permutation(space.n_features):
                rest = np.arange(space.n_features) != axis
                facing = np.all(
                    (samples[:, rest] > low[rest] - pad)
                    & (samples[:, rest] < high[rest] + pad), axis=1)
                values = samples[facing, axis]
                left = values[values <= point[axis]]
                right = values[values >= point[axis]]
                low[axis] = max(left.max() + pad if len(left) else -np.inf,
                                space.low[axis])
                high[axis] = min(right.min() - pad if len(right) else np.inf,
                                 space.high[axis])
            lower[i] = np.minimum(low, point)
            upper[i] = np.maximum(high, point)
        return lower, upper

    def _build_ellipsoid(self, space, rng, points):
        normal = space.away_from_self(points, k=5)
        radii = np.empty(len(points))
        for i, (point, axis) in enumerate(zip(points, normal)):
            gap = self._stretched(space.samples - point, axis)
            # Padding by the self radius is safe: stretching only shrinks
            # distances.
            radii[i] = gap.min() - space.self_radius
        return points, normal, radii

    def _stretched(self, offset, axis):
        """Length of offsets after shrinking the directions off ``axis``."""
        along = offset @ axis
        across = np.maximum(np.sum(offset ** 2, axis=-1) - along ** 2, 0)
        return np.sqrt(along ** 2 + across / self.stretch ** 2)

    # -- signed margins: positive inside ----------------------------------
    def _margins_sphere(self, Z, centers, radii):
        return np.where(radii > 0, radii - cdist(Z, centers), -np.inf)

    def _margins_box(self, Z, lower, upper):
        out = np.empty((len(Z), len(lower)))
        for j in range(len(lower)):
            out[:, j] = np.minimum(Z - lower[j], upper[j] - Z).min(axis=1)
        return out

    def _margins_ellipsoid(self, Z, centers, normals, radii):
        out = np.full((len(Z), len(centers)), -np.inf)
        for j in np.flatnonzero(radii > 0):
            out[:, j] = radii[j] - self._stretched(Z - centers[j], normals[j])
        return out

    def _score(self, Z):
        best = np.full(len(Z), -np.inf)
        if self.spheres_ is not None:
            best = sphere_margin(Z, *self.spheres_)
        for parts, margins in ((self.boxes_, self._margins_box),
                               (self.ellipsoids_, self._margins_ellipsoid)):
            if parts is not None and len(parts[0]):
                best = np.maximum(best, margins(Z, *parts).max(axis=1))
        return best
