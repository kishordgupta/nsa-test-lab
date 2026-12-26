"""Geometry of the bounded, scaled feature space that detectors live in."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.neighbors import NearestNeighbors

__all__ = ["SelfSpace", "estimate_coverage", "greedy_cover",
           "select_uncovered", "sphere_margin", "unit_vectors",
           "variable_clearance"]

# Upper bound on the entries of any temporary pairwise matrix (~16 MiB).
_MAX_BLOCK = 2 ** 21


def _blocks(n_rows, n_columns):
    size = max(1, _MAX_BLOCK // max(1, n_columns))
    for start in range(0, n_rows, size):
        yield slice(start, min(start + size, n_rows))


def sphere_margin(points, centers, radii):
    """Return ``max_j(radius_j - distance(point, center_j))`` per point.

    Positive values mean the point lies inside at least one sphere. Returns
    ``-inf`` when there are no spheres. Memory use is bounded.
    """
    out = np.full(len(points), -np.inf)
    if len(centers):
        for block in _blocks(len(points), len(centers)):
            out[block] = (radii - cdist(points[block], centers)).max(axis=1)
    return out


def variable_clearance(points, samples, radii):
    """Largest radius at each point that avoids self balls of unequal size.

    Returns ``min_i(distance(point, sample_i) - radii_i)`` per point, which is
    negative inside a self ball.
    """
    out = np.full(len(points), np.inf)
    if len(samples):
        for block in _blocks(len(points), len(samples)):
            out[block] = (cdist(points[block], samples) - radii).min(axis=1)
    return out


def unit_vectors(rng, shape):
    """Draw directions uniformly on the unit sphere."""
    vectors = rng.normal(size=shape)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms > 0, norms, 1.0)


def select_uncovered(centers, radii, limit, mature=None):
    """Mature candidates in order, skipping centers that are already covered.

    ``mature`` optionally holds ``(centers, radii)`` of existing detectors.
    Candidates without a positive radius are rejected. Returns the indices of
    accepted candidates.
    """
    blocked = ~(radii > 0)
    if mature is not None and len(mature[0]):
        blocked |= sphere_margin(centers, *mature) >= 0
    accepted = []
    for index in range(len(centers)):
        if len(accepted) >= limit:
            break
        if blocked[index]:
            continue
        accepted.append(index)
        gap = np.linalg.norm(centers[index:] - centers[index], axis=1)
        blocked[index:] |= gap <= radii[index]
    return np.asarray(accepted, dtype=int)


def greedy_cover(points, radius):
    """Pick a subset of ``points`` whose balls of ``radius`` cover them all."""
    uncovered = np.ones(len(points), dtype=bool)
    chosen = []
    while uncovered.any():
        index = int(np.argmax(uncovered))
        chosen.append(index)
        gap = np.linalg.norm(points - points[index], axis=1)
        uncovered &= gap > radius
        uncovered[index] = False
    return np.asarray(chosen, dtype=int)


class SelfSpace:
    """Self samples, their exclusion radius, and the box detectors live in.

    Parameters
    ----------
    samples : ndarray of shape (n_samples, n_features)
        Scaled self samples.
    self_radius : float or None
        Radius of the ball around each self sample that detectors may not
        enter. ``None`` uses the 90th percentile of nearest-neighbour
        distances, limited so that at least half of the box stays open.
    margin : float
        Expansion of the training bounds on every side.
    """

    def __init__(self, samples, self_radius=None, margin=0.5):
        self.samples = samples
        self.low = samples.min(axis=0) - margin
        self.high = samples.max(axis=0) + margin
        self._nn = NearestNeighbors().fit(samples)
        self.self_radius = (self._auto_radius() if self_radius is None
                            else float(self_radius))
        #: Set by detectors that replace ``self_radius`` with a learned one.
        self.regulated = False

    @property
    def n_features(self):
        return self.samples.shape[1]

    def subset(self, keep):
        """Return a space with the samples in ``keep``, radius and box kept.
        """
        other = SelfSpace(self.samples[keep], self.self_radius)
        other.low, other.high = self.low, self.high
        other.regulated = self.regulated
        return other

    def _auto_radius(self):
        if len(self.samples) < 2:
            return 0.05
        radius = float(np.percentile(self.neighbor_distance(1), 90))
        # Very few or very sparse samples would otherwise claim the whole box.
        probes = self.sample(np.random.RandomState(0), 256)
        radius = min(radius, float(np.median(self.nearest(probes)[0])) / 2)
        return radius if radius > 1e-12 else 0.05

    def neighbor_distance(self, k):
        """Distance from each self sample to its ``k``-th other sample."""
        k = min(k, len(self.samples) - 1)
        if k < 1:
            return np.full(len(self.samples), 0.05)
        return self._nn.kneighbors(n_neighbors=k)[0][:, -1]

    def nearest(self, points, k=1):
        """Return distances to, and indices of, the ``k`` nearest selves."""
        k = min(k, len(self.samples))
        return self._nn.kneighbors(points, n_neighbors=k)

    def clearance(self, points):
        """Largest self-tolerant radius at each point (negative if none)."""
        if not len(points):
            return np.empty(0)
        return self.nearest(points)[0][:, 0] - self.self_radius

    def sample(self, rng, size):
        """Draw points uniformly from the box."""
        return rng.uniform(self.low, self.high,
                           size=(int(size), self.n_features))

    def clip(self, points):
        return np.clip(points, self.low, self.high)

    def outside(self, points):
        """How far each point is beyond the box; negative when inside."""
        return np.maximum(self.low - points, points - self.high).max(axis=1)

    def away_from_self(self, points, k=1):
        """Unit directions pointing away from the ``k`` nearest selves."""
        _, index = self.nearest(points, k)
        direction = points - self.samples[index].mean(axis=1)
        norms = np.linalg.norm(direction, axis=1, keepdims=True)
        return direction / np.where(norms > 1e-12, norms, 1.0)

    def nonself_probes(self, rng, size, max_rounds=20):
        """Uniform points outside every self ball (possibly fewer than size).
        """
        kept, total = [], 0
        for _ in range(max_rounds):
            points = self.sample(rng, size)
            points = points[self.clearance(points) > 0]
            kept.append(points)
            total += len(points)
            if total >= size:
                break
        return np.vstack(kept)[:size]

    def packing_radius(self, rng, n_detectors, radius=None):
        """Radius at which ``n_detectors`` equal spheres tile the box.

        Each sphere circumscribes a cube, as in Gonzalez et al. (2003). The
        value is capped by the median clearance so that high-dimensional
        spaces still admit tolerant detectors. A given ``radius`` is returned
        unchanged.
        """
        if radius is not None:
            return float(radius)
        sides = self.high - self.low
        log_side = np.mean(np.log(np.maximum(sides, 1e-12)))
        log_side -= np.log(n_detectors) / self.n_features
        ideal = np.sqrt(self.n_features) / 2 * np.exp(log_side)
        clearance = self.clearance(self.sample(rng, 512))
        clearance = clearance[clearance > 0]
        cap = np.median(clearance) if len(clearance) else ideal
        return float(min(ideal, cap))


def estimate_coverage(detector, n_samples=2048, random_state=None):
    """Estimate the share of bounded non-self space a detector recognises.

    Uniform points are drawn from the fitted box, points inside a self ball
    are discarded, and the fraction of the rest with a positive score is
    returned. This is geometric coverage, not recall on real anomalies.
    """
    from sklearn.utils import check_random_state

    probes = detector.space_.nonself_probes(
        check_random_state(random_state), n_samples)
    if not len(probes):
        return float("nan")
    return float(np.mean(detector._score(probes) > 0))
