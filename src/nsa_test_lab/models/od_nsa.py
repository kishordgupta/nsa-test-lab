"""NSA with self radii set by affinity density."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from ..utils.space import variable_clearance
from .v_detector import VDetector

__all__ = ["ODNSA", "density_radii", "prune_contained"]


class ODNSA(VDetector):
    """Optimised-detector NSA: every self sample gets its own radius.

    The detectors improve because the self set they are generated against is
    optimised. The affinity density of a self sample is the inverse of its
    mean distance to all other self samples. Its radius grows linearly with
    that density, from the least dense sample to ``self_radius`` for the
    densest one. A self sample whose ball lies inside the ball of another is
    removed. Variable-radius detectors are then generated against these
    balls as in :class:`~nsa_test_lab.models.v_detector.VDetector`.

    Parameters
    ----------
    self_radius : float or None, optional (default=None)
        Largest self radius, given to the densest self sample. ``None``
        estimates it from the data.

    Attributes
    ----------
    self_centers_ : ndarray of shape (n_self_kept, n_features)
        Self samples that remain after contained ones are removed.
    self_radii_ : ndarray of shape (n_self_kept,)
        Their radii.

    Other parameters and attributes are described in
    :class:`~nsa_test_lab.models.v_detector.VDetector`.

    Notes
    -----
    The least dense sample would get a radius of zero. As in the paper, it
    gets three quarters of the smallest radius above zero.

    References
    ----------
    F. Selahshoor, H. Jazayeriy and H. Omranpour, "Intrusion detection
    systems using real-valued negative selection algorithm with optimized
    detectors," ICSPIS, 2019.
    """

    def _generate(self, space, rng):
        radii = density_radii(space.samples, space.self_radius)
        keep = prune_contained(space.samples, radii)
        self.self_centers_, self.self_radii_ = space.samples[keep], radii[keep]
        return super()._generate(space, rng)

    def _radii(self, space, centers):
        return variable_clearance(centers, self.self_centers_,
                                  self.self_radii_)


def density_radii(samples, largest):
    """Radius of every self sample from its affinity density.

    The density is ``1 / (mean distance to the other samples)``, and the
    radius is ``largest * (density - min) / (max - min)``. Samples that would
    get zero receive three quarters of the smallest positive radius. When all
    densities are equal, every sample gets ``largest``.
    """
    n = len(samples)
    radii = np.full(n, float(largest))
    if n < 2:
        return radii
    total = np.empty(n)
    size = max(1, 2 ** 21 // n)
    for start in range(0, n, size):
        total[start:start + size] = cdist(samples[start:start + size],
                                          samples).sum(axis=1)
    mean = total / (n - 1)
    if mean.min() <= 0:
        return radii
    density = 1.0 / mean
    span = density.max() - density.min()
    if span <= 1e-12 * density.max():
        return radii
    radii = largest * (density - density.min()) / span
    positive = radii[radii > 0]
    radii[radii <= 0] = 0.75 * positive.min()
    return radii


def prune_contained(samples, radii):
    """Return the indices of self balls that are not inside another ball.

    Ball ``j`` is removed when ``distance(i, j) + radius_j <= radius_i`` for
    some other ball ``i``. Of two identical balls, the first is kept.
    """
    n = len(samples)
    rank = np.empty(n, dtype=int)
    rank[np.argsort(-radii, kind="stable")] = np.arange(n)
    contained = np.zeros(n, dtype=bool)
    size = max(1, 2 ** 21 // n)
    for start in range(0, n, size):
        rows = slice(start, start + size)
        inside = cdist(samples[rows], samples) + radii[rows, None] <= radii
        contained[rows] = (inside & (rank < rank[rows, None])).any(axis=1)
    return np.flatnonzero(~contained)
