"""Negative-selection-based self-adaptive classifier."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["NSSAC"]

# Boxes that still hold both classes at this depth are left to self.
_DEEPEST = 40


class NSSAC(BaseNSA):
    """Self-adaptive classifier with hyper-rectangular detectors.

    Detectors are boxes, generated without random candidates. The unit box
    of the scaled features is tested and divided again and again: a box
    that holds self samples together with non-self samples is split in half
    along every feature, a box without self samples becomes a detector, and
    a box that holds only self samples is left to self. The size of the
    detectors therefore adapts to the data: they are large in empty regions
    and small where self and non-self meet.

    ``y`` may be passed to :meth:`fit`, with 0 for self and 1 for known
    non-self.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    self_radius : float or None, optional (default=None)
        Sets the default of ``max_depth``. ``None`` estimates it from the
        data.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    max_depth : int or None, optional (default=None)
        Number of times a box that holds only self samples is split before
        it is left to self. ``None`` splits until the side of a box is at
        most twice the self radius.
    random_state : int, RandomState instance or None, optional (default=None)
        Accepted for a uniform interface; the detector is deterministic.

    Attributes
    ----------
    self_boxes_ : ndarray of shape (n_self_boxes_, n_features)
        Centres of the boxes left to self, in scaled space.
    self_box_sizes_ : ndarray of shape (n_self_boxes_,)
        Half of the side of each of those boxes.
    n_self_boxes_ : int
        Number of boxes left to self.
    max_depth_ : int
        Depth in use for boxes that hold only self samples.

    Notes
    -----
    The paper trains a classifier on every class, so a box with samples of
    one class only is left to that class at any size. With self samples
    alone that rule would produce no detector. A box that holds only self
    samples is therefore split ``max_depth`` times first, and the boxes
    without samples that this leaves behind are detectors.

    One split of a box makes ``2 ** n_features`` boxes, too many to list.
    The detectors are all boxes inside the unit box that are not left to
    self, so only the self boxes are stored and a sample is recognised when
    it is in none of them. For the same reason adjacent detectors are not
    merged, which would not change what they recognise.

    Only the detector set of the self class is built. The paper builds one
    set per class and has rules for samples that several sets or no set
    recognise; with self and non-self alone these do not arise.

    The score is the distance to the nearest self box, and inside one, the
    negative distance to its nearest face.

    References
    ----------
    S. N. S. Fakhari and A. M. E. Moghadam, "NSSAC: Negative selection-based
    self adaptive classifier," INISTA, 2011.
    """

    _uses_labels = True

    def __init__(self, contamination=0.1, self_radius=None,
                 sampling_margin=0.5, max_depth=None, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.max_depth = max_depth

    def _fit_detectors(self, space, rng):
        self.max_depth_ = int(self.max_depth or np.clip(np.ceil(
            -np.log2(2 * max(space.self_radius, 1e-12))), 1, 12))
        samples, nonself = space.samples, self.nonself_samples_
        inside = ((nonself >= 0) & (nonself <= 1)).all(axis=1)
        centers, sizes = [], []
        stack = [(np.full(space.n_features, 0.5), 0.5,
                  np.arange(len(samples)), np.flatnonzero(inside), 0)]
        while stack:
            center, half, own, other, depth = stack.pop()
            limit = _DEEPEST if len(other) else self.max_depth_
            if depth >= limit:
                centers.append(center)
                sizes.append(half)
                continue
            upper = samples[own] > center
            corners, member = np.unique(upper, axis=0, return_inverse=True)
            member = np.ravel(member)
            other_upper = nonself[other] > center
            for index, corner in enumerate(corners):
                stack.append((
                    center + np.where(corner, half / 2, -half / 2), half / 2,
                    own[member == index],
                    other[(other_upper == corner).all(axis=1)], depth + 1))
        self.self_boxes_ = np.asarray(centers)
        self.self_box_sizes_ = np.asarray(sizes)
        self.n_self_boxes_ = len(centers)

    def _score(self, Z):
        out = np.empty(len(Z))
        size = max(1, 2 ** 21 // self.self_boxes_.size)
        for start in range(0, len(Z), size):
            gap = (np.abs(Z[start:start + size, None, :] - self.self_boxes_)
                   - self.self_box_sizes_[:, None])
            outside = np.linalg.norm(np.maximum(gap, 0), axis=2)
            signed = np.where(outside > 0, outside, gap.max(axis=2))
            out[start:start + size] = signed.min(axis=1)
        return out
