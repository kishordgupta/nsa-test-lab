"""Multiple negative selection: a negative and a positive detector set."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA
from .binary_nsa import BinaryNSA

__all__ = ["MNSA"]


class MNSA(BaseNSA):
    """Multiple NSA: a positive detector set confirms each alarm.

    Samples are bit strings matched by r-contiguous bits. Random candidate
    strings that match no self string form the negative detector set, as in
    the classic algorithm. Candidates that do match a self string are kept as
    well and form the positive set, which supplies the second signal
    (co-stimulation) that an operator would otherwise give:

    ============  ============  =================================
    Negative set  Positive set  Result
    ============  ============  =================================
    matches       silent        confirmed detection (level 2)
    matches       matches       unconfirmed detection (level 1)
    silent        any           no detection (level 0)
    ============  ============  =================================

    Only a confirmed detection has a positive score. An unconfirmed one
    scores below zero but above no detection. :meth:`detection_level` returns
    the three levels.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum size of the negative detector set.
    n_positive : int or None, optional (default=None)
        Maximum size of the positive detector set. ``None`` uses a tenth of
        ``n_detectors``; the paper suggests one positive detector for every
        5 to 15 negative ones.
    n_bits : int, optional (default=32)
        Approximate string length. Every feature gets at least three bits.
    r : int or None, optional (default=None)
        Number of consecutive equal bits that match. ``None`` chooses a
        value that lets candidates survive.
    max_candidates : int or None, optional (default=None)
        Candidate budget; ``None`` uses ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    detectors_ : ndarray of bool, shape (n_detectors_, n_bits_)
        Negative detector strings.
    positive_detectors_ : ndarray of bool, shape (n_positive_, n_bits_)
        Positive detector strings.
    n_detectors_, n_positive_ : int
        Sizes of the two sets.
    r_ : int
        Matching threshold in use.
    n_bits_ : int
        String length in use.

    Notes
    -----
    Real-valued features are turned into bit strings with the thermometer
    code of :class:`~nsa_test_lab.models.binary_nsa.BinaryNSA`. The paper
    uses strings of 12 bits with ``r = 10``.

    References
    ----------
    M. E. Pamukov and V. K. Poulkov, "Multiple negative selection algorithm:
    Improving detection error rates in IoT intrusion detection systems,"
    IDAACS, 2017.
    """

    match_rule = "rcb"
    _encode = BinaryNSA._encode
    _agreement = BinaryNSA._agreement
    _margin = BinaryNSA._margin
    _choose_r = BinaryNSA._choose_r

    def __init__(self, contamination=0.1, n_detectors=128, n_positive=None,
                 n_bits=32, r=None, max_candidates=None, sampling_margin=0.5,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.n_positive = n_positive
        self.n_bits = n_bits
        self.r = r
        self.max_candidates = max_candidates

    def _fit_detectors(self, space, rng):
        self_strings = np.unique(self._encode(space.samples), axis=0)
        self.n_bits_ = self_strings.shape[1]
        if self.r is not None and not 1 <= self.r <= self.n_bits_:
            raise ValueError(f"r must be in [1, {self.n_bits_}], "
                             f"got: {self.r}")
        budget = self.max_candidates or max(2000, 20 * self.n_detectors)
        strings = np.unique(self._encode(space.sample(rng, budget)), axis=0)
        strings = strings[rng.permutation(len(strings))]
        self.r_ = (self.r if self.r is not None
                   else self._choose_r(strings, self_strings))
        n_positive = self.n_positive or max(1, self.n_detectors // 10)
        negative, positive = [], []
        for string in strings:
            if (len(negative) >= self.n_detectors
                    and len(positive) >= n_positive):
                break
            closest = self._agreement(self_strings, string, 0).max()
            matches_self = self._margin(closest) > 0
            chosen, limit = ((positive, n_positive) if matches_self
                             else (negative, self.n_detectors))
            if len(chosen) < limit:
                chosen.append(string)
        if not negative:
            raise ValueError("No detector survived negative selection. "
                             "Increase r.")
        self.detectors_ = np.asarray(negative)
        self.positive_detectors_ = np.asarray(positive).reshape(
            -1, self.n_bits_)
        self.n_detectors_ = len(negative)
        self.n_positive_ = len(positive)

    def _signals(self, Z):
        """Margins of the negative and of the positive set, per sample."""
        strings, inverse = np.unique(self._encode(Z), axis=0,
                                     return_inverse=True)
        negative = np.full(len(strings), -np.inf)
        matches = np.zeros(len(strings))
        for detector in self.detectors_:
            margin = self._margin(self._agreement(strings, detector, 0))
            negative = np.maximum(negative, margin)
            matches += margin > 0
        negative = negative + matches / self.n_detectors_
        positive = np.full(len(strings), -np.inf)
        for detector in self.positive_detectors_:
            positive = np.maximum(positive, self._margin(
                self._agreement(strings, detector, 0)))
        inverse = np.ravel(inverse)
        return negative[inverse], positive[inverse]

    def _score(self, Z):
        negative, positive = self._signals(Z)
        unconfirmed = (negative > 0) & (positive > 0)
        # Without a match the negative margin is at most -0.5, so an
        # unconfirmed detection ranks between none and a confirmed one.
        share = np.where(unconfirmed, positive, 0.0) / np.where(
            unconfirmed, positive + negative, 1.0)
        return np.where(unconfirmed, -0.5 * share, negative)

    def detection_level(self, X):
        """Return 2 for confirmed, 1 for unconfirmed and 0 for no detection.

        Samples outside the bounded feature box are confirmed detections.
        """
        Z = self._transform(X)
        negative, positive = self._signals(Z)
        level = np.where(negative > 0, np.where(positive > 0, 1, 2), 0)
        return np.where(self.space_.outside(Z) > 0, 2, level)
