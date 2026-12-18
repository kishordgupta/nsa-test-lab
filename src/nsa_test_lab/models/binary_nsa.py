"""Binary (string) negative selection."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["BinaryNSA"]


class BinaryNSA(BaseNSA):
    """Binary NSA with Hamming, r-contiguous-bits or r-chunk matching.

    Samples are encoded as bit strings with a thermometer code: each feature
    gets evenly spaced thresholds and one bit per threshold. Random strings
    that match a self string are discarded. The rest are detectors.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of detectors to keep.
    n_bits : int, optional (default=32)
        Approximate string length. Every feature gets at least three bits, so
        the string is longer when there are many features.
    r : int or None, optional (default=None)
        Matching threshold. For ``'hamming'``, the largest number of
        differing bits that still match. For ``'rcb'``, the number of
        consecutive equal bits that match. For ``'rchunk'``, the chunk
        length. ``None`` chooses a value that lets candidates survive.
    match_rule : {'hamming', 'rcb', 'rchunk'}, optional (default='hamming')
        Matching rule.
    max_candidates : int or None, optional (default=None)
        Candidate budget; ``None`` uses ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    detectors_ : ndarray of bool, shape (n_detectors_, n_bits_)
        Detector strings.
    chunk_starts_ : ndarray of shape (n_detectors_,)
        First bit of each detector's chunk; zero for the other rules.
    r_ : int
        Matching threshold in use.
    n_bits_ : int
        String length in use.

    Notes
    -----
    The score is the matching margin of the best detector plus, when it
    matches, the share of detectors that match.

    References
    ----------
    S. Forrest, A. S. Perelson, L. Allen and R. Cherukuri, "Self-nonself
    discrimination in a computer," IEEE Symposium on Security and Privacy,
    1994.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_bits=32, r=None,
                 match_rule="hamming", max_candidates=None,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.n_bits = n_bits
        self.r = r
        self.match_rule = match_rule
        self.max_candidates = max_candidates

    # -- encoding ---------------------------------------------------------
    def _encode(self, Z):
        per_feature = max(3, self.n_bits // Z.shape[1])
        # The outer thresholds sit just past the training range, so values
        # outside it get codes that no self sample has.
        levels = np.linspace(-1e-9, 1 + 1e-9, per_feature)
        return (Z[:, :, None] > levels).reshape(len(Z), -1)

    # -- matching ---------------------------------------------------------
    def _agreement(self, strings, detector, start):
        """Per-rule similarity, oriented so that larger means closer."""
        equal = strings == detector
        if self.match_rule == "hamming":
            return -np.count_nonzero(~equal, axis=1)
        if self.match_rule == "rchunk":
            return -np.count_nonzero(~equal[:, start:start + self.r_], axis=1)
        run = longest = np.zeros(len(strings), dtype=int)
        for column in equal.T:
            run = np.where(column, run + 1, 0)
            longest = np.maximum(longest, run)
        return longest

    def _margin(self, agreement):
        offset = {"hamming": getattr(self, "r_", 0), "rchunk": 0,
                  "rcb": -getattr(self, "r_", 0)}[self.match_rule]
        return agreement + offset + 0.5

    def _fit_detectors(self, space, rng):
        if self.match_rule not in ("hamming", "rcb", "rchunk"):
            raise ValueError("match_rule must be 'hamming', 'rcb' or "
                             f"'rchunk', got: {self.match_rule!r}")
        self_strings = np.unique(self._encode(space.samples), axis=0)
        self.n_bits_ = self_strings.shape[1]
        lowest = 0 if self.match_rule == "hamming" else 1
        if self.r is not None and not lowest <= self.r <= self.n_bits_:
            raise ValueError(f"r must be in [{lowest}, {self.n_bits_}] for "
                             f"match_rule={self.match_rule!r}, got: {self.r}")
        budget = self.max_candidates or max(2000, 20 * self.n_detectors)
        # Encoding random points yields only strings a sample could have.
        strings = np.unique(self._encode(space.sample(rng, budget)), axis=0)
        strings = strings[rng.permutation(len(strings))]
        self.r_ = (self.r if self.r is not None
                   else self._choose_r(strings, self_strings))
        starts = np.zeros(len(strings), dtype=int)
        if self.match_rule == "rchunk":
            starts = rng.randint(self.n_bits_ - self.r_ + 1,
                                 size=len(strings))
        detectors, kept = [], []
        for string, start in zip(strings, starts):
            closest = self._agreement(self_strings, string, start).max()
            if self._margin(closest) > 0:
                continue
            detectors.append(string)
            kept.append(start)
            if len(detectors) >= self.n_detectors:
                break
        if not detectors:
            raise ValueError(
                "No detector survived negative selection. For 'hamming' "
                "reduce r; for 'rcb' and 'rchunk' increase it.")
        self.detectors_ = np.asarray(detectors)
        self.chunk_starts_ = np.asarray(kept)
        self.n_detectors_ = len(detectors)

    def _choose_r(self, strings, self_strings):
        if self.match_rule == "rchunk":
            return min(self.n_bits_,
                       2 * max(3, self.n_bits // self.n_features_in_))
        closest = np.array([self._agreement(self_strings, s, 0).max()
                            for s in strings[:200]])
        if self.match_rule == "hamming":
            # Half of the candidates survive, up to one bit in twenty.
            return int(np.clip(-np.median(closest) - 1, 0,
                               max(1, self.n_bits_ // 20)))
        return int(min(np.quantile(closest, 0.25) + 1, self.n_bits_))

    def _score(self, Z):
        strings, inverse = np.unique(self._encode(Z), axis=0,
                                     return_inverse=True)
        best = np.full(len(strings), -np.inf)
        matches = np.zeros(len(strings))
        for detector, start in zip(self.detectors_, self.chunk_starts_):
            margin = self._margin(self._agreement(strings, detector, start))
            best = np.maximum(best, margin)
            matches += margin > 0
        return (best + matches / self.n_detectors_)[np.ravel(inverse)]
