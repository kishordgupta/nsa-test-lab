"""NSA with fuzzy rule detectors."""

from __future__ import annotations

import numpy as np

from .base_nsa import BaseNSA

__all__ = ["FuzzyNSA"]


class FuzzyNSA(BaseNSA):
    """Fuzzy-rule NSA.

    Detectors are rules such as "feature 3 is high and feature 7 is low",
    built from overlapping triangular fuzzy sets. A rule is kept when its
    truth value stays low for every self sample. Because each rule uses few
    features, the detectors are readable (see :meth:`rules`) and do not lose
    their reach as features are added.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of rules to keep.
    n_grid : int, optional (default=8)
        Fuzzy sets per feature.
    rule_size : int, optional (default=2)
        Conditions per rule, capped at the number of features.
    tolerance : float in (0, 1], optional (default=0.2)
        Highest truth value a rule may reach on a self sample.
    max_candidates : int or None, optional (default=None)
        Candidate budget; ``None`` uses ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible rule generation.

    Attributes
    ----------
    rule_features_ : ndarray of shape (n_detectors_, rule_size)
        Features used by each rule.
    rule_sets_ : ndarray of shape (n_detectors_, rule_size)
        Index of the fuzzy set required for each of those features.

    References
    ----------
    J. Gomez, F. Gonzalez and D. Dasgupta, "An immuno-fuzzy approach to
    anomaly detection," FUZZ-IEEE, 2003.
    """

    def __init__(self, contamination=0.1, n_detectors=128, n_grid=8,
                 rule_size=2, tolerance=0.2, max_candidates=None,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.n_grid = n_grid
        self.rule_size = rule_size
        self.tolerance = tolerance
        self.max_candidates = max_candidates

    def _truth(self, Z, features, sets):
        """Truth of each rule: the minimum of its memberships."""
        side = np.maximum(self.space_.high - self.space_.low, 1e-12)
        position = (Z - self.space_.low) / side * max(self.n_grid - 1, 1)
        truth = np.ones((len(Z), len(features)))
        for column in range(features.shape[1]):
            gap = np.abs(position[:, features[:, column]] - sets[:, column])
            truth = np.minimum(truth, np.maximum(1 - gap, 0))
        return truth

    def _fit_detectors(self, space, rng):
        d = space.n_features
        size = min(self.rule_size, d)
        budget = self.max_candidates or max(2000, 20 * self.n_detectors)
        features = np.sort(np.argsort(
            rng.uniform(size=(budget, d)), axis=1)[:, :size], axis=1)
        sets = rng.randint(self.n_grid, size=(budget, size))
        rules = np.unique(np.hstack([features, sets]), axis=0)
        rules = rules[rng.permutation(len(rules))]
        features, sets = rules[:, :size], rules[:, size:]

        highest = np.zeros(len(rules))
        for start in range(0, len(space.samples), 512):
            highest = np.maximum(highest, self._truth(
                space.samples[start:start + 512], features, sets).max(axis=0))
        tolerant = np.flatnonzero(highest <= self.tolerance)
        if not len(tolerant):
            raise ValueError("No detector survived negative selection. "
                             "Increase tolerance, n_grid or rule_size.")
        # Prefer rules next to self: they mark the boundary most sharply.
        order = np.argsort(-highest[tolerant], kind="stable")
        near = tolerant[order][:self.n_detectors // 2]
        rest = np.setdiff1d(tolerant, near)
        rest = rng.permutation(rest)[:self.n_detectors - len(near)]
        keep = np.r_[near, rest]
        self.rule_features_, self.rule_sets_ = features[keep], sets[keep]
        self.n_detectors_ = len(keep)

    def _score(self, Z):
        """Truth of the strongest rule above the tolerance."""
        out = np.empty(len(Z))
        for start in range(0, len(Z), 1024):
            truth = self._truth(Z[start:start + 1024], self.rule_features_,
                                self.rule_sets_)
            # The mean separates samples whose strongest rule ties.
            out[start:start + 1024] = (truth.max(axis=1) - self.tolerance
                                       + 1e-3 * truth.mean(axis=1) - 1e-3)
        return out

    def rules(self, feature_names=None):
        """Return the rules as text, with ranges in original units."""
        self._check_fitted()
        step = (self.space_.high - self.space_.low) / max(self.n_grid - 1, 1)
        offset, scale = self.scaler_.min_, self.scaler_.scale_
        lines = []
        for features, sets in zip(self.rule_features_, self.rule_sets_):
            parts = []
            for feature, index in zip(features, sets):
                center = self.space_.low[feature] + index * step[feature]
                low, high = ((value - offset[feature]) / scale[feature]
                             for value in (center - step[feature],
                                           center + step[feature]))
                name = (feature_names[feature] if feature_names is not None
                        else f"x{feature}")
                parts.append(f"{name} in ({low:.4g}, {high:.4g})")
            lines.append("IF " + " AND ".join(parts) + " THEN non-self")
        return lines
