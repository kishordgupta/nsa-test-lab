"""Negative selection on a relevant feature subset."""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import f_classif

from .v_detector import VDetector

__all__ = ["NSNAD"]


class NSNAD(VDetector):
    """Network-anomaly NSA with a relevant feature subset.

    Detector coverage falls quickly as features are added, so a subset is
    chosen first. With labels, features are ranked by how well they separate
    self from known non-self (ANOVA F). Without labels, features that repeat
    others (highest absolute correlation) are dropped one by one.

    Parameters
    ----------
    feature_subsample : float in (0, 1], optional (default=0.7)
        Share of features to keep, rounded up.

    Attributes
    ----------
    feature_indices_ : ndarray
        Columns of ``X`` that the detectors use.

    See :class:`~nsa_test_lab.models.v_detector.VDetector` for the others.

    References
    ----------
    N. Belhadj Aissa, M. Guerroumi and A. Derhab, "NSNAD: negative
    selection-based network anomaly detection approach with relevant feature
    subset," Neural Computing and Applications, 2020.
    """

    _uses_labels = True

    def __init__(self, contamination=0.1, n_detectors=128,
                 feature_subsample=0.7, self_radius=None, max_candidates=None,
                 sampling_margin=0.5, target_coverage=0.99, confidence=0.95,
                 random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination, n_detectors=n_detectors,
                         self_radius=self_radius,
                         max_candidates=max_candidates,
                         sampling_margin=sampling_margin,
                         target_coverage=target_coverage,
                         confidence=confidence, random_state=random_state,
                         calibration_folds=calibration_folds)
        self.feature_subsample = feature_subsample

    def _select_features(self, Z, nonself):
        d = Z.shape[1]
        keep = int(np.ceil(self.feature_subsample * d - 1e-9))
        if keep >= d:
            return np.arange(d)
        varying = Z.std(axis=0) > 1e-12
        if nonself.any():
            score = np.zeros(d)
            if varying.any():
                score[varying] = np.nan_to_num(
                    f_classif(Z[:, varying], nonself)[0],
                    nan=0.0, posinf=np.finfo(float).max)
            return np.sort(np.argsort(-score, kind="stable")[:keep])
        # Constant features carry no information about self; drop them first.
        order = list(np.flatnonzero(varying)) + list(np.flatnonzero(~varying))
        selected = np.array(order[:max(keep, int(varying.sum()))])
        if len(selected) > keep:
            correlation = np.abs(np.corrcoef(Z[:, selected].T))
            np.fill_diagonal(correlation, 0.0)
            alive = np.ones(len(selected), dtype=bool)
            while alive.sum() > keep:
                live = np.where(alive)[0]
                block = correlation[np.ix_(live, live)]
                # Of the most correlated pair, drop the more redundant one.
                i, j = np.unravel_index(block.argmax(), block.shape)
                drop = i if block[i].sum() >= block[j].sum() else j
                alive[live[drop]] = False
            selected = selected[alive]
        return np.sort(selected)
