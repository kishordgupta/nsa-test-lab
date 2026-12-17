"""Detector base class implementing the PyOD estimator contract.

The public surface (``decision_scores_``, ``threshold_``, ``labels_``,
``decision_function``, ``predict``, ``predict_proba``, ``predict_confidence``)
has the same meaning as in PyOD's ``BaseDetector``, so fitted detectors can be
used with PyOD utilities. It is an independent implementation: PyOD itself is
not a runtime dependency.
"""

from __future__ import annotations

from abc import ABCMeta, abstractmethod
from numbers import Real

import numpy as np
from scipy.special import erf
from scipy.stats import binom
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

__all__ = ["BaseDetector"]


class BaseDetector(BaseEstimator, metaclass=ABCMeta):
    """Abstract base class for all outlier detectors in this package.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Expected proportion of outliers, used to place ``threshold_`` on the
        training scores. An object with an ``eval(scores)`` method, such as a
        PyThresh thresholder, is also accepted.

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
        Scores of the training data. Higher is more abnormal.
    threshold_ : float
        Score above which a sample is labelled an outlier.
    labels_ : ndarray of shape (n_samples,)
        Training labels: 0 for inliers, 1 for outliers.
    """

    @abstractmethod
    def __init__(self, contamination=0.1):
        self.contamination = contamination

    @abstractmethod
    def fit(self, X, y=None):
        """Fit the detector and return ``self``."""

    @abstractmethod
    def decision_function(self, X):
        """Return raw anomaly scores of ``X``; higher is more abnormal."""

    # -- prediction -------------------------------------------------------
    def predict(self, X, return_confidence=False):
        """Return binary labels, where 1 marks an outlier.

        With ``return_confidence=True`` also return
        :meth:`predict_confidence`.
        """
        self._check_fitted()
        labels = self._apply_threshold(self.decision_function(X))
        if return_confidence:
            return labels, self.predict_confidence(X)
        return labels

    def predict_proba(self, X, method="linear", return_confidence=False):
        """Return an (n_samples, 2) array of inlier/outlier probabilities.

        ``method='linear'`` rescales scores by the training range;
        ``method='unify'`` uses the Gaussian scaling of Kriegel et al. (2011).
        """
        self._check_fitted()
        scores = self.decision_function(X)
        if method == "linear":
            low = self.decision_scores_.min()
            span = self.decision_scores_.max() - low
            outlier = (scores - low) / (span if span > 0 else 1.0)
        elif method == "unify":
            sigma = self._sigma if self._sigma > 0 else np.finfo(float).eps
            outlier = erf((scores - self._mu) / (sigma * np.sqrt(2)))
        else:
            raise ValueError(
                f"method must be 'linear' or 'unify', got {method!r}")
        outlier = np.clip(outlier, 0.0, 1.0)
        proba = np.column_stack([1.0 - outlier, outlier])
        if return_confidence:
            return proba, self.predict_confidence(X)
        return proba

    def predict_confidence(self, X):
        """Return how stable each prediction is under training resampling.

        Implements the Bayesian estimate of Perini et al. (2020).
        """
        self._check_fitted()
        scores = self.decision_function(X)
        n = len(self.decision_scores_)
        rank = np.searchsorted(np.sort(self.decision_scores_), scores,
                               side="right")
        posterior = (1 + rank) / (2 + n)
        rate = (self.contamination if isinstance(self.contamination, Real)
                else float(np.mean(self.labels_)))
        confidence = 1 - binom.cdf(n - int(n * rate), n, posterior)
        inlier = self._apply_threshold(scores) == 0
        confidence[inlier] = 1 - confidence[inlier]
        return confidence

    def fit_predict(self, X, y=None):
        """Fit the detector and return the training labels."""
        return self.fit(X, y).labels_

    # -- helpers for subclasses and PyOD utilities ------------------------
    def _predict_rank(self, X, normalized=False):
        """Rank of each sample's score relative to the training scores."""
        self._check_fitted()
        scores = self.decision_function(X)
        rank = np.searchsorted(np.sort(self.decision_scores_), scores)
        return rank / len(self.decision_scores_) if normalized else rank

    def _check_fitted(self):
        check_is_fitted(self, ["decision_scores_", "threshold_", "labels_"])

    def _check_contamination(self):
        value = self.contamination
        if hasattr(value, "eval"):
            return
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not 0.0 < value <= 0.5):
            raise ValueError(
                f"contamination must be in (0, 0.5], got: {value!r}")

    def _set_n_classes(self, y):
        self._classes = 2 if y is None else len(np.unique(y))

    def _apply_threshold(self, scores):
        return (scores > self.threshold_).astype(int)

    def _process_decision_scores(self):
        """Derive ``threshold_`` and ``labels_`` from ``decision_scores_``."""
        scores = self.decision_scores_
        if isinstance(self.contamination, Real):
            self.threshold_ = float(
                np.percentile(scores, 100 * (1 - self.contamination)))
            self.labels_ = self._apply_threshold(scores)
        else:
            self.labels_ = np.asarray(self.contamination.eval(scores),
                                      dtype=int)
            # Thresholders may rescale scores internally, so recover the cut
            # on the raw scale from the labels they returned.
            inliers = scores[self.labels_ == 0]
            self.threshold_ = float(
                inliers.max() if len(inliers)
                else np.nextafter(scores.min(), -np.inf))
        self._mu = float(np.mean(scores))
        self._sigma = float(np.std(scores))
        return self
