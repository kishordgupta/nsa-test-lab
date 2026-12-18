"""Shared behaviour of detectors that keep learning after ``fit``."""

from __future__ import annotations

import numpy as np
from sklearn.utils import check_array

from ..utils.space import SelfSpace

__all__ = ["OnlineMixin"]


class OnlineMixin:
    """Adds :meth:`partial_fit` to a detector.

    The feature scaling and the self radius are frozen by the first
    :meth:`fit`, so scores stay comparable over time. Subclasses implement
    :meth:`_update`.

    With ``calibration_folds``, the detectors of every fold are kept and
    updated as well, so the fitted object holds that many more copies of the
    detectors and of the self samples.
    """

    _keeps_folds = True

    def partial_fit(self, X, y=None):
        """Learn from new samples without starting over.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New samples.
        y : array-like of shape (n_samples,), optional
            0 for self and 1 for confirmed non-self. ``None`` means all rows
            are self.

        Returns
        -------
        self : object

        Notes
        -----
        ``decision_scores_``, ``labels_`` and ``threshold_`` are recomputed on
        all self samples seen so far. With ``calibration_folds``, each fold's
        detectors learn the new rows of the other folds, and every self
        sample is scored by the detectors that have not seen it. Calling this
        before :meth:`fit` is the same as calling :meth:`fit`.
        """
        if not hasattr(self, "space_"):
            return self.fit(X, y)
        Z = self._transform(X)
        mask = np.zeros(len(Z), dtype=bool)
        if y is not None:
            y = np.asarray(y).ravel()
            if len(y) != len(Z) or not np.isin(y, (0, 1)).all():
                raise ValueError("y must contain one 0 or 1 per row of X")
            mask = y == 1
        fresh_self, fresh_nonself = Z[~mask], Z[mask]
        if len(fresh_self):
            self.space_ = SelfSpace(
                check_array(np.vstack([self.space_.samples, fresh_self])),
                self.space_.self_radius, self.sampling_margin)
        self.nonself_samples_ = np.vstack([self.nonself_samples_,
                                           fresh_nonself])
        self._update(self.space_, fresh_self, fresh_nonself)
        self._calibrate(self.space_.samples,
                        self._update_folds(fresh_self, fresh_nonself))
        return self

    def _update_folds(self, fresh_self, fresh_nonself):
        """Teach each fold the new rows of the others; score the rest.

        Returns the held-out score of every self sample, or ``None`` when
        no fold detectors were kept by :meth:`fit`.
        """
        twins = getattr(self, "_twins_", None)
        if twins is None or self.calibration_folds is None:
            # Folds that miss an update can never be used again.
            vars(self).pop("_twins_", None)
            return None
        fresh_fold = (len(self._fold_) + np.arange(len(fresh_self))) % len(
            twins)
        self._fold_ = np.r_[self._fold_, fresh_fold]
        samples = self.space_.samples
        scores = np.empty(len(samples))
        for index, twin in enumerate(twins):
            held = self._fold_ == index
            twin.space_ = self.space_.subset(~held)
            twin.nonself_samples_ = np.vstack([twin.nonself_samples_,
                                               fresh_nonself])
            twin._update(twin.space_, fresh_self[fresh_fold != index],
                         fresh_nonself)
            scores[held] = twin._full_score(samples[held])
        return scores

    def _update(self, space, fresh_self, fresh_nonself):
        raise NotImplementedError
