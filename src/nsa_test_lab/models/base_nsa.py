"""Template classes shared by every negative selection detector."""

from __future__ import annotations

import copy
import warnings
from numbers import Integral, Real

import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils import check_array, check_random_state

from ..utils.space import SelfSpace, select_uncovered, sphere_margin
from .base import BaseDetector

__all__ = ["BaseNSA", "BaseSphereNSA"]

_POSITIVE_INT = {
    "n_detectors", "max_candidates", "n_grid", "n_bits", "n_clusters",
    "n_estimators", "n_levels", "n_components", "leaf_size", "max_iter",
    "max_age", "optimization_iter", "population_size", "n_groups",
    "rule_size", "n_permutations", "chunk_size", "n_flies", "n_clones",
    "growth_steps", "batch_size",
}
_POSITIVE_REAL = {"radius", "cell_size"}
_NONNEGATIVE_REAL = {"self_radius", "sampling_margin"}
_UNIT_REAL = {"feature_subsample", "costimulation", "max_overlap",
              "target_coverage", "outlier_fraction", "tolerance", "subsample",
              "resolution"}


class BaseNSA(BaseDetector):
    """Template for detectors trained on self samples in a scaled box.

    Subclasses implement :meth:`_fit_detectors` and :meth:`_score`. The
    template validates input, scales features to [0, 1], generates the
    detectors, and sets the threshold.

    Every row passed to :meth:`fit` is treated as self (normal), unless the
    subclass sets ``_uses_labels`` and ``y`` marks the row with 1.

    Scores are signed matching margins: a positive score means the sample is
    recognised as non-self. Points outside the bounded feature box are
    non-self by definition. A score never depends on the rest of the batch.

    Parameters
    ----------
    calibration_folds : int or None, optional (default=5)
        Number of folds used to set ``threshold_``. Each training row is
        scored by detectors generated without its fold, so that
        :meth:`predict` flags about ``contamination`` of new normal samples.
        The detectors are generated once more for every fold. ``None``
        scores the training rows with the final detectors, as PyOD does:
        this is faster, but those rows score lower than new data, so
        :meth:`predict` flags more than ``contamination``.

    Attributes
    ----------
    decision_scores_ : ndarray of shape (n_samples,)
        Scores of the training rows. Higher is more abnormal. With
        ``calibration_folds``, each row is scored by detectors generated
        without it; otherwise by the final detectors.

    Notes
    -----
    The detectors and the scores of new data do not depend on
    ``calibration_folds``. It changes only ``decision_scores_``,
    ``threshold_``, ``labels_`` and what is derived from them.
    """

    #: Whether ``fit`` treats rows with ``y == 1`` as known non-self.
    _uses_labels = False
    #: Whether the detectors of each fold are kept, to keep learning online.
    _keeps_folds = False

    def __init__(self, contamination=0.1, self_radius=None,
                 sampling_margin=0.5, random_state=None, calibration_folds=5):
        super().__init__(contamination=contamination)
        self.self_radius = self_radius
        self.sampling_margin = sampling_margin
        self.random_state = random_state
        self.calibration_folds = calibration_folds

    # -- to implement -----------------------------------------------------
    def _fit_detectors(self, space, rng):
        """Generate detectors and store them as fitted attributes."""
        raise NotImplementedError

    def _score(self, Z):
        """Score scaled points ``Z``; positive means non-self."""
        raise NotImplementedError

    # -- public API -------------------------------------------------------
    def fit(self, X, y=None):
        """Generate detectors that tolerate the given self samples.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training samples, assumed to be representative normal data.
        y : array-like of shape (n_samples,), optional
            Ignored unless the detector is documented as semi-supervised, in
            which case 0 marks self and 1 marks known non-self.

        Returns
        -------
        self : object
        """
        self._reset()
        self._check_params()
        X = check_array(X, dtype=np.float64)
        self._set_n_classes(y)
        self.n_features_in_ = X.shape[1]
        rng = check_random_state(self.random_state)
        start = rng.get_state()

        nonself = self._nonself_mask(X, y)
        self.scaler_ = MinMaxScaler().fit(X[~nonself])
        Z = self.scaler_.transform(X)
        self.feature_indices_ = self._select_features(Z, nonself)
        Z = Z[:, self.feature_indices_]
        self.nonself_samples_ = Z[nonself]
        self.space_ = SelfSpace(Z[~nonself], self.self_radius,
                                self.sampling_margin)
        try:
            self._fit_detectors(self.space_, rng)
        except Exception:
            self._reset()
            raise
        self._calibrate(Z, self._held_out_scores(Z, nonself, rng, start))
        return self

    def decision_function(self, X):
        """Return anomaly scores; higher is more abnormal.

        Scores are signed margins in scaled feature space. They are positive
        for samples recognised as non-self.
        """
        return self._full_score(self._transform(X))

    def is_nonself(self, X):
        """Return True where a detector recognises the sample as non-self.

        This is the native negative-selection decision (score > 0). It does
        not use ``contamination`` or ``threshold_``, unlike :meth:`predict`.
        """
        return self.decision_function(X) > 0

    # -- internals --------------------------------------------------------
    def _calibrate(self, Z, held_out=None):
        """Set the threshold from ``held_out`` scores, or from those of ``Z``.
        """
        self.decision_scores_ = (self._full_score(Z) if held_out is None
                                 else held_out)
        self._process_decision_scores()

    def _held_out_scores(self, Z, nonself, rng, start):
        """Score each training row with detectors generated without it.

        The rows are split into folds. For each fold the detectors are
        generated again from the other rows, with the random draws, self
        radius and box of the final fit, so that only the missing rows
        differ. Returns ``None`` when the training scores must be used.
        """
        n_folds = min(self.calibration_folds or 0, int(np.sum(~nonself)))
        if n_folds < 2:
            return None
        fold = np.empty(len(Z), dtype=int)
        for rows in (np.flatnonzero(~nonself), np.flatnonzero(nonself)):
            fold[rng.permutation(rows)] = np.arange(len(rows)) % n_folds
        scores, twins = np.empty(len(Z)), []
        for index in range(n_folds):
            held = fold == index
            twin = self._twin(self.space_.subset(~held[~nonself]),
                              Z[nonself & ~held])
            replay = np.random.RandomState()
            replay.set_state(start)
            try:
                twin._fit_detectors(twin.space_, replay)
            except ValueError as error:
                warnings.warn(
                    "threshold_ is set on the training scores, because the "
                    f"detectors could not be generated for a fold: {error}",
                    UserWarning, stacklevel=3)
                return None
            scores[held] = twin._full_score(Z[held])
            twins.append(twin)
        if self._keeps_folds:
            self._fold_, self._twins_ = fold[~nonself], twins
        return scores

    def _twin(self, space, nonself_samples):
        """Return an unfitted copy that shares this detector's scaling."""
        twin = copy.copy(self)
        twin._reset()
        twin.n_features_in_ = self.n_features_in_
        twin.scaler_ = self.scaler_
        twin.feature_indices_ = self.feature_indices_
        twin.space_, twin.nonself_samples_ = space, nonself_samples
        return twin

    def _full_score(self, Z):
        outside = self.space_.outside(Z)
        score = np.asarray(self._score(Z), dtype=float)
        return np.where(outside > 0, np.maximum(score, outside), score)

    def _transform(self, X):
        self._check_fitted()
        X = check_array(X, dtype=np.float64)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but {type(self).__name__} "
                f"is expecting {self.n_features_in_} features as input")
        return self.scaler_.transform(X)[:, self.feature_indices_]

    def _nonself_mask(self, X, y):
        mask = np.zeros(len(X), dtype=bool)
        if self._uses_labels and y is not None:
            y = np.asarray(y).ravel()
            if len(y) != len(X):
                raise ValueError(
                    f"X and y have inconsistent lengths: {len(X)}, {len(y)}")
            if not np.isin(y, (0, 1)).all():
                raise ValueError("y must contain only 0 (self) and 1 "
                                 "(non-self)")
            mask = y == 1
            if mask.all():
                raise ValueError("y must mark at least one self sample (0)")
        return mask

    def _select_features(self, Z, nonself):
        return np.arange(Z.shape[1])

    def _reset(self):
        for name in list(vars(self)):
            if name.endswith("_") and not name.startswith("__"):
                delattr(self, name)

    def _check_params(self):
        self._check_contamination()
        folds = self.calibration_folds
        if folds is not None and (
                isinstance(folds, bool) or not isinstance(folds, Integral)
                or folds < 2):
            raise ValueError("calibration_folds must be None or an integer "
                             f"of at least 2, got: {folds!r}")
        for name, value in self.get_params(deep=False).items():
            if value is None:
                continue
            number = isinstance(value, Real) and not isinstance(value, bool)
            if name in _POSITIVE_INT:
                ok = number and isinstance(value, Integral) and value >= 1
                rule = "a positive integer"
            elif name in _POSITIVE_REAL:
                ok = number and np.isfinite(value) and value > 0
                rule = "a positive number"
            elif name in _NONNEGATIVE_REAL:
                ok = number and np.isfinite(value) and value >= 0
                rule = "a non-negative number"
            elif name in _UNIT_REAL:
                ok = number and 0 < value <= 1
                rule = "in (0, 1]"
            else:
                continue
            if not ok:
                raise ValueError(f"{name} must be {rule}, got: {value!r}")


class BaseSphereNSA(BaseNSA):
    """Template for detectors whose non-self detectors are hyperspheres.

    Subclasses implement :meth:`_generate` and return centers and radii. The
    score is ``max_j(radius_j - distance(x, center_j))``.

    Parameters
    ----------
    contamination : float in (0., 0.5], optional (default=0.1)
        Share of samples that :meth:`predict` should flag; places
        ``threshold_``.
    n_detectors : int, optional (default=128)
        Maximum number of detectors to keep.
    self_radius : float or None, optional (default=None)
        Radius around each self sample, in [0, 1]-scaled space, that
        detectors may not enter. ``None`` estimates it from the data.
    max_candidates : int or None, optional (default=None)
        Budget of candidate detectors. ``None`` uses
        ``max(2000, 20 * n_detectors)``.
    sampling_margin : float, optional (default=0.5)
        Expansion of the scaled training bounds on each side. Points beyond
        it are always scored as non-self.
    random_state : int, RandomState instance or None, optional (default=None)
        Seed for reproducible detector generation.

    Attributes
    ----------
    detectors_ : ndarray of shape (n_detectors_, n_features)
        Detector centers in scaled space.
    detector_radii_ : ndarray of shape (n_detectors_,)
        Detector radii.
    n_detectors_ : int
        Number of detectors kept.
    space_ : SelfSpace
        Scaled self samples, self radius and bounds.
    """

    def __init__(self, contamination=0.1, n_detectors=128, self_radius=None,
                 max_candidates=None, sampling_margin=0.5, random_state=None,
                 calibration_folds=5):
        super().__init__(contamination=contamination,
                         self_radius=self_radius,
                         sampling_margin=sampling_margin,
                         random_state=random_state,
                         calibration_folds=calibration_folds)
        self.n_detectors = n_detectors
        self.max_candidates = max_candidates

    def _generate(self, space, rng):
        """Return ``(centers, radii)`` of the mature detectors."""
        raise NotImplementedError

    def _fit_detectors(self, space, rng):
        centers, radii = self._generate(space, rng)
        self._set_detectors(centers, radii)

    def _set_detectors(self, centers, radii):
        if not len(centers):
            raise ValueError(
                "No detector survived negative selection. Reduce self_radius "
                "(or radius), or increase sampling_margin or max_candidates.")
        self.detectors_ = np.asarray(centers)
        self.detector_radii_ = np.asarray(radii)
        self.n_detectors_ = len(centers)

    def _score(self, Z):
        return sphere_margin(Z, self.detectors_, self.detector_radii_)

    @property
    def _budget(self):
        return self.max_candidates or max(2000, 20 * self.n_detectors)

    def _mature(self, space, centers, radii=None):
        """Keep tolerant candidates, in order, that add new coverage."""
        radii = space.clearance(centers) if radii is None else radii
        keep = select_uncovered(centers, radii, self.n_detectors)
        return centers[keep], radii[keep]
