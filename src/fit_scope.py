"""Pipeline input contract shared by development and the release evaluator."""

import hashlib

import numpy as np
from pandas import DataFrame
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def index_digest(index):
    return hashlib.sha256(np.asarray(index, dtype="<i8").tobytes()).hexdigest()


class FitScope(TransformerMixin, BaseEstimator):
    """Verify fit indices before any data-dependent transformation."""

    def __init__(self, allowed_ids, feature_names):
        self.allowed_ids = allowed_ids
        self.feature_names = feature_names

    def _check_features(self, frame):
        if not isinstance(frame, DataFrame):
            raise TypeError("fit scope requires a DataFrame carrying original row IDs")
        if "class" in frame.columns or tuple(frame.columns) != self.feature_names:
            raise ValueError("feature columns disagree with the approved feature list")

    def fit(self, X, y=None):
        self._check_features(X)
        if tuple(X.index) != self.allowed_ids or not X.index.is_unique:
            raise ValueError("fit rows disagree with the approved partition")
        if y is not None and (not hasattr(y, "index") or not y.index.equals(X.index)):
            raise ValueError("label row IDs disagree with fit row IDs")
        self.fit_count_ = len(X)
        self.fit_ids_sha256_ = index_digest(X.index)
        return self

    def transform(self, X):
        check_is_fitted(self, "fit_ids_sha256_")
        self._check_features(X)
        return X
