"""Candidate models. Every one takes the raw five-column configuration table and predicts
log(throughput); preprocessing lives inside the model so it is refitted in every validation fold.

The deployed family is `Hybrid`: a Ridge regression on log throughput with interaction terms learns the
overall trend, and gradient boosting learns the trend's residuals. Which feature groups it sees
(algorithm identity, algorithmic properties) is a constructor argument, so baseline and extended
models share exactly the same code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from .features import NUMERIC, PROP_NAMES, transform


class _Base(BaseEstimator, RegressorMixin):
    identity = True
    properties = True
    drop = ()

    def _algos(self, X):
        return sorted(X["algorithm"].unique())

    def features(self, X: pd.DataFrame) -> pd.DataFrame:
        return transform(X, self.algos_, getattr(self, "identity", True), getattr(self, "properties", True),
                         tuple(getattr(self, "drop", ())))

    def predict(self, X):
        return self.predict_features(self.features(X))


class NearestMeasured(_Base):
    """Baseline: copy the throughput of the closest measured configuration of the same algorithm."""

    properties = False

    def fit(self, X, y):
        self.algos_ = self._algos(X)
        F = self.features(X)
        self.scaler_ = StandardScaler().fit(F[NUMERIC])
        self.knn_ = KNeighborsRegressor(n_neighbors=1).fit(self._m(F), y)
        return self

    def _m(self, F):
        oh = F[[c for c in F.columns if c.startswith("is_")]].to_numpy()
        return np.column_stack([self.scaler_.transform(F[NUMERIC]), 50.0 * oh])

    def predict_features(self, F):
        return self.knn_.predict(self._m(F))


class TreeModel(_Base):
    """Random forest or gradient boosting on the engineered features."""

    def __init__(self, kind="hgb", raw=False, identity=True, properties=False):
        self.kind, self.raw, self.identity, self.properties = kind, raw, identity, properties

    def _m(self, X):
        if self.raw:  # reproduces the earlier notebook: raw size/threads, raw throughput target
            num = X[["initial_size", "threads", "update_rate"]].to_numpy(float)
            oh = np.column_stack([(X["algorithm"] == a).to_numpy(float) for a in self.algos_])
            return np.column_stack([num, (X["workload"] == 2).to_numpy(float), oh])
        return self.features(X).to_numpy()

    def fit(self, X, y):
        self.algos_ = self._algos(X)
        if self.kind == "rf":
            self.model_ = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        else:
            self.model_ = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42)
        self.model_.fit(self._m(X), np.exp(y) if self.raw else y)
        return self

    def predict(self, X):
        p = self.model_.predict(self._m(X))
        return np.log(np.maximum(p, 1e-6)) if self.raw else p


class LogLinear(_Base):
    """Ridge regression on log(throughput) with interaction terms.

    Size enters only linearly in log2 (plus interactions), which matches the data and keeps predictions
    sensible outside the training range. Every algorithm-describing column (identity one-hot and/or
    property flag) gets its own copy of the configuration terms, so it can change the slope of each trend.
    """

    def __init__(self, identity=True, properties=True, drop=(), alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)):
        self.identity, self.properties, self.drop, self.alphas = identity, properties, drop, alphas

    @staticmethod
    def _terms(F: pd.DataFrame) -> np.ndarray:
        s, t, u, ro, sk = (F[c].to_numpy() for c in NUMERIC)
        return np.column_stack([s, t, t * t, u, u * u, ro, sk,
                                s * t, s * t * t, s * u, s * ro, s * sk,
                                t * u, t * t * u, t * ro, t * t * ro, t * sk, u * sk, ro * sk])

    def _m(self, F):
        T = self._terms(F)
        T1 = np.column_stack([np.ones(len(T)), T])
        groups = [c for c in F.columns if c not in NUMERIC]
        return np.column_stack([T] + [F[[c]].to_numpy() * T1 for c in groups])

    def fit(self, X, y):
        self.algos_ = self._algos(X)
        M = self._m(self.features(X))
        self.scaler_ = StandardScaler().fit(M)
        self.model_ = RidgeCV(alphas=self.alphas).fit(self.scaler_.transform(M), y)  # alpha chosen on training data only
        return self

    def predict_features(self, F):
        return self.model_.predict(self.scaler_.transform(self._m(F)))


class Hybrid(_Base):
    """Ridge trend plus gradient boosting on what the trend leaves unexplained.

    target="log"   fits log(throughput)   (relative errors weigh the same at 0.03 and 300 Mops/s)
    target="log1p" fits log(1 + throughput), as in the earlier notebook
    """

    def __init__(self, identity=True, properties=True, drop=(), target="log", shrink=1.0):
        self.identity, self.properties, self.drop, self.target, self.shrink = identity, properties, drop, target, shrink

    def _to_t(self, y):
        return np.log1p(np.exp(y)) if self.target == "log1p" else y

    def _from_t(self, p):
        return np.log(np.maximum(np.expm1(p), 1e-6)) if self.target == "log1p" else p

    def fit(self, X, y):
        self.algos_ = self._algos(X)
        yt = self._to_t(np.asarray(y, float))
        self.trend_ = LogLinear(self.identity, self.properties, self.drop).fit(X, yt)
        F = self.features(X)
        resid = yt - self.trend_.predict_features(F)
        self.resid_ = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=4,
                                                    l2_regularization=1.0, random_state=42).fit(F.to_numpy(), resid)
        self.columns_ = list(F.columns)
        return self

    def predict_features(self, F):
        F = F[self.columns_]
        return self._from_t(self.trend_.predict_features(F) + self.shrink * self.resid_.predict(F.to_numpy()))


CANDIDATES = {
    "Nearest measured configuration (baseline)": lambda: NearestMeasured(),
    "Random forest, raw inputs and target (earlier notebook)": lambda: TreeModel("rf", raw=True),
    "Random forest, log features and target": lambda: TreeModel("rf"),
    "Gradient boosting, log features and target": lambda: TreeModel("hgb"),
    "Ridge only (log-linear with interactions)": lambda: LogLinear(identity=True, properties=False),
    "Ridge + gradient boosting, Model A (identity)": lambda: Hybrid(identity=True, properties=False),
    "Ridge + gradient boosting, Model B (identity + properties)": lambda: Hybrid(identity=True, properties=True),
}

# Feature-set experiment: same architecture, same folds, only the inputs differ.
FEATURE_SETS = {
    "D: configuration only": dict(identity=False, properties=False),
    "A: configuration + identity (baseline)": dict(identity=True, properties=False),
    "B: configuration + identity + properties (extended)": dict(identity=True, properties=True),
    "C: configuration + properties, no identity": dict(identity=False, properties=True),
    "A with log1p target (earlier notebook's transform)": dict(identity=True, properties=False, target="log1p"),
}
