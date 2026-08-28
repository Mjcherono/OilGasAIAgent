"""
models.py
---------
Model registry. Everything here takes (X, y) and returns something with a
.predict method, so the runner does not care what it is.

`constant` and `shipping_ols` are the two baselines that must appear on every
leaderboard. shipping_ols reproduces what calibration.py currently does in
production: ordinary least squares with environmental correction. If a new
model cannot beat it, there is no reason to deploy the new model.
"""

from __future__ import annotations
import numpy as np


class Constant:
    """Always predicts the training median. The floor everything must clear."""

    def fit(self, X, y):
        self.value = float(np.median(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value)


class ShippingOLS:
    """
    Approximates the deployed calibration path: linear fit on the sensor
    channels after the environmental terms are folded in as features.
    """

    def fit(self, X, y):
        A = np.hstack([np.asarray(X, dtype=float), np.ones((len(X), 1))])
        self.coef_, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
        return self

    def predict(self, X):
        A = np.hstack([np.asarray(X, dtype=float), np.ones((len(X), 1))])
        return A @ self.coef_


def build(name: str, params: dict | None = None):
    params = dict(params or {})

    if name == "constant":
        return Constant()
    if name == "shipping_ols":
        return ShippingOLS()

    if name == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(**{"alpha": 1.0, **params})

    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(**{
            "n_estimators": 60, "min_samples_leaf": 4,
            "n_jobs": -1, "random_state": 0, **params})

    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(**{
            "n_estimators": 60, "min_samples_leaf": 4,
            "n_jobs": -1, "random_state": 0, **params})

    if name == "hist_gbr":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(**{
            "max_iter": 200, "learning_rate": 0.1, "random_state": 0, **params})

    if name == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        return KNeighborsRegressor(**{"n_neighbors": 15, "n_jobs": -1, **params})

    raise ValueError(f"unknown model: {name}")


REGISTRY = ["constant", "shipping_ols", "ridge", "random_forest",
            "extra_trees", "hist_gbr", "knn"]
