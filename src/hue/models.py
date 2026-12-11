"""Model registry: regressors, naive forecasting baselines and search spaces.

Learned models are wrapped in a Pipeline whose first step is the
preprocessor, so imputation, scaling and encoding are fitted only on the
training part of each (outer and inner) fold.
"""
from __future__ import annotations

import importlib.util

import numpy as np
from scipy.stats import loguniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class ColumnForecast(BaseEstimator, RegressorMixin):
    """Naive forecast that returns one feature column (e.g. the value 24 h earlier).

    Missing values fall back to the training mean. Used as the reference that
    every learned model must beat (forecast skill).
    """

    def __init__(self, column: str = "lag_24h"):
        self.column = column

    def fit(self, X, y):
        self.fallback_ = float(np.mean(y))
        return self

    def predict(self, X):
        return X[self.column].fillna(self.fallback_).to_numpy()


class SubsampledInContext(BaseEstimator, RegressorMixin):
    """Wrap an in-context foundation model (e.g. TabPFN) and cap its context size.

    The training fold is randomly subsampled to ``max_train`` rows, which become
    the model's context at prediction time. No hyper-parameters are tuned.
    """

    def __init__(self, estimator=None, max_train: int = 10_000, random_state: int = 42):
        self.estimator = estimator
        self.max_train = max_train
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if len(y) > self.max_train:
            idx = np.random.default_rng(self.random_state).choice(len(y), self.max_train,
                                                                  replace=False)
            X, y = X[idx], y[idx]
        self.n_context_ = len(y)
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))


def make_preprocessor(numeric: list[str], nominal: list[str]) -> ColumnTransformer:
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    return ColumnTransformer([("num", num, numeric), ("cat", cat, nominal)])


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def registry(seed: int, horizon: int = 24, quick: bool = False,
             tabpfn_max_train: int = 10_000) -> dict:
    """name -> (estimator, param_distributions). Missing optional libraries are skipped."""
    trees = [100] if quick else [200, 400, 800]
    models = {
        f"naive_lag{horizon}h": (ColumnForecast(f"lag_{horizon}h"), {}),
        "naive_same_hour_7d": (ColumnForecast("same_hour_mean_7d"), {}),
        "dummy_mean": (DummyRegressor(strategy="mean"), {}),
        "ridge": (Ridge(), {"model__alpha": loguniform(1e-3, 1e3)}),
        "random_forest": (RandomForestRegressor(n_estimators=100 if quick else 300,
                                                random_state=seed, n_jobs=1), {
            "model__max_depth": [None, 12, 24],
            "model__min_samples_leaf": [1, 5, 20],
            "model__max_features": ["sqrt", 0.5, 1.0],
        }),
        "mlp": (MLPRegressor(early_stopping=True, max_iter=100 if quick else 300,
                             random_state=seed), {
            "model__hidden_layer_sizes": [(64,), (128,), (128, 64)],
            "model__alpha": loguniform(1e-5, 1e-2),
            "model__learning_rate_init": loguniform(1e-4, 1e-2),
        }),
    }
    if _installed("xgboost"):
        from xgboost import XGBRegressor
        models["xgboost"] = (XGBRegressor(random_state=seed, n_jobs=1, tree_method="hist"), {
            "model__n_estimators": trees,
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__max_depth": [4, 6, 8],
            "model__min_child_weight": [1, 5, 20],
            "model__subsample": [0.7, 1.0],
            "model__colsample_bytree": [0.7, 1.0],
        })
    if _installed("lightgbm"):
        from lightgbm import LGBMRegressor
        models["lightgbm"] = (LGBMRegressor(random_state=seed, n_jobs=1, verbose=-1), {
            "model__n_estimators": trees,
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__num_leaves": [31, 63, 127],
            "model__min_child_samples": [20, 50, 200],
            "model__subsample": [0.7, 1.0],
            "model__subsample_freq": [1],
            "model__colsample_bytree": [0.7, 1.0],
        })
    if _installed("catboost"):
        from catboost import CatBoostRegressor
        models["catboost"] = (CatBoostRegressor(random_seed=seed, verbose=0, thread_count=1,
                                                allow_writing_files=False), {
            "model__iterations": [100] if quick else [300, 600],
            "model__learning_rate": loguniform(0.01, 0.3),
            "model__depth": [4, 6, 8],
            "model__l2_leaf_reg": [1, 3, 10],
        })
    if _installed("tabpfn"):
        from tabpfn import TabPFNRegressor
        models["tabpfn"] = (SubsampledInContext(TabPFNRegressor(random_state=seed),
                                                max_train=tabpfn_max_train,
                                                random_state=seed), {})
    return models


def is_naive(estimator) -> bool:
    return isinstance(estimator, ColumnForecast)


def make_pipeline_for(estimator, numeric: list[str], nominal: list[str]):
    if is_naive(estimator):
        return clone(estimator)
    return Pipeline([("prep", make_preprocessor(numeric, nominal)),
                     ("model", clone(estimator))])
