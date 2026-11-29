from __future__ import annotations

import os
import platform
import subprocess
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .data import CATEGORICAL, GEO

GBMS = ("lightgbm", "xgboost", "catboost")
BASELINES = ("majority", "logistic_regression", "random_forest")
ALL_MODELS = GBMS + BASELINES


@cache
def lightgbm_threads() -> int:
    # on Apple Silicon LightGBM is noticeably faster on the performance cores only
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        try:
            out = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            return int(out.strip())
        except (OSError, ValueError, subprocess.CalledProcessError):
            pass
    return os.cpu_count() or 1


def _present(columns, X: pd.DataFrame) -> list[str]:
    return [c for c in columns if c in X.columns]


class OneHotFrame(TransformerMixin, BaseEstimator):
    """pd.get_dummies with the columns fixed at fit time (unseen categories -> all zeros)."""

    def fit(self, X: pd.DataFrame, y=None):
        self.categorical_ = _present(CATEGORICAL, X)
        self.columns_ = list(pd.get_dummies(X, columns=self.categorical_).columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.get_dummies(X, columns=self.categorical_)
        return out.reindex(columns=self.columns_, fill_value=False)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class ZeroBasedLabels(ClassifierMixin, BaseEstimator):
    """XGBoost needs labels 0..k-1."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, **fit_params):
        self.classes_ = np.unique(y)
        self.estimator_ = clone(self.estimator).fit(
            X, np.searchsorted(self.classes_, y), **fit_params
        )
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CatBoostNative(ClassifierMixin, BaseEstimator):
    def __init__(self, params: dict[str, Any] | None = None, seed: int = 42):
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, **fit_params):
        self.cat_features_ = _present(CATEGORICAL, X)
        self.model_ = CatBoostClassifier(
            loss_function="MultiClass",
            random_seed=self.seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
            **(self.params or {}),
        )
        self.model_.fit(X, np.asarray(y), cat_features=self.cat_features_, **fit_params)
        self.classes_ = np.asarray(self.model_.classes_).astype(int)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _logit_categoricals(X: pd.DataFrame) -> list[str]:
    return _present([*CATEGORICAL, "geo_level_1_id"], X)


def _logit_numerics(X: pd.DataFrame) -> list[str]:
    skip = set(CATEGORICAL) | set(GEO)
    return [c for c in X.columns if c not in skip]


def make_model(name: str, params: dict[str, Any] | None = None, seed: int = 42) -> Pipeline:
    # location IDs stay numeric for the tree models; CatBoost gets the raw categoricals
    p = dict(params or {})
    if name == "lightgbm":
        steps = [
            ("prep", OneHotFrame()),
            (
                "model",
                LGBMClassifier(random_state=seed, verbose=-1, n_jobs=lightgbm_threads(), **p),
            ),
        ]
    elif name == "xgboost":
        xgb = XGBClassifier(
            tree_method="hist", eval_metric="mlogloss", random_state=seed, n_jobs=-1, **p
        )
        steps = [("prep", OneHotFrame()), ("model", ZeroBasedLabels(xgb))]
    elif name == "catboost":
        steps = [("prep", "passthrough"), ("model", CatBoostNative(params=p, seed=seed))]
    elif name == "random_forest":
        rf = RandomForestClassifier(random_state=seed, n_jobs=-1, **p)
        steps = [("prep", OneHotFrame()), ("model", rf)]
    elif name == "logistic_regression":
        prep = ColumnTransformer(
            [
                ("cat", OneHotEncoder(handle_unknown="ignore"), _logit_categoricals),
                ("num", StandardScaler(), _logit_numerics),
            ]
        )
        steps = [("prep", prep), ("model", LogisticRegression(random_state=seed, **p))]
    elif name == "majority":
        steps = [("prep", "passthrough"), ("model", DummyClassifier(strategy="prior"))]
    else:
        raise ValueError(f"Unknown model {name!r}; choose from {ALL_MODELS}")
    return Pipeline(steps)


def booster_of(pipe: Pipeline):
    m = pipe.named_steps["model"]
    if isinstance(m, ZeroBasedLabels):
        return m.estimator_
    if isinstance(m, CatBoostNative):
        return m.model_
    return m


def transform_for_model(pipe: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    prep = pipe.named_steps["prep"]
    return X if prep == "passthrough" else prep.transform(X)
