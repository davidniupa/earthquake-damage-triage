"""Optuna search. Each trial uses early stopping and is scored by validation log loss
(the triage score uses the probabilities, so that's what we optimize)."""

from __future__ import annotations

import time
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from xgboost import XGBClassifier

from .data import CATEGORICAL
from .models import OneHotFrame, lightgbm_threads


def _space(trial: optuna.Trial, name: str) -> dict[str, Any]:
    lr = trial.suggest_float("learning_rate", 0.02, 0.3, log=True)
    if name == "lightgbm":
        return {
            "learning_rate": lr,
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if name == "xgboost":
        return {
            "learning_rate": lr,
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
        }
    if name == "catboost":
        return {
            "learning_rate": lr,
            "depth": trial.suggest_int("depth", 4, 10),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.1, 10, log=True),
        }
    raise ValueError(name)


def _fit_early_stopped(name, params, Xtr, ytr, Xva, yva, max_rounds, patience, seed):
    """Returns (validation log loss, best number of rounds)."""
    if name == "lightgbm":
        m = lgb.LGBMClassifier(
            n_estimators=max_rounds,
            n_jobs=lightgbm_threads(),
            random_state=seed,
            verbose=-1,
            **params,
        )
        m.fit(
            Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(patience, verbose=False)]
        )
        return m.best_score_["valid_0"]["multi_logloss"], m.best_iteration_
    if name == "xgboost":
        m = XGBClassifier(
            n_estimators=max_rounds,
            early_stopping_rounds=patience,
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            **params,
        )
        m.fit(Xtr, ytr - 1, eval_set=[(Xva, yva - 1)], verbose=False)
        return m.best_score, m.best_iteration + 1
    if name == "catboost":
        m = CatBoostClassifier(
            iterations=max_rounds,
            loss_function="MultiClass",
            early_stopping_rounds=patience,
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
            **params,
        )
        m.fit(
            Xtr, ytr, cat_features=[c for c in CATEGORICAL if c in Xtr.columns], eval_set=(Xva, yva)
        )
        return m.get_best_score()["validation"]["MultiClass"], m.get_best_iteration() + 1
    raise ValueError(name)


def tune(
    name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_trials: int,
    timeout_s: float,
    max_rounds: int = 3000,
    patience: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    if name in ("lightgbm", "xgboost"):
        enc = OneHotFrame().fit(X_train)
        Xtr, Xva = enc.transform(X_train), enc.transform(X_val)
    else:
        Xtr, Xva = X_train, X_val
    ytr, yva = np.asarray(y_train), np.asarray(y_val)
    rounds: dict[int, int] = {}

    def objective(trial):
        loss, best_rounds = _fit_early_stopped(
            name, _space(trial, name), Xtr, ytr, Xva, yva, max_rounds, patience, seed
        )
        rounds[trial.number] = int(best_rounds)
        return loss

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout_s)
    best = dict(study.best_params)
    if name == "lightgbm":
        best["subsample_freq"] = 1
    best["iterations" if name == "catboost" else "n_estimators"] = rounds[study.best_trial.number]
    return {
        "model": name,
        "params": best,
        "best_val_log_loss": float(study.best_value),
        "trials_completed": len(study.trials),
        "search_seconds": round(time.perf_counter() - t0, 1),
    }
