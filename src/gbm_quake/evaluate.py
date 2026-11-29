from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

from .data import CLASSES
from .triage import DEFAULT_ANCHORS, triage_score


def predict_labels(proba, classes=CLASSES) -> np.ndarray:
    return np.asarray(classes)[np.argmax(np.asarray(proba), axis=1)]


def expected_calibration_error(proba, y_true, classes=CLASSES, n_bins: int = 15) -> float:
    """Top-label ECE with equal-width bins."""
    proba = np.asarray(proba, dtype=float)
    conf = proba.max(axis=1)
    correct = predict_labels(proba, classes) == np.asarray(y_true)
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def multiclass_brier(proba, y_true, classes=CLASSES) -> float:
    onehot = (np.asarray(y_true)[:, None] == np.asarray(classes)[None, :]).astype(float)
    return float(np.mean(np.sum((np.asarray(proba) - onehot) ** 2, axis=1)))


def reliability_table(proba, y_true, classes=CLASSES, n_bins: int = 10) -> pd.DataFrame:
    proba, y_true = np.asarray(proba, dtype=float), np.asarray(y_true)
    rows = []
    for k, c in enumerate(classes):
        p, hit = proba[:, k], (y_true == c)
        bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
        for b in range(n_bins):
            m = bins == b
            if m.sum() >= 20:
                rows.append(
                    {
                        "grade": c,
                        "bin": b,
                        "mean_predicted": p[m].mean(),
                        "observed_rate": hit[m].mean(),
                        "n": int(m.sum()),
                    }
                )
    return pd.DataFrame(rows)


def classification_metrics(y_true, proba, classes=CLASSES, anchors=DEFAULT_ANCHORS) -> dict:
    y_true = np.asarray(y_true)
    proba = np.clip(np.asarray(proba, dtype=float), 0, 1)
    proba = proba / proba.sum(axis=1, keepdims=True)  # float32 rounding
    pred = predict_labels(proba, classes)
    score = triage_score(proba, anchors)
    labels = list(classes)
    constant_score = np.ptp(score) == 0
    return {
        "accuracy": accuracy_score(y_true, pred),  # = micro-F1
        "macro_f1": f1_score(y_true, pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, pred, average="weighted", labels=labels, zero_division=0),
        "grade3_recall": recall_score(y_true, pred, labels=[3], average="macro", zero_division=0),
        "grade3_precision": precision_score(
            y_true, pred, labels=[3], average="macro", zero_division=0
        ),
        "severe_errors": int(np.sum(np.abs(pred - y_true) == 2)),  # 1 <-> 3
        "qwk": cohen_kappa_score(y_true, pred, weights="quadratic"),
        "spearman_score": np.nan if constant_score else stats.spearmanr(score, y_true).statistic,
        "pearson_score": np.nan if constant_score else stats.pearsonr(score, y_true).statistic,
        "log_loss": log_loss(y_true, proba, labels=labels),
        "brier": multiclass_brier(proba, y_true, classes),
        "ece": expected_calibration_error(proba, y_true, classes),
    }


def fit_predict_timed(model, X_train, y_train, X_test):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    t1 = time.perf_counter()
    proba = model.predict_proba(X_test)
    t2 = time.perf_counter()
    return proba, t1 - t0, t2 - t1


def summarize(df: pd.DataFrame, by: list[str], level: float = 0.95) -> pd.DataFrame:
    """Mean and t-based CI half-width for each numeric column."""
    num = [c for c in df.select_dtypes("number").columns if c not in by and c != "fold"]
    g = df.groupby(by, sort=False)[num]
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    half = sd / np.sqrt(n) * stats.t.ppf(0.5 + level / 2, np.maximum(n - 1, 1))
    out = mean.add_suffix("_mean").join(half.add_suffix("_ci95"))
    ordered = [c for col in num for c in (f"{col}_mean", f"{col}_ci95")]
    return out[ordered].reset_index()
