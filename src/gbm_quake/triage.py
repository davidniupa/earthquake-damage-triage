"""Triage score = P1*1 + P2*50.5 + P3*100 (expected grade on a 1-100 scale)."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_ANCHORS = (1.0, 50.5, 100.0)
DEFAULT_CUTS = (33.3, 66.6)


def triage_score(proba, anchors=DEFAULT_ANCHORS) -> np.ndarray:
    proba = np.asarray(proba, dtype=float)
    return proba @ np.asarray(anchors, dtype=float)


def to_band(score, cuts=DEFAULT_CUTS) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    return 1 + (score >= cuts[0]).astype(int) + (score >= cuts[1]).astype(int)


def operating_curve(score, y_true, positive: int = 3, thresholds=None) -> pd.DataFrame:
    """Share of buildings flagged, recall and precision when flagging score >= t."""
    score = np.asarray(score, dtype=float)
    is_pos = np.asarray(y_true) == positive
    if thresholds is None:
        thresholds = np.linspace(0, 100, 1001)
    thresholds = np.asarray(thresholds, dtype=float)
    # sorted by descending score, the first n_flagged(t) buildings are the ones with score >= t
    cum_pos = np.concatenate([[0], np.cumsum(is_pos[np.argsort(-score, kind="stable")])])
    n_flagged = len(score) - np.searchsorted(np.sort(score), thresholds, side="left")
    tp = cum_pos[n_flagged]
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(n_flagged > 0, tp / np.maximum(n_flagged, 1), np.nan)
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "flagged_share": n_flagged / len(score),
            "recall": tp / max(is_pos.sum(), 1),
            "precision": precision,
        }
    )


def threshold_for_recall(score, y_true, target: float, positive: int = 3) -> float:
    """Highest threshold that still reaches the target recall."""
    score = np.asarray(score, dtype=float)
    pos_scores = np.sort(score[np.asarray(y_true) == positive])[::-1]
    if len(pos_scores) == 0:
        raise ValueError("no positive examples")
    k = int(np.ceil(target * len(pos_scores)))
    return float(pos_scores[k - 1])
