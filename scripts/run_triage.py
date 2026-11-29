"""Triage thresholds, calibration and confusion matrix on the holdout."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gbm_quake.config import load_config
from gbm_quake.data import load_train
from gbm_quake.evaluate import expected_calibration_error, predict_labels, reliability_table
from gbm_quake.triage import threshold_for_recall, to_band, triage_score

PAPER_TABLE1_POSITIONS = [124536, 112152, 93613, 204895, 37356]


def rule_row(rule: str, threshold, flagged: np.ndarray, y: np.ndarray) -> dict:
    pos = y == 3
    return {
        "rule": rule,
        "threshold": threshold,
        "flagged_share": flagged.mean(),
        "buildings_flagged": int(flagged.sum()),
        "grade3_recall": (flagged & pos).sum() / pos.sum(),
        "grade3_precision": (flagged & pos).sum() / max(flagged.sum(), 1),
        "grade3_missed": int((~flagged & pos).sum()),
    }


def main() -> None:
    cfg = load_config()
    preds = np.load(cfg.artifacts_dir / "holdout_predictions.npz", allow_pickle=True)
    variant = next(
        v for v in (f"{cfg.primary_model}_tuned", f"{cfg.primary_model}_default") if v in preds
    )
    proba, y = preds[variant], preds["y_test"]
    score = triage_score(proba, cfg.anchors)
    pred = predict_labels(proba)
    band = to_band(score, cfg.cuts)

    rows = [
        rule_row("Predicted grade 3 (argmax)", np.nan, pred == 3, y),
        rule_row(f"Band 3 (score >= {cfg.cuts[1]})", cfg.cuts[1], band == 3, y),
        rule_row(f"Band 2 or 3 (score >= {cfg.cuts[0]})", cfg.cuts[0], band >= 2, y),
    ]
    for target in (0.80, cfg.target_recall, 0.95):
        t = threshold_for_recall(score, y, target)
        rows.append(rule_row(f"Score threshold for {target:.0%} grade-3 recall", t, score >= t, y))
        t3 = threshold_for_recall(100 * proba[:, 2], y, target)
        rows.append(
            rule_row(
                f"P(grade 3) threshold for {target:.0%} grade-3 recall",
                t3 / 100,
                100 * proba[:, 2] >= t3,
                y,
            )
        )
    ops = pd.DataFrame(rows)
    ops.insert(0, "model", variant)
    ops.to_csv(cfg.metrics_dir / "triage_operating_points.csv", index=False)

    summary = {
        "model": variant,
        "holdout_buildings": len(y),
        "grade3_share": (y == 3).mean(),
        "ece_top_label": expected_calibration_error(proba, y),
        "band_vs_argmax_disagreement": (band != pred).mean(),
        "band_accuracy": (band == y).mean(),
        "argmax_accuracy": (pred == y).mean(),
        "grade3_under_triaged_argmax": ((y == 3) & (pred < 3)).mean() / (y == 3).mean(),
    }
    pd.Series(summary, name="value").rename_axis("metric").to_csv(
        cfg.metrics_dir / "triage_summary.csv"
    )

    reliability_table(proba, y).to_csv(cfg.metrics_dir / "calibration_reliability.csv", index=False)
    cm = pd.crosstab(pd.Series(y, name="true_grade"), pd.Series(pred, name="predicted_grade"))
    cm.to_csv(cfg.metrics_dir / "confusion_primary.csv")

    # Table 1 in the paper used row positions as IDs
    X, _ = load_train(cfg.raw_dir)
    where = {bid: i for i, bid in enumerate(preds["building_id"])}
    ex = []
    for pos in PAPER_TABLE1_POSITIONS:
        bid = X.index[pos]
        i = where[bid]
        ex.append(
            {
                "paper_table1_id": pos,
                "building_id": int(bid),
                "true_grade": int(y[i]),
                "predicted_grade": int(pred[i]),
                "triage_score": round(float(score[i]), 2),
                "band": int(band[i]),
            }
        )
    pd.DataFrame(ex).to_csv(cfg.metrics_dir / "triage_examples.csv", index=False)
    print(
        ops[["rule", "threshold", "flagged_share", "grade3_recall"]].round(3).to_string(index=False)
    )
    print(pd.Series(summary).to_string())


if __name__ == "__main__":
    main()
