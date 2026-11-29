"""Draw results/figures/ from the saved results. Figures with missing inputs are skipped."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from gbm_quake import plots
from gbm_quake.config import load_config
from gbm_quake.data import load_train
from gbm_quake.triage import triage_score


def main() -> None:
    cfg = load_config()
    cfg.ensure_dirs()
    plots.apply_style()
    m, out = cfg.metrics_dir, cfg.figures_dir

    def save(fig, name: str) -> None:
        fig.savefig(out / f"{name}.png")
        plt.close(fig)
        print(f"wrote {name}.png")

    def have(*paths) -> bool:
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            print(f"skip: missing {missing}")
        return not missing

    _, y = load_train(cfg.raw_dir)
    save(plots.class_distribution(y), "class_distribution")

    if have(m / "cv_summary.csv"):
        save(plots.model_comparison(pd.read_csv(m / "cv_summary.csv")), "model_comparison")

    preds_path = cfg.artifacts_dir / "holdout_predictions.npz"
    if have(preds_path, m / "triage_summary.csv"):
        preds = np.load(preds_path, allow_pickle=True)
        summary = pd.read_csv(m / "triage_summary.csv", index_col="metric")["value"]
        variant = summary["model"]
        proba, y_te = preds[variant], preds["y_test"]
        pred = np.asarray([1, 2, 3])[proba.argmax(axis=1)]
        save(
            plots.triage_operating_curve(y_te, proba, cfg.anchors, cfg.cuts, cfg.target_recall),
            "triage_operating_curve",
        )
        save(
            plots.score_by_grade(y_te, triage_score(proba, cfg.anchors), cfg.cuts),
            "triage_score_by_grade",
        )
        save(
            plots.calibration(
                pd.read_csv(m / "calibration_reliability.csv"), float(summary["ece_top_label"])
            ),
            "calibration",
        )
        save(
            plots.confusion(y_te, pred, f"{plots.model_name(variant)}: holdout confusion matrix"),
            "confusion_matrix",
        )

    if have(m / "spatial_summary.csv"):
        save(plots.spatial(pd.read_csv(m / "spatial_summary.csv")), "spatial_generalization")

    if have(m / "shap_importance.csv", m / "shap_direction_grade3.csv"):
        imp = pd.read_csv(m / "shap_importance.csv")
        primary = imp["model"][imp["model"].str.startswith(cfg.primary_model)].iloc[0]
        save(plots.shap_by_grade(imp[imp["model"] == primary]), "shap_importance_by_grade")
        save(
            plots.shap_direction(pd.read_csv(m / "shap_direction_grade3.csv")),
            "shap_direction_grade3",
        )

    shap_path = cfg.artifacts_dir / "shap_primary.npz"
    if have(shap_path):
        s = np.load(shap_path, allow_pickle=True)
        save(
            plots.shap_beeswarm(s["values"][:, :, 2], s["X"], list(s["names"])),
            "shap_beeswarm_grade3",
        )


if __name__ == "__main__":
    main()
