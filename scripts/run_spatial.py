"""Random CV vs leave-regions-out CV (GroupKFold on geo_level_1_id), with and without the
location features."""

from __future__ import annotations

import json
import time

import pandas as pd

from gbm_quake.config import load_config
from gbm_quake.data import cv_splits, holdout_split, load_train, spatial_splits, structure_only
from gbm_quake.evaluate import classification_metrics, fit_predict_timed, summarize
from gbm_quake.models import make_model


def main() -> None:
    cfg = load_config()
    cfg.ensure_dirs()
    X, y = load_train(cfg.raw_dir)
    X_tr, _, y_tr, _ = holdout_split(X, y, cfg.test_size, cfg.seed)

    name = cfg.primary_model
    tuned_path = cfg.metrics_dir / "tuned_params.json"
    tuned = json.loads(tuned_path.read_text()) if tuned_path.exists() else {}
    params, variant = (tuned[name], "tuned") if name in tuned else (cfg.models[name], "default")

    schemes = {
        "random": cv_splits(y_tr, cfg.n_splits, cfg.seed),
        "spatial": spatial_splits(X_tr, cfg.n_splits, cfg.spatial_group),
    }
    feature_sets = {"all": X_tr, "structure-only": structure_only(X_tr)}

    rows = []
    for scheme, folds in schemes.items():
        for fset, Xf in feature_sets.items():
            for k, (tr, va) in enumerate(folds):
                proba, fit_s, _ = fit_predict_timed(
                    make_model(name, params, cfg.seed), Xf.iloc[tr], y_tr.iloc[tr], Xf.iloc[va]
                )
                m = classification_metrics(y_tr.iloc[va], proba, anchors=cfg.anchors)
                n_regions = X_tr[cfg.spatial_group].iloc[va].nunique()
                rows.append(
                    {
                        "model": f"{name}_{variant}",
                        "cv": scheme,
                        "features": fset,
                        "fold": k,
                        "test_regions": n_regions,
                        **m,
                    }
                )
                print(
                    f"[{time.strftime('%H:%M:%S')}] {scheme:7s} {fset:14s} fold {k}: "
                    f"acc {m['accuracy']:.4f} grade3 recall {m['grade3_recall']:.4f}",
                    flush=True,
                )

    folds_df = pd.DataFrame(rows)
    folds_df.to_csv(cfg.metrics_dir / "spatial_folds.csv", index=False)
    summary = summarize(folds_df.drop(columns="test_regions"), ["model", "cv", "features"])
    summary.to_csv(cfg.metrics_dir / "spatial_summary.csv", index=False)
    print(
        summary[
            [
                "cv",
                "features",
                "accuracy_mean",
                "accuracy_ci95",
                "macro_f1_mean",
                "grade3_recall_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
