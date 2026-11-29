"""SHAP on a holdout sample: importance, direction, interactions, archetypes."""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from gbm_quake.codebook import evidence_table
from gbm_quake.config import load_config
from gbm_quake.data import holdout_split, load_train
from gbm_quake.interpret import (
    agreement,
    archetypes,
    direction_table,
    importance_table,
    shap_values,
    to_original_columns,
    top_interactions,
)
from gbm_quake.models import GBMS
from gbm_quake.triage import triage_score


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def best_variant(cfg, name: str) -> str:
    for v in (f"{name}_tuned", f"{name}_default"):
        if (cfg.artifacts_dir / "models" / f"{v}.joblib").exists():
            return v
    raise FileNotFoundError(f"No fitted {name} model in artifacts/models; run run_benchmark.py")


def main() -> None:
    cfg = load_config()
    X, y = load_train(cfg.raw_dir)
    _, X_te, _, _ = holdout_split(X, y, cfg.test_size, cfg.seed)
    sample = X_te.sample(cfg.interpret["shap_sample"], random_state=cfg.seed)
    columns = list(X.columns)

    tables, totals = [], {}
    primary = None
    for name in GBMS:
        variant = best_variant(cfg, name)
        pipe = joblib.load(cfg.artifacts_dir / "models" / f"{variant}.joblib")
        log(f"SHAP {variant} on {len(sample)} holdout rows")
        values, names, Xm = shap_values(pipe, sample)
        agg = to_original_columns(values, names, columns)
        t = importance_table(agg, columns, variant)
        tables.append(t)
        totals[variant] = t[t["grade"] == "all"].set_index("feature")["mean_abs_shap"]
        if name == cfg.primary_model:
            primary = (variant, pipe, values, names, Xm)

    pd.concat(tables).to_csv(cfg.metrics_dir / "shap_importance.csv", index=False)
    agreement(totals).to_csv(cfg.metrics_dir / "shap_agreement.csv")

    variant, pipe, values, names, Xm = primary
    direction_table(values[:, :, 2], Xm, names).to_csv(
        cfg.metrics_dir / "shap_direction_grade3.csv", index=False
    )
    np.savez_compressed(
        cfg.artifacts_dir / "shap_primary.npz",
        values=values,
        X=Xm.astype(float).to_numpy(),
        names=np.asarray(names, dtype=object),
        variant=variant,
    )

    n_inter = cfg.interpret["interaction_sample"]
    log(f"SHAP interaction values ({variant}, {n_inter} rows)")
    top_interactions(pipe, sample.head(n_inter), class_index=2).to_csv(
        cfg.metrics_dir / "shap_interactions_grade3.csv", index=False
    )

    preds = np.load(cfg.artifacts_dir / "holdout_predictions.npz", allow_pickle=True)
    assert np.array_equal(preds["building_id"], X_te.index.to_numpy()), "holdout order mismatch"
    score = triage_score(preds[variant], cfg.anchors)
    archetypes(X_te, score).to_csv(cfg.metrics_dir / "archetypes.csv", index=False)
    evidence_table(X, y).to_csv(cfg.metrics_dir / "codebook_evidence.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
