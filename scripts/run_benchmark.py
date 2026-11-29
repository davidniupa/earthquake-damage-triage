"""Tune, cross-validate, then score every model on the holdout.

Tuned params are saved to results/metrics/tuned_params.json and reused unless --retune is passed.
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from gbm_quake.config import load_config
from gbm_quake.data import cv_splits, holdout_split, load_train
from gbm_quake.evaluate import classification_metrics, fit_predict_timed, summarize
from gbm_quake.models import BASELINES, GBMS, make_model
from gbm_quake.tuning import tune


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--retune", action="store_true", help="rerun the Optuna search")
    ap.add_argument("--no-tune", action="store_true", help="default configs only")
    ap.add_argument("--models", nargs="*", help="subset of variants to run")
    args = ap.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    (cfg.artifacts_dir / "models").mkdir(exist_ok=True)
    X, y = load_train(cfg.raw_dir)
    X_tr, X_te, y_tr, y_te = holdout_split(X, y, cfg.test_size, cfg.seed)
    log(f"train {X_tr.shape}, holdout {X_te.shape}")

    # tuning uses an inner split of the training data only
    params_path = cfg.metrics_dir / "tuned_params.json"
    tuned: dict[str, dict] = {}
    if not args.no_tune:
        if params_path.exists() and not args.retune:
            tuned = json.loads(params_path.read_text())
            log(f"using saved tuned params from {params_path.name}")
        else:
            X_in, X_iv, y_in, y_iv = holdout_split(
                X_tr, y_tr, cfg.tuning["inner_val_size"], cfg.seed
            )
            summary = []
            for name in cfg.tuning["models"]:
                log(
                    f"tuning {name}: {cfg.tuning['n_trials']} trials / {cfg.tuning['timeout_s']} s cap"
                )
                res = tune(
                    name,
                    X_in,
                    y_in,
                    X_iv,
                    y_iv,
                    cfg.tuning["n_trials"],
                    cfg.tuning["timeout_s"],
                    cfg.tuning["max_rounds"],
                    cfg.tuning["early_stopping_rounds"],
                    cfg.seed,
                )
                tuned[name] = res.pop("params")
                summary.append(res)
                log(f"  {res}")
            params_path.write_text(json.dumps(tuned, indent=2))
            pd.DataFrame(summary).to_csv(cfg.metrics_dir / "tuning_summary.csv", index=False)

    variants: dict[str, tuple[str, dict]] = {}
    for name in GBMS:
        variants[f"{name}_default"] = (name, cfg.models[name])
        if name in tuned:
            variants[f"{name}_tuned"] = (name, tuned[name])
    for name in BASELINES:
        variants[name] = (name, cfg.models[name])
    if args.models:
        variants = {k: v for k, v in variants.items() if k in args.models}

    # CV inside the training portion
    folds = cv_splits(y_tr, cfg.n_splits, cfg.seed)
    rows = []
    for variant, (name, params) in variants.items():
        for k, (tr, va) in enumerate(folds):
            model = make_model(name, params, cfg.seed)
            proba, fit_s, pred_s = fit_predict_timed(
                model, X_tr.iloc[tr], y_tr.iloc[tr], X_tr.iloc[va]
            )
            m = classification_metrics(y_tr.iloc[va], proba, anchors=cfg.anchors)
            rows.append(
                {
                    "model": variant,
                    "fold": k,
                    **m,
                    "fit_seconds": fit_s,
                    "predict_ms_per_1k": 1000 * pred_s / len(va) * 1000,
                }
            )
            log(
                f"cv {variant} fold {k}: acc {m['accuracy']:.4f} macroF1 {m['macro_f1']:.4f} ({fit_s:.0f}s)"
            )
        _write_cv(rows, cfg)

    # holdout: fit on all of the training portion, score on the 20%
    out_path = cfg.artifacts_dir / "holdout_predictions.npz"
    preds = dict(np.load(out_path, allow_pickle=True)) if out_path.exists() else {}
    hold_rows = []
    for variant, (name, params) in variants.items():
        model = make_model(name, params, cfg.seed)
        proba, fit_s, pred_s = fit_predict_timed(model, X_tr, y_tr, X_te)
        m = classification_metrics(y_te, proba, anchors=cfg.anchors)
        hold_rows.append(
            {
                "model": variant,
                **m,
                "fit_seconds": fit_s,
                "predict_ms_per_1k": 1000 * pred_s / len(X_te) * 1000,
            }
        )
        preds[variant] = proba
        if name in GBMS:
            joblib.dump(model, cfg.artifacts_dir / "models" / f"{variant}.joblib", compress=3)
        log(f"holdout {variant}: acc {m['accuracy']:.4f} grade3 recall {m['grade3_recall']:.4f}")
    preds["y_test"] = y_te.to_numpy()
    preds["building_id"] = X_te.index.to_numpy()
    np.savez_compressed(out_path, **preds)
    _merge_csv(pd.DataFrame(hold_rows), cfg.metrics_dir / "holdout_metrics.csv")
    log("done")


def _merge_csv(new: pd.DataFrame, path) -> pd.DataFrame:
    # replace rows for the rerun models, keep the others
    if path.exists():
        old = pd.read_csv(path)
        new = pd.concat([old[~old["model"].isin(new["model"])], new], ignore_index=True)
    new.to_csv(path, index=False)
    return new


def _write_cv(rows, cfg) -> None:
    folds = _merge_csv(pd.DataFrame(rows), cfg.metrics_dir / "cv_folds.csv")
    summarize(folds, ["model"]).to_csv(cfg.metrics_dir / "cv_summary.csv", index=False)


if __name__ == "__main__":
    main()
