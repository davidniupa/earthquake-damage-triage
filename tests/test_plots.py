import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from gbm_quake import plots
from gbm_quake.evaluate import reliability_table, summarize
from gbm_quake.interpret import direction_table, importance_table, shap_values, to_original_columns
from gbm_quake.models import make_model
from gbm_quake.triage import triage_score


@pytest.fixture(scope="module")
def fitted(synthetic):
    X, y = synthetic
    pipe = make_model("lightgbm", {"n_estimators": 40}).fit(X, y)
    return X, y, pipe, pipe.predict_proba(X)


@pytest.fixture(autouse=True)
def _close():
    plots.apply_style()
    yield
    plt.close("all")


def test_data_and_model_figures(fitted):
    X, y, pipe, proba = fitted
    plots.class_distribution(y)
    folds = pd.DataFrame(
        [
            {
                "model": m,
                "fold": k,
                "accuracy": 0.7 + 0.01 * k,
                "macro_f1": 0.6,
                "fit_seconds": 2.0 + k,
            }
            for m in ["lightgbm_default", "random_forest", "majority"]
            for k in range(3)
        ]
    )
    plots.model_comparison(summarize(folds, ["model"]))
    plots.confusion(y, pipe.predict(X), "test")


def test_triage_figures(fitted):
    X, y, pipe, proba = fitted
    plots.triage_operating_curve(y, proba, (1, 50.5, 100), (33.3, 66.6), 0.9)
    plots.score_by_grade(y, triage_score(proba), (33.3, 66.6))
    plots.calibration(reliability_table(proba, y, n_bins=5), 0.02)


def test_spatial_figure():
    rows = [
        {
            "model": "m",
            "cv": cv,
            "features": f,
            "fold": k,
            "accuracy": 0.6 + 0.01 * k,
            "grade3_recall": 0.5,
        }
        for cv in ("random", "spatial")
        for f in ("all", "structure-only")
        for k in range(3)
    ]
    plots.spatial(summarize(pd.DataFrame(rows), ["model", "cv", "features"]))


def test_shap_figures(fitted):
    X, y, pipe, proba = fitted
    values, names, Xm = shap_values(pipe, X.head(200))
    agg = to_original_columns(values, names, list(X.columns))
    plots.shap_by_grade(importance_table(agg, list(X.columns), "lightgbm_default"), top=8)
    plots.shap_direction(direction_table(values[:, :, 2], Xm, names))
    plots.shap_beeswarm(values[:, :, 2], Xm.astype(float).to_numpy(), names, max_display=8)
    assert np.isfinite(values).all()
