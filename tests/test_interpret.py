import numpy as np
import pytest

from gbm_quake.interpret import (
    archetypes,
    direction_table,
    importance_table,
    shap_values,
    to_original_columns,
    top_interactions,
)
from gbm_quake.models import GBMS, make_model
from gbm_quake.triage import triage_score

SMALL = {
    "lightgbm": {"n_estimators": 15},
    "xgboost": {"n_estimators": 15},
    "catboost": {"iterations": 15},
}


@pytest.fixture(scope="module", params=GBMS)
def fitted(request, synthetic):
    X, y = synthetic
    return request.param, make_model(request.param, SMALL[request.param]).fit(X, y)


def test_shap_shape_and_additivity(fitted, synthetic):
    name, pipe = fitted
    X, _ = synthetic
    values, names, Xm = shap_values(pipe, X.head(50))
    assert values.shape == (50, len(names), 3)
    agg = to_original_columns(values, names, list(X.columns))
    assert agg.shape == (50, X.shape[1], 3)
    np.testing.assert_allclose(agg.sum(axis=1), values.sum(axis=1), atol=1e-6)
    table = importance_table(agg, list(X.columns), name)
    assert set(table["grade"]) == {1, 2, 3, "all"}


def test_direction_table_signs(synthetic):
    X, y = synthetic
    pipe = make_model("lightgbm", {"n_estimators": 60}).fit(X, y)
    values, names, Xm = shap_values(pipe, X)
    d = direction_table(values[:, :, 2], Xm, names).set_index("feature")
    # synthetic risk rises with mud-mortar stone and falls with engineered RC
    assert d.loc["has_superstructure_mud_mortar_stone", "direction"] > 0
    assert d.loc["has_superstructure_rc_engineered", "direction"] < 0
    assert d.loc["age", "direction"] > 0


def test_interactions_and_archetypes(synthetic):
    X, y = synthetic
    pipe = make_model("lightgbm", {"n_estimators": 15}).fit(X, y)
    pairs = top_interactions(pipe, X.head(40), top=5)
    assert len(pairs) >= 5 and (pairs["mean_abs_interaction"] >= 0).all()
    arch = archetypes(X, triage_score(pipe.predict_proba(X)))
    assert {"highest_risk_decile", "lowest_risk_decile", "all_buildings"} <= set(arch.columns)
