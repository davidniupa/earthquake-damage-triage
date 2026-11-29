import numpy as np
import pandas as pd
import pytest

from gbm_quake.data import CATEGORICAL, structure_only
from gbm_quake.models import (
    ALL_MODELS,
    GBMS,
    OneHotFrame,
    booster_of,
    make_model,
    transform_for_model,
)

SMALL = {
    "lightgbm": {"n_estimators": 20},
    "xgboost": {"n_estimators": 20},
    "catboost": {"iterations": 20},
    "random_forest": {"n_estimators": 20},
    "logistic_regression": {"max_iter": 500},
    "majority": {},
}


@pytest.mark.parametrize("name", ALL_MODELS)
def test_every_model_fits_and_predicts(name, synthetic):
    X, y = synthetic
    model = make_model(name, SMALL[name], seed=0).fit(X.iloc[:700], y.iloc[:700])
    proba = model.predict_proba(X.iloc[700:])
    assert proba.shape == (200, 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1, atol=1e-6)
    assert list(model.classes_) == [1, 2, 3]
    assert set(model.predict(X.iloc[700:])) <= {1, 2, 3}


@pytest.mark.parametrize("name", GBMS)
def test_gbms_work_without_location_features(name, synthetic):
    X, y = synthetic
    Xs = structure_only(X)
    make_model(name, SMALL[name]).fit(Xs, y).predict_proba(Xs)


@pytest.mark.parametrize("name", GBMS)
def test_booster_and_transform_are_exposed(name, synthetic):
    X, y = synthetic
    pipe = make_model(name, SMALL[name]).fit(X, y)
    assert booster_of(pipe) is not None
    assert len(transform_for_model(pipe, X.head())) == 5


def test_onehot_matches_get_dummies_and_handles_unseen(synthetic):
    X, _ = synthetic
    enc = OneHotFrame().fit(X)
    assert enc.columns_ == list(pd.get_dummies(X, columns=CATEGORICAL).columns)
    unseen = X.head(3).copy()
    unseen["roof_type"] = "zzz"
    out = enc.transform(unseen)
    assert list(out.columns) == enc.columns_
    assert not out.filter(like="roof_type_").to_numpy().any()


def test_seeded_models_are_reproducible(synthetic):
    X, y = synthetic
    a = make_model("lightgbm", SMALL["lightgbm"], seed=3).fit(X, y).predict_proba(X)
    b = make_model("lightgbm", SMALL["lightgbm"], seed=3).fit(X, y).predict_proba(X)
    np.testing.assert_array_equal(a, b)
