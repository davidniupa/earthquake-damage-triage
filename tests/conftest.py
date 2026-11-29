"""Synthetic data with the real schema so the tests run without the DrivenData files."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gbm_quake.config import load_config
from gbm_quake.data import CATEGORICAL

LEVELS = {
    "land_surface_condition": list("tno"),
    "foundation_type": list("rwuih"),
    "roof_type": list("nqx"),
    "ground_floor_type": list("fxvzm"),
    "other_floor_type": list("qxjs"),
    "position": list("stjo"),
    "plan_configuration": list("dqu"),
    "legal_ownership_status": list("vawr"),
}
BINARY = [
    "has_superstructure_adobe_mud",
    "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag",
    "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick",
    "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber",
    "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered",
    "has_superstructure_rc_engineered",
    "has_superstructure_other",
    "has_secondary_use",
    "has_secondary_use_agriculture",
]


def make_synthetic(n: int = 900, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "geo_level_1_id": rng.integers(0, 12, n),
            "geo_level_2_id": rng.integers(0, 60, n),
            "geo_level_3_id": rng.integers(0, 300, n),
            "count_floors_pre_eq": rng.integers(1, 5, n),
            "age": rng.integers(0, 100, n),
            "area_percentage": rng.integers(1, 30, n),
            "height_percentage": rng.integers(2, 12, n),
        },
        index=pd.Index(rng.choice(10**6, n, replace=False), name="building_id"),
    )
    for c in CATEGORICAL:
        X[c] = rng.choice(LEVELS[c], n).astype(object)
    for c in BINARY:
        X[c] = rng.binomial(1, 0.3, n)
    X["count_families"] = rng.integers(0, 4, n)
    risk = (
        0.03 * X["age"]
        + 1.5 * X["has_superstructure_mud_mortar_stone"]
        - 2.0 * X["has_superstructure_rc_engineered"]
        + 0.4 * X["count_floors_pre_eq"]
        + 0.15 * (X["geo_level_1_id"] % 4)
        + rng.normal(0, 0.8, n)
    )
    y = pd.Series(
        np.digitize(risk, np.quantile(risk, [0.15, 0.6])) + 1, index=X.index, name="damage_grade"
    )
    return X, y


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic()


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def real_data(cfg):
    from gbm_quake.data import load_train

    if not (cfg.raw_dir / "train_values.csv").exists():
        pytest.skip("DrivenData CSVs not in data/raw")
    return load_train(cfg.raw_dir)
