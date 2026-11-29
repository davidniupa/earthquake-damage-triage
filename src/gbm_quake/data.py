from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

TARGET = "damage_grade"
CLASSES = (1, 2, 3)
CATEGORICAL = [
    "land_surface_condition",
    "foundation_type",
    "roof_type",
    "ground_floor_type",
    "other_floor_type",
    "position",
    "plan_configuration",
    "legal_ownership_status",
]
GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]

_FILES = ("train_values.csv", "train_labels.csv")


def load_train(raw_dir: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    # row order fixes the stratified split, so keep it identical to the original notebook
    raw_dir = Path(raw_dir)
    missing = [f for f in _FILES if not (raw_dir / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {missing} in {raw_dir}. Download them from DrivenData; see data/README.md."
        )
    values = pd.read_csv(raw_dir / "train_values.csv", index_col="building_id")
    labels = pd.read_csv(raw_dir / "train_labels.csv", index_col="building_id")
    df = values.join(labels, how="inner")
    for c in CATEGORICAL:
        df[c] = df[c].astype(object)
    return df.drop(columns=TARGET), df[TARGET]


def structure_only(X: pd.DataFrame) -> pd.DataFrame:
    return X.drop(columns=[c for c in GEO if c in X.columns])


def holdout_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2, seed: int = 42):
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def cv_splits(
    y: pd.Series, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))


def spatial_splits(
    X: pd.DataFrame, n_splits: int = 5, group_col: str = "geo_level_1_id"
) -> list[tuple[np.ndarray, np.ndarray]]:
    # test folds only contain regions that are not in the training folds
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(np.zeros(len(X)), groups=X[group_col].to_numpy()))
