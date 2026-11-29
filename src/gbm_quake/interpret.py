"""SHAP helpers. Values are always shaped (rows, features, classes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import Pool
from scipy import stats
from sklearn.pipeline import Pipeline

from .codebook import feature_label
from .data import CATEGORICAL
from .models import CatBoostNative, booster_of, transform_for_model


def _as_nfk(values) -> np.ndarray:
    # older shap versions return a list with one array per class
    if isinstance(values, list):
        return np.stack(values, axis=-1)
    return np.asarray(values)


def shap_values(pipe: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Returns SHAP values, feature names and the transformed X."""
    Xm = transform_for_model(pipe, X)
    if isinstance(pipe.named_steps["model"], CatBoostNative):
        cb = booster_of(pipe)
        cats = [c for c in CATEGORICAL if c in Xm.columns]
        raw = cb.get_feature_importance(Pool(Xm, cat_features=cats), type="ShapValues")
        values = np.transpose(raw[:, :, :-1], (0, 2, 1))  # (n, k, f+1) -> (n, f, k)
    else:
        values = _as_nfk(shap.TreeExplainer(booster_of(pipe)).shap_values(Xm.astype(float)))
    return values, list(Xm.columns), Xm


def to_original_columns(values: np.ndarray, names: list[str], columns: list[str]) -> np.ndarray:
    """Sum one-hot SHAP columns back into their source feature."""
    out = np.zeros((values.shape[0], len(columns), values.shape[2]))
    index = {c: i for i, c in enumerate(columns)}
    for j, n in enumerate(names):
        parent = n if n in index else next(c for c in CATEGORICAL if n.startswith(f"{c}_"))
        out[:, index[parent], :] += values[:, j, :]
    return out


def importance_table(values: np.ndarray, columns: list[str], model: str) -> pd.DataFrame:
    mean_abs = np.abs(values).mean(axis=0)  # (f, k)
    df = pd.DataFrame(mean_abs, columns=[1, 2, 3])
    df["all"] = df.sum(axis=1)
    df.insert(0, "feature", columns)
    long = df.melt(id_vars="feature", var_name="grade", value_name="mean_abs_shap")
    long.insert(0, "model", model)
    long["label"] = long["feature"].map(feature_label)
    return long


def agreement(importances: dict[str, pd.Series]) -> pd.DataFrame:
    names = list(importances)
    out = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            out.loc[a, b] = stats.spearmanr(
                importances[a], importances[b].loc[importances[a].index]
            ).statistic
    return out


def direction_table(values_k: np.ndarray, Xm: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Binary features: mean SHAP when present minus absent. Numeric: Spearman(value, SHAP)."""
    rows = []
    for j, n in enumerate(names):
        x = Xm.iloc[:, j].astype(float).to_numpy()
        s = values_k[:, j]
        binary = set(np.unique(x)) <= {0.0, 1.0}
        row = {"feature": n, "label": feature_label(n), "mean_abs_shap": np.abs(s).mean()}
        if binary:
            present = x == 1
            row.update(
                kind="binary",
                prevalence=present.mean(),
                shap_if_present=s[present].mean() if present.any() else np.nan,
                shap_if_absent=s[~present].mean() if (~present).any() else np.nan,
            )
            row["direction"] = row["shap_if_present"] - row["shap_if_absent"]
        else:
            rho = stats.spearmanr(x, s).statistic if np.ptp(x) > 0 else np.nan
            row.update(
                kind="numeric",
                prevalence=np.nan,
                shap_if_present=np.nan,
                shap_if_absent=np.nan,
                direction=rho,
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def top_interactions(
    pipe: Pipeline, X: pd.DataFrame, class_index: int = 2, top: int = 15
) -> pd.DataFrame:
    Xm = transform_for_model(pipe, X).astype(float)
    inter = shap.TreeExplainer(booster_of(pipe)).shap_interaction_values(Xm)
    inter = np.stack(inter, axis=-1) if isinstance(inter, list) else np.asarray(inter)
    m = np.abs(inter[..., class_index]).mean(axis=0)  # (f, f)
    names = list(Xm.columns)
    iu = np.triu_indices(len(names), k=1)
    pairs = pd.DataFrame(
        {
            "feature_a": np.asarray(names)[iu[0]],
            "feature_b": np.asarray(names)[iu[1]],
            "mean_abs_interaction": 2 * m[iu],
        }
    )  # the matrix splits each effect over (i, j) and (j, i)
    pairs = pairs.nlargest(top, "mean_abs_interaction", keep="all").reset_index(drop=True)
    pairs["label_a"] = pairs["feature_a"].map(feature_label)
    pairs["label_b"] = pairs["feature_b"].map(feature_label)
    return pairs


ARCHETYPE_TRAITS = {
    "Building age (median years)": lambda X: X["age"].median(),
    "Floors (mean)": lambda X: X["count_floors_pre_eq"].mean(),
    "Families living in building (mean)": lambda X: X["count_families"].mean(),
    "Superstructure: mud-mortar stone": lambda X: X["has_superstructure_mud_mortar_stone"].mean(),
    "Superstructure: adobe/mud": lambda X: X["has_superstructure_adobe_mud"].mean(),
    "Superstructure: timber": lambda X: X["has_superstructure_timber"].mean(),
    "Superstructure: cement-mortar brick": lambda X: X[
        "has_superstructure_cement_mortar_brick"
    ].mean(),
    "Superstructure: RC (engineered or not)": lambda X: (
        X[["has_superstructure_rc_engineered", "has_superstructure_rc_non_engineered"]]
        .max(axis=1)
        .mean()
    ),
    "Foundation: mud-mortar stone/brick (code r)": lambda X: (X["foundation_type"] == "r").mean(),
    "Foundation: reinforced concrete (code i)": lambda X: (X["foundation_type"] == "i").mean(),
    "Roof: reinforced concrete (code x)": lambda X: (X["roof_type"] == "x").mean(),
    "Ground floor: cement/RC (code v)": lambda X: (X["ground_floor_type"] == "v").mean(),
    "Upper floor: none / single-storey (code j)": lambda X: (X["other_floor_type"] == "j").mean(),
}


def archetypes(X: pd.DataFrame, score: np.ndarray, quantile: float = 0.1) -> pd.DataFrame:
    hi = X[score >= np.quantile(score, 1 - quantile)]
    lo = X[score <= np.quantile(score, quantile)]
    return pd.DataFrame(
        [
            {
                "trait": t,
                "highest_risk_decile": f(hi),
                "lowest_risk_decile": f(lo),
                "all_buildings": f(X),
            }
            for t, f in ARCHETYPE_TRAITS.items()
        ]
    )
