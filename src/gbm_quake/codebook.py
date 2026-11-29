"""Readable feature names.

The categorical values are obfuscated letters. Some can be decoded from how often they co-occur
with the named has_superstructure_* flags; each decoded code has a rule that
tests/test_real_data.py checks. Everything else keeps its letter.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .data import CATEGORICAL

FEATURE_LABELS: dict[str, str] = {
    "geo_level_1_id": "Region (geo level 1)",
    "geo_level_2_id": "Sub-region (geo level 2)",
    "geo_level_3_id": "Locality (geo level 3)",
    "count_floors_pre_eq": "Number of floors",
    "age": "Building age (years)",
    "area_percentage": "Footprint area (normalized)",
    "height_percentage": "Height (normalized)",
    "count_families": "Families living in building",
    "has_superstructure_adobe_mud": "Superstructure: adobe/mud",
    "has_superstructure_mud_mortar_stone": "Superstructure: mud-mortar stone",
    "has_superstructure_stone_flag": "Superstructure: stone",
    "has_superstructure_cement_mortar_stone": "Superstructure: cement-mortar stone",
    "has_superstructure_mud_mortar_brick": "Superstructure: mud-mortar brick",
    "has_superstructure_cement_mortar_brick": "Superstructure: cement-mortar brick",
    "has_superstructure_timber": "Superstructure: timber",
    "has_superstructure_bamboo": "Superstructure: bamboo",
    "has_superstructure_rc_non_engineered": "Superstructure: RC, non-engineered",
    "has_superstructure_rc_engineered": "Superstructure: RC, engineered",
    "has_superstructure_other": "Superstructure: other",
    "has_secondary_use": "Has secondary use",
    "has_secondary_use_agriculture": "Secondary use: agriculture",
    "has_secondary_use_hotel": "Secondary use: hotel",
    "has_secondary_use_rental": "Secondary use: rental",
    "has_secondary_use_institution": "Secondary use: institution",
    "has_secondary_use_school": "Secondary use: school",
    "has_secondary_use_industry": "Secondary use: industry",
    "has_secondary_use_health_post": "Secondary use: health post",
    "has_secondary_use_gov_office": "Secondary use: government office",
    "has_secondary_use_use_police": "Secondary use: police",
    "has_secondary_use_other": "Secondary use: other",
    "land_surface_condition": "Land surface condition",
    "foundation_type": "Foundation type",
    "roof_type": "Roof type",
    "ground_floor_type": "Ground floor type",
    "other_floor_type": "Upper floor type",
    "position": "Position",
    "plan_configuration": "Plan configuration",
    "legal_ownership_status": "Legal ownership status",
}

RC_FLAGS = ["has_superstructure_rc_engineered", "has_superstructure_rc_non_engineered"]


@dataclass(frozen=True)
class InferredCode:
    column: str
    code: str
    label: str
    evidence: str  # column in evidence_table
    min_share: float


INFERRED: list[InferredCode] = [
    InferredCode("foundation_type", "r", "mud-mortar stone/brick", "mud_mortar_stone", 0.80),
    InferredCode("foundation_type", "i", "reinforced concrete", "rc_any", 0.50),
    InferredCode("foundation_type", "u", "cement-mortar masonry", "cement_mortar_brick", 0.50),
    InferredCode("foundation_type", "w", "timber/bamboo", "timber", 0.50),
    InferredCode("roof_type", "x", "reinforced concrete", "rc_any", 0.50),
    InferredCode("ground_floor_type", "v", "cement/RC", "cement_or_rc", 0.80),
    InferredCode("other_floor_type", "s", "reinforced concrete", "rc_any", 0.50),
    InferredCode("other_floor_type", "j", "none (single-storey)", "single_storey", 0.99),
]
_INFERRED_LOOKUP = {(c.column, c.code): c for c in INFERRED}


def code_label(column: str, code: str) -> str:
    base = FEATURE_LABELS.get(column, column)
    inf = _INFERRED_LOOKUP.get((column, code))
    return f"{base}: {inf.label} (inferred, code {code})" if inf else f"{base}: {code}"


def feature_label(feature: str) -> str:
    if feature in FEATURE_LABELS:
        return FEATURE_LABELS[feature]
    for col in CATEGORICAL:
        prefix = f"{col}_"
        if feature.startswith(prefix):
            return code_label(col, feature[len(prefix) :])
    return feature


def evidence_table(X: pd.DataFrame, y: pd.Series | None = None) -> pd.DataFrame:
    flags = pd.DataFrame(
        {
            "mud_mortar_stone": X["has_superstructure_mud_mortar_stone"],
            "cement_mortar_brick": X["has_superstructure_cement_mortar_brick"],
            "rc_any": X[RC_FLAGS].max(axis=1),
            "cement_or_rc": X[["has_superstructure_cement_mortar_brick", *RC_FLAGS]].max(axis=1),
            "timber": X["has_superstructure_timber"],
            "single_storey": (X["count_floors_pre_eq"] == 1).astype(int),
        },
        index=X.index,
    )
    if y is not None:
        flags["mean_grade"] = y
    rows = []
    for col in ["foundation_type", "roof_type", "ground_floor_type", "other_floor_type"]:
        g = flags.groupby(X[col]).mean()
        g.insert(0, "n", X[col].value_counts())
        g.insert(0, "code", g.index)
        g.insert(0, "column", col)
        g["inferred_label"] = [
            _INFERRED_LOOKUP[(col, c)].label if (col, c) in _INFERRED_LOOKUP else ""
            for c in g.index
        ]
        rows.append(g.sort_values("n", ascending=False))
    return pd.concat(rows, ignore_index=True)
