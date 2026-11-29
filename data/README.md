# Data

The data is from DrivenData's
[Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/) competition,
based on the post-earthquake survey by Kathmandu Living Labs and Nepal's Central Bureau of
Statistics. It isn't included here. Sign up, download the files and put them in `data/raw/`:

```
data/raw/
├── train_values.csv      # 260,601 buildings, building_id + 38 features
├── train_labels.csv      # building_id, damage_grade (1-3)
├── test_values.csv       # competition test set (no labels, not used)
└── submission_format.csv
```

`make test-all` checks that the files load with the expected shape.

## Columns

| Group | Columns |
|---|---|
| Location | `geo_level_1_id` (31 regions), `geo_level_2_id` (1,414), `geo_level_3_id` (11,595) |
| Size and age | `count_floors_pre_eq`, `age`, `area_percentage`, `height_percentage` |
| Construction | `foundation_type`, `roof_type`, `ground_floor_type`, `other_floor_type`, `land_surface_condition`, `position`, `plan_configuration` |
| Superstructure | 11 binary `has_superstructure_*` flags (mud-mortar stone, adobe, timber, RC, ...) |
| Household / use | `legal_ownership_status`, `count_families`, 11 binary `has_secondary_use_*` flags |

The categorical values are random letters ("obfuscated random lowercase ascii characters"
according to DrivenData). A few can be decoded from how they co-occur with the named superstructure
flags. Those are in [`src/gbm_quake/codebook.py`](../src/gbm_quake/codebook.py) and are labeled
*(inferred, code x)* wherever they show up.
