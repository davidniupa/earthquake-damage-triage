import numpy as np

from gbm_quake.data import GEO, cv_splits, holdout_split, spatial_splits, structure_only


def test_holdout_is_disjoint_and_stratified(synthetic):
    X, y = synthetic
    X_tr, X_te, y_tr, y_te = holdout_split(X, y, test_size=0.2, seed=42)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == len(X)
    np.testing.assert_allclose(
        y_tr.value_counts(normalize=True).sort_index(),
        y_te.value_counts(normalize=True).sort_index(),
        atol=0.02,
    )


def test_holdout_is_deterministic(synthetic):
    X, y = synthetic
    a = holdout_split(X, y, seed=42)[1].index
    b = holdout_split(X, y, seed=42)[1].index
    assert a.equals(b)


def test_cv_folds_partition_rows(synthetic):
    _, y = synthetic
    folds = cv_splits(y, n_splits=5, seed=1)
    val = np.concatenate([v for _, v in folds])
    assert sorted(val) == list(range(len(y)))
    for tr, va in folds:
        assert set(tr).isdisjoint(va)


def test_spatial_folds_never_share_regions(synthetic):
    X, _ = synthetic
    for tr, va in spatial_splits(X, n_splits=4, group_col="geo_level_1_id"):
        regions_tr = set(X["geo_level_1_id"].iloc[tr])
        regions_va = set(X["geo_level_1_id"].iloc[va])
        assert regions_tr.isdisjoint(regions_va)


def test_structure_only_drops_location(synthetic):
    X, _ = synthetic
    Xs = structure_only(X)
    assert not set(GEO) & set(Xs.columns)
    assert len(Xs.columns) == len(X.columns) - len(GEO)
