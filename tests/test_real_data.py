"""Real-data checks; skipped when data/raw is empty (e.g. on CI)."""

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from gbm_quake.codebook import INFERRED, evidence_table
from gbm_quake.data import holdout_split
from gbm_quake.models import make_model

pytestmark = pytest.mark.data

# output of the original notebook (tag paper-v1-original)
ORIGINAL_NOTEBOOK_CM = np.array([[2447, 2527, 51], [1039, 25356, 3257], [84, 6676, 10684]])

# paper Table 1: row positions -> true grade
PAPER_TABLE1_TRUE = {124536: 3, 112152: 2, 93613: 2, 204895: 2, 37356: 3}


def test_shape_and_classes(real_data):
    X, y = real_data
    assert X.shape == (260601, 38)
    assert sorted(y.unique()) == [1, 2, 3]
    assert not X.isna().any().any()


def test_paper_table1_rows_are_holdout_positions(real_data):
    X, y = real_data
    _, X_te, _, _ = holdout_split(X, y, test_size=0.2, seed=42)
    test_ids = set(X_te.index)
    for pos, grade in PAPER_TABLE1_TRUE.items():
        assert X.index[pos] in test_ids
        assert y.iloc[pos] == grade


def test_codebook_rules_hold(real_data):
    X, y = real_data
    ev = evidence_table(X, y).set_index(["column", "code"])
    for inf in INFERRED:
        share = ev.loc[(inf.column, inf.code), inf.evidence]
        assert share > inf.min_share, f"{inf.column}={inf.code}: {inf.evidence} share {share:.2f}"


@pytest.mark.slow
def test_port_reproduces_original_notebook(real_data, cfg):
    X, y = real_data
    X_tr, X_te, y_tr, y_te = holdout_split(X, y, test_size=0.2, seed=42)
    model = make_model("lightgbm", cfg.models["lightgbm"], seed=42).fit(X_tr, y_tr)
    cm = confusion_matrix(y_te, model.predict(X_te), labels=[1, 2, 3])
    np.testing.assert_array_equal(cm, ORIGINAL_NOTEBOOK_CM)
