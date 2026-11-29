import numpy as np
import pandas as pd
import pytest

from gbm_quake.evaluate import (
    classification_metrics,
    expected_calibration_error,
    multiclass_brier,
    predict_labels,
    summarize,
)

# 6 buildings, hand-checkable: predictions are 1,2,3,3,2,1 vs truth 1,2,3,2,2,3
Y = np.array([1, 2, 3, 2, 2, 3])
P = np.array(
    [
        [0.8, 0.1, 0.1],
        [0.1, 0.8, 0.1],
        [0.1, 0.1, 0.8],
        [0.1, 0.3, 0.6],
        [0.2, 0.7, 0.1],
        [0.6, 0.3, 0.1],
    ]
)


def test_labels_from_argmax():
    assert list(predict_labels(P)) == [1, 2, 3, 3, 2, 1]


def test_metrics_match_hand_computed_values():
    m = classification_metrics(Y, P)
    assert m["accuracy"] == pytest.approx(4 / 6)
    # grade 3: TP=1 (row 3), FN=1 (row 6), FP=1 (row 4)
    assert m["grade3_recall"] == pytest.approx(0.5)
    assert m["grade3_precision"] == pytest.approx(0.5)
    assert m["severe_errors"] == 1  # row 6: true 3 predicted 1
    # per-class F1: g1 P=1/2 R=1 -> 2/3; g2 P=1 R=2/3 -> 0.8; g3 P=1/2 R=1/2 -> 0.5
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 0.5) / 3)


def test_perfect_predictions():
    onehot = np.eye(3)[Y - 1]
    m = classification_metrics(Y, onehot)
    assert m["accuracy"] == 1 and m["qwk"] == pytest.approx(1)
    assert multiclass_brier(onehot, Y) == pytest.approx(0)
    assert expected_calibration_error(onehot, Y) == pytest.approx(0)


def test_ece_detects_overconfidence():
    # always 90% confident but right only half the time -> ECE = 0.4
    y = np.array([1, 2] * 50)
    p = np.tile([0.9, 0.05, 0.05], (100, 1))
    assert expected_calibration_error(p, y) == pytest.approx(0.4)


def test_summarize_mean_and_ci():
    df = pd.DataFrame({"model": ["a"] * 3, "fold": [0, 1, 2], "accuracy": [0.7, 0.8, 0.9]})
    s = summarize(df, ["model"]).iloc[0]
    assert s["accuracy_mean"] == pytest.approx(0.8)
    # t(0.975, 2) * 0.1 / sqrt(3) = 4.3027 * 0.0577 = 0.2484
    assert s["accuracy_ci95"] == pytest.approx(0.2484, abs=1e-3)
