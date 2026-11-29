import numpy as np
import pytest

from gbm_quake.triage import operating_curve, threshold_for_recall, to_band, triage_score


def test_certain_predictions_hit_the_anchors():
    np.testing.assert_allclose(triage_score(np.eye(3)), [1.0, 50.5, 100.0])


def test_score_is_expected_value():
    assert triage_score([[0.2, 0.3, 0.5]])[0] == pytest.approx(0.2 * 1 + 0.3 * 50.5 + 0.5 * 100)


def test_bands():
    assert list(to_band([0, 33.29, 33.3, 66.59, 66.6, 100])) == [1, 1, 2, 2, 3, 3]


def test_operating_curve_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    y = rng.integers(1, 4, 500)
    score = y * 25 + rng.normal(0, 15, 500)
    curve = operating_curve(score, y)
    assert curve["flagged_share"].is_monotonic_decreasing
    assert curve["recall"].is_monotonic_decreasing
    assert curve["recall"].iloc[0] == 1.0  # threshold 0 flags (almost) everything
    assert curve["flagged_share"].between(0, 1).all()


def test_operating_curve_hand_example():
    score = np.array([90, 80, 70, 60, 50])
    y = np.array([3, 2, 3, 3, 1])
    row = operating_curve(score, y, thresholds=[65]).iloc[0]
    assert row["flagged_share"] == pytest.approx(3 / 5)  # 90, 80, 70
    assert row["recall"] == pytest.approx(2 / 3)
    assert row["precision"] == pytest.approx(2 / 3)


def test_threshold_for_recall_reaches_target():
    rng = np.random.default_rng(1)
    y = rng.integers(1, 4, 1000)
    score = y * 25 + rng.normal(0, 20, 1000)
    t = threshold_for_recall(score, y, target=0.9)
    assert (score[y == 3] >= t).mean() >= 0.9
    # and it is the highest such threshold
    assert (score[y == 3] > t).mean() < 0.9
