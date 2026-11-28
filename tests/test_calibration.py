"""tests for the calibration scores"""
import numpy as np
import pytest

from clutch.evaluation import calibration


def test_scores_by_hand():
    p, won = [0.8, 0.3], [1, 1]
    # misses of 0.2 and 0.7 squared and averaged
    assert calibration.brier_score(p, won) == pytest.approx((0.04 + 0.49) / 2)
    assert calibration.log_loss(p, won) == pytest.approx(-(np.log(0.8) + np.log(0.3)) / 2)


def test_coin_flip_and_perfect_scores():
    won = [1, 0, 1, 0]
    assert calibration.brier_score([0.5] * 4, won) == pytest.approx(0.25)
    assert calibration.log_loss([0.5] * 4, won) == pytest.approx(np.log(2))
    assert calibration.brier_score(won, won) == 0
    # a certain miss is huge but not infinite
    assert np.isfinite(calibration.log_loss([0.0], [1]))


def test_plot_reliability_bins_and_saves(tmp_path):
    won = [1, 0, 1, 1, 0]
    probs = {"market": [0.15, 0.12, 0.62, 0.68, 0.65], "model": [0.5] * 5}
    path = tmp_path / "figures" / "reliability.png"
    table = calibration.plot_reliability(probs, won, path)

    assert path.exists()
    market = table[table["forecast"] == "market"]
    # two games near 0.1 with one win and three near 0.6 with two wins
    assert market["n"].tolist() == [2, 3]
    assert market["won"].tolist() == pytest.approx([0.5, 2 / 3])
    assert table[table["forecast"] == "model"]["n"].tolist() == [5]
