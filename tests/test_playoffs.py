"""tests for the playoff series pricer"""
import numpy as np
import pytest

from clutch.pricing import playoffs


def test_series_win_prob_simple_cases():
    assert playoffs.series_win_prob([0.5] * 7) == pytest.approx(0.5)
    assert playoffs.series_win_prob([1.0] * 7) == pytest.approx(1.0)
    # same 0.6 every game is a binomial with at least 4 of 7
    assert playoffs.series_win_prob([0.6] * 7) == pytest.approx(0.710208)
    # a series is a longer game so the favourite gains
    assert playoffs.series_win_prob([0.55] * 7) > 0.55


def test_series_win_prob_matches_stopping_at_four():
    # play real series that stop once someone reaches four wins with home and away chances
    rng = np.random.default_rng(2)
    p_games = np.where(playoffs.HOME_GAMES, 0.7, 0.45)
    n = 200_000
    a, b = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
    for p in p_games:
        live = (a < 4) & (b < 4)
        win = rng.random(n) < p
        a += live & win
        b += live & ~win
    won = a == 4
    assert playoffs.series_win_prob(p_games) == pytest.approx(won.mean(), abs=0.004)


def test_game_probs_home_and_away():
    p = playoffs.game_probs(0, home_edge=2, sigma=13)
    # equal teams so home games favour the higher seed and away games mirror them
    assert p[0] == pytest.approx(1 - p[2])
    assert p[0] > 0.5 > p[2]
    assert p.tolist() == [p[0], p[0], p[2], p[2], p[0], p[2], p[0]]
    # a better team is favoured even on the road
    assert playoffs.game_probs(5, home_edge=2, sigma=13)[2] > 0.5
