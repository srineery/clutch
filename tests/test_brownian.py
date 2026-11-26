"""tests for the brownian margin model"""
import numpy as np
import pandas as pd
import pytest

from clutch.models import brownian


def test_sample_paths_holds_last_score():
    margins = pd.DataFrame({
        "game_id": ["a", "a", "a", "a", "a"],
        "t": [0, 0.1, 0.3, 0.9, 1.05],
        "x": [0, 2, -1, 5, 8],      # the 1.05 row is overtime so t = 1 should still read 5
    })
    p = brownian.sample_paths(margins, steps=4)

    assert p["t"].tolist() == [0, 0.25, 0.5, 0.75, 1]
    assert p["x"].tolist() == [0, 2, -1, -1, 5]


def test_fit_sigma_by_hand():
    margins = pd.DataFrame({
        "game_id": ["a", "a", "a", "a", "a", "b", "b", "b"],
        "t": [0, 0.2, 0.5, 1, 1.05, 0, 0.5, 1],
        "x": [0, 3, 10, 20, 25, 0, -10, 0],     # 0.2 falls inside a half and 1.05 is overtime
    })
    mu, sigma = brownian.fit_sigma(margins, steps=2)

    # end of regulation margins are 20 and 0
    assert mu == pytest.approx(10)
    # halves give game a 5 squared twice and game b 15 squared and 5 squared so 300 over 2 games
    assert sigma == pytest.approx(np.sqrt(150))


def test_fit_sigma_recovers_simulated_games():
    # simulate games with a known drift and volatility on a fine grid
    rng = np.random.default_rng(0)
    n_games, n_steps, mu, sigma = 4000, 200, 3.0, 12.0
    dt = 1 / n_steps
    steps = mu * dt + sigma * np.sqrt(dt) * rng.standard_normal((n_games, n_steps))
    x = np.hstack([np.zeros((n_games, 1)), steps.cumsum(axis=1)])

    margins = pd.DataFrame({
        "game_id": np.repeat(np.arange(n_games), n_steps + 1),
        "t": np.tile(np.linspace(0, 1, n_steps + 1), n_games),
        "x": x.ravel(),
    })
    mu_hat, sigma_hat = brownian.fit_sigma(margins)

    assert mu_hat == pytest.approx(mu, abs=1.0)
    assert sigma_hat == pytest.approx(sigma, rel=0.03)


def test_win_prob_values():
    # tip off with no drift is a coin flip and with drift it is phi of mu over sigma
    assert brownian.win_prob(0, 0, 0, 15) == pytest.approx(0.5)
    assert brownian.win_prob(0, 0, 6, 15) == pytest.approx(0.6554, abs=1e-4)
    # down 5 at half needs more than the 3 points of drift left
    assert brownian.win_prob(0.5, -5, 6, 15) < 0.5
    # works on arrays
    assert brownian.win_prob([0, 0.5], [0, 0], 6, 15).shape == (2,)


def test_win_prob_at_the_buzzer():
    p = brownian.win_prob([1, 1, 1, 1.02], [3, -3, 0, 2], 6, 15)
    assert p.tolist() == [1, 0, 0.5, 1]
    # just before the buzzer a one point lead is nearly certain
    assert brownian.win_prob(0.9999, 1, 6, 15) > 0.99


def test_win_prob_matches_monte_carlo():
    # simulate the rest of the game from up 3 at half and count how often home ends ahead
    rng = np.random.default_rng(1)
    t, x, mu, sigma = 0.5, 3, 2.0, 15.0
    end = x + mu * (1 - t) + sigma * np.sqrt(1 - t) * rng.standard_normal(200_000)
    assert brownian.win_prob(t, x, mu, sigma) == pytest.approx((end > 0).mean(), abs=0.005)


def test_greeks_match_finite_differences():
    # nudge the margin and the clock a tiny bit and compare with the formulas
    t, x, mu, sigma, h = np.array([0.0, 0.5, 0.9]), np.array([0.0, 4.0, -2.0]), 3.0, 15.0, 1e-4
    g = brownian.greeks(t, x, mu, sigma)
    p = lambda t, x: brownian.win_prob(t, x, mu, sigma)

    assert g["delta"] == pytest.approx((p(t, x + h) - p(t, x - h)) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((p(t, x + h) - 2 * p(t, x) + p(t, x - h)) / h**2, rel=1e-3)
    assert g["theta"] == pytest.approx((p(t + h, x) - p(t - h, x)) / (2 * h), rel=1e-5)


def test_greeks_signs_and_buzzer():
    # with no drift a lead gets safer as time runs out and a deficit gets worse
    g = brownian.greeks([0.5, 0.5, 1.0], [5, -5, 5], 0, 15)
    assert g["theta"][0] > 0 > g["theta"][1]
    # a point matters more late in a close game
    assert brownian.greeks(0.95, 0, 0, 15)["delta"] > brownian.greeks(0.1, 0, 0, 15)["delta"]
    # nothing moves after the buzzer
    assert [g[name][2] for name in ["delta", "gamma", "theta"]] == [0, 0, 0]
