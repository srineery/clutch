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
