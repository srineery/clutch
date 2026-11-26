"""brownian motion model of the score margin with win probability and greeks"""
import numpy as np
import pandas as pd
from scipy.stats import norm


def sample_paths(margins: pd.DataFrame, steps: int = 4) -> pd.DataFrame:
    """margin of every game at evenly spaced times through regulation"""
    grid = pd.DataFrame({
        "game_id": np.repeat(margins["game_id"].unique(), steps + 1),
        "t": np.tile(np.linspace(0, 1, steps + 1), margins["game_id"].nunique()),
    })

    # take the last margin at or before each grid time since the score holds between changes
    sampled = pd.merge_asof(
        grid.sort_values("t"),
        margins.sort_values("t"),
        on="t", by="game_id", direction="backward",
    )
    return sampled.sort_values(["game_id", "t"]).reset_index(drop=True)


def fit_sigma(margins: pd.DataFrame, steps: int = 4) -> tuple[float, float]:
    """drift and volatility of the home margin fitted across every game on a quarter grid"""
    # sampling every score change counts back and forth baskets as volatility so use quarters like stern
    paths = sample_paths(margins, steps)

    # drift is the average margin at the end of regulation
    mu = paths.groupby("game_id")["x"].last().mean()

    # change in margin over each step within each game
    dx = paths.groupby("game_id")["x"].diff()
    dt = 1 / steps

    # each game adds up to about sigma squared once the drift is taken out so average over games
    n_games = paths["game_id"].nunique()
    sigma = np.sqrt(((dx - mu * dt) ** 2).sum() / n_games)
    return float(mu), float(sigma)


def win_prob(t, x, mu, sigma):
    """chance the home team wins from margin x at time t"""
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    time_left = np.clip(1 - t, 0, None)

    # put a dummy 1 where no time is left so the division never hits zero
    safe = np.where(time_left > 0, time_left, 1)
    p = norm.cdf((x + mu * safe) / (sigma * np.sqrt(safe)))

    # at the buzzer the leader has won and a tie goes to overtime which is a coin flip
    at_buzzer = 0.5 * (1 + np.sign(x))
    return np.where(time_left > 0, p, at_buzzer)


def greeks(t, x, mu, sigma) -> dict:
    """delta gamma and theta of the home win probability"""
    t, x = np.asarray(t, dtype=float), np.asarray(x, dtype=float)
    time_left = np.clip(1 - t, 0, None)
    safe = np.where(time_left > 0, time_left, 1)

    # same z as win prob and its density which every greek is built from
    spread = sigma * np.sqrt(safe)
    z = (x + mu * safe) / spread
    density = norm.pdf(z)

    # delta is what one more point is worth and gamma is how fast that changes with the margin
    delta = density / spread
    gamma = -z * density / spread**2

    # theta is the change per unit of game time so a lead firms up as the clock runs
    theta = density * (x - mu * safe) / (2 * spread * safe)

    # at the buzzer nothing changes any more so all greeks are zero
    done = time_left == 0
    return {name: np.where(done, 0.0, g) for name, g in [("delta", delta), ("gamma", gamma), ("theta", theta)]}
