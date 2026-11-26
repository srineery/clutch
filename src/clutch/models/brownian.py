"""brownian motion model of the score margin with win probability and greeks"""
import numpy as np
import pandas as pd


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
