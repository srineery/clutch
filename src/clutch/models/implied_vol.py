"""implied and realised volatility per game and the smile test"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from clutch.models.brownian import sample_paths

# below this spread the market is close to a coin flip and mu over a tiny number blows up
MIN_ABS_MU = 2


def implied_sigma(mu, p, min_abs_mu: float = MIN_ABS_MU):
    """volatility that makes the model tip off price match the market price"""
    mu, p = np.asarray(mu, dtype=float), np.asarray(p, dtype=float)

    # model says p = phi(mu over sigma) at tip off so flip it round for sigma
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = mu / norm.ppf(p)

    # leave out near pick em games and any where spread and moneyline disagree on the favourite
    # a coin flip price with a real spread divides by zero so drop that too
    keep = (np.abs(mu) >= min_abs_mu) & (sigma > 0) & np.isfinite(sigma)
    return np.where(keep, sigma, np.nan)


def realised_sigma(margins: pd.DataFrame, mu: pd.Series, steps: int = 4) -> pd.Series:
    """volatility each game actually had on the same quarter grid used to fit sigma"""
    paths = sample_paths(margins, steps)
    dx = paths.groupby("game_id")["x"].diff()

    # take out each game's own drift from the spread or big favourites look more volatile than they were
    drift = paths["game_id"].map(mu) / steps
    squares = (dx - drift) ** 2

    # games with no spread get nan rather than a sum of nothing
    sigma = np.sqrt(squares.groupby(paths["game_id"]).sum(min_count=1))
    return sigma.rename("sigma_rv")
