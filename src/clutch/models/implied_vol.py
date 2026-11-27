"""implied and realised volatility per game and the smile test"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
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


def smile_test(games: pd.DataFrame, y: str = "sigma_iv") -> pd.Series:
    """regress a volatility column on the size of the spread with robust standard errors"""
    data = games[[y, "mu"]].dropna()
    abs_mu = sm.add_constant(data["mu"].abs().rename("abs_mu"))

    # hc1 standard errors since the noise in sigma is not the same size for every spread
    fit = sm.OLS(data[y], abs_mu).fit(cov_type="HC1")

    # no smile means the slope on the spread is zero
    return pd.Series({
        "n": int(fit.nobs),
        "beta0": fit.params["const"],
        "beta1": fit.params["abs_mu"],
        "se1": fit.bse["abs_mu"],
        "t1": fit.tvalues["abs_mu"],
        "p1": fit.pvalues["abs_mu"],
    }, name=y)
