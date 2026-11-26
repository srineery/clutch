"""implied and realised volatility per game and the smile test"""
import numpy as np
from scipy.stats import norm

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
