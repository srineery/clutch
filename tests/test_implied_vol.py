"""tests for implied and realised volatility"""
import numpy as np
import pytest
from scipy.stats import norm

from clutch.models import brownian, implied_vol


def test_implied_sigma_inverts_win_prob():
    # price games with a known sigma and check it comes back out for favourites and underdogs
    mu = np.array([6.0, -9.5, 3.0])
    p = brownian.win_prob(0, 0, mu, 14.0)
    assert implied_vol.implied_sigma(mu, p) == pytest.approx([14.0, 14.0, 14.0])


def test_implied_sigma_drops_small_spreads_and_clashes():
    sigma = implied_vol.implied_sigma([1.5, 4.0, 4.0, 2.0], [0.55, 0.45, 0.5, norm.cdf(2 / 16)])
    # pick em spread then home favoured on spread but not moneyline then an exact coin flip
    assert np.isnan(sigma[:3]).all()
    # exactly at the cut off is kept
    assert sigma[3] == pytest.approx(16)
