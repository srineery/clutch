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


def test_realised_sigma_by_hand():
    import pandas as pd
    margins = pd.DataFrame({
        "game_id": ["a"] * 5 + ["b"] * 5 + ["c"] * 2,
        "t": [0, 0.25, 0.5, 0.75, 1] * 2 + [0, 1],
        "x": [0, 5, 10, 15, 20] + [0, 8, 4, 4, 0] + [0, 3],
    })
    mu = pd.Series({"a": 20.0, "b": 0.0})    # game c has no spread
    rv = implied_vol.realised_sigma(margins, mu)

    # game a moves exactly with its drift so nothing is left over
    assert rv["a"] == pytest.approx(0)
    # game b is 8 then 4 then 0 then 4 so 64 + 16 + 0 + 16
    assert rv["b"] == pytest.approx(np.sqrt(96))
    assert np.isnan(rv["c"])


def test_realised_sigma_has_no_drift_bias():
    import pandas as pd
    # simulate big and small favourites with the same sigma and check both come out the same
    rng = np.random.default_rng(2)
    n_games, n_steps, sigma = 3000, 100, 12.0
    mu = pd.Series(np.where(np.arange(n_games) % 2, 2.0, 15.0))
    steps = mu.to_numpy()[:, None] / n_steps + sigma * np.sqrt(1 / n_steps) * rng.standard_normal((n_games, n_steps))
    x = np.hstack([np.zeros((n_games, 1)), steps.cumsum(axis=1)])
    margins = pd.DataFrame({
        "game_id": np.repeat(np.arange(n_games), n_steps + 1),
        "t": np.tile(np.linspace(0, 1, n_steps + 1), n_games),
        "x": x.ravel(),
    })
    rv = implied_vol.realised_sigma(margins, mu)

    for drift in [2.0, 15.0]:
        assert np.sqrt((rv[mu == drift] ** 2).mean()) == pytest.approx(sigma, rel=0.03)


def test_end_sigma_by_hand():
    import pandas as pd
    margins = pd.DataFrame({
        "game_id": ["a", "a", "a", "b", "b", "c", "c"],
        "t": [0, 0.5, 1.05, 0, 1, 0, 1],
        "x": [0, 4, 9, 0, -3, 0, 5],    # game a only has an overtime row after half so regulation ends at 4
    })
    mu = pd.Series({"a": 6.0, "b": 3.0})    # game c has no spread
    s = implied_vol.end_sigma(margins, mu)

    assert s["a"] == pytest.approx(2 * np.sqrt(np.pi / 2))
    assert s["b"] == pytest.approx(6 * np.sqrt(np.pi / 2))
    assert np.isnan(s["c"])


def test_end_sigma_averages_to_sigma():
    import pandas as pd
    # final margins scattered round the spread with a known sigma should average back to it
    rng = np.random.default_rng(3)
    n, sigma = 20000, 13.0
    mu = pd.Series(rng.uniform(-10, 10, n))
    margins = pd.DataFrame({
        "game_id": np.repeat(np.arange(n), 2),
        "t": np.tile([0.0, 1.0], n),
        "x": np.column_stack([np.zeros(n), mu + sigma * rng.standard_normal(n)]).ravel(),
    })
    assert implied_vol.end_sigma(margins, mu).mean() == pytest.approx(sigma, rel=0.02)


def test_smile_test_finds_a_slope_and_drops_missing():
    import pandas as pd
    rng = np.random.default_rng(3)
    mu = rng.uniform(-15, 15, 2000)
    # implied vol falls 0.2 a point of spread and the last game has no sigma
    sigma = 15 - 0.2 * np.abs(mu) + rng.normal(0, 1, 2000)
    sigma[-1] = np.nan
    res = implied_vol.smile_test(pd.DataFrame({"mu": mu, "sigma_iv": sigma}))

    assert res["n"] == 1999
    assert res["beta0"] == pytest.approx(15, abs=0.2)
    assert res["beta1"] == pytest.approx(-0.2, abs=0.02)
    assert res["p1"] < 1e-6


def test_smile_test_flat_has_no_slope():
    import pandas as pd
    rng = np.random.default_rng(4)
    mu = rng.uniform(-15, 15, 2000)
    games = pd.DataFrame({"mu": mu, "gap": rng.normal(0, 1, 2000)})
    res = implied_vol.smile_test(games, y="gap")

    assert res.name == "gap"
    assert abs(res["beta1"]) < 3 * res["se1"]


def test_probit_test_flat_and_skewed():
    import pandas as pd
    rng = np.random.default_rng(4)
    mu = rng.uniform(-15, 15, 3000)
    noise = 0.02 * rng.standard_normal(3000)

    # one sigma for every spread gives a straight line and no curve
    flat = implied_vol.probit_test(pd.DataFrame({"mu": mu, "p_normalise": norm.cdf(mu / 13 + noise)}))
    assert flat["sigma"] == pytest.approx(13, rel=0.01)
    assert abs(flat["t"]) < 3

    # sigma falling with the spread bends the line up
    sigma = 16 - 0.3 * np.abs(mu)
    skew = implied_vol.probit_test(pd.DataFrame({"mu": mu, "p_normalise": norm.cdf(mu / sigma + noise)}))
    assert skew["curve"] > 0 and skew["t"] > 10


def test_plot_smile_bins_and_saves(tmp_path):
    import pandas as pd
    games = pd.DataFrame({
        "mu": [3.0, -3.5, 7.0, -7.0, 15.0],
        "iv": [14.0, 16.0, 12.0, 12.0, 11.0],
        "rv": [15.0, 17.0, 16.0, 14.0, 15.0],
    })
    path = tmp_path / "figures" / "smile.png"
    table = implied_vol.plot_smile(games, {"iv": "implied", "rv": "realised"}, path)

    assert path.exists()
    # away favourites go in by the size of the spread so the two 3s and the two 7s share bins
    assert table["n"].tolist() == [2, 2, 1]
    assert table["iv"].tolist() == [15.0, 12.0, 11.0]
    assert table["abs_mu"].tolist() == [3.25, 7.0, 15.0]
