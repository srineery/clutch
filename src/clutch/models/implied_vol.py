"""implied and realised volatility per game and the smile test"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from clutch.models.brownian import sample_paths

# below this spread the market is close to a coin flip and mu over a tiny number blows up
MIN_ABS_MU = 2

# spread bins for the smile plot with the wide last one since few games have huge spreads
SMILE_BINS = [2, 4, 6, 8, 10, 13, 20]

# blue orange and aqua from the dataviz reference palette in that fixed order
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]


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


def end_sigma(margins: pd.DataFrame, mu: pd.Series) -> pd.Series:
    """volatility from how far each game finished from its spread which is what the market is pricing"""
    # leads shrink within games so quarter steps overstate sigma and only the final margin is like for like
    end = sample_paths(margins, steps=1).groupby("game_id")["x"].last()
    miss = end - mu.reindex(end.index)

    # the average size of a normal miss is sigma times root 2 over pi so scale it back up
    return (miss.abs() * np.sqrt(np.pi / 2)).rename("sigma_end")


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


def probit_test(games: pd.DataFrame, p: str = "p_normalise") -> pd.Series:
    """skew test that never divides by a small spread by fitting the market price in probit space"""
    # with one sigma the model says phi inverse of p equals mu over sigma so a straight line through zero
    data = games[[p, "mu"]].assign(z=norm.ppf(games[p])).replace([np.inf, -np.inf], np.nan).dropna()
    x = pd.DataFrame({"mu": data["mu"], "curve": data["mu"] * data["mu"].abs()})

    # a positive curve means big spreads get priced with less sigma than small ones
    fit = sm.OLS(data["z"], sm.add_constant(x)).fit(cov_type="HC1")
    return pd.Series({
        "n": int(fit.nobs),
        "sigma": 1 / fit.params["mu"],
        "curve": fit.params["curve"],
        "se": fit.bse["curve"],
        "t": fit.tvalues["curve"],
        "p": fit.pvalues["curve"],
    }, name=p)


def plot_smile(games: pd.DataFrame, columns: dict, path, bins=SMILE_BINS) -> pd.DataFrame:
    """mean of each volatility column by spread bin with 95 percent error bars saved as a png"""
    data = games.assign(abs_mu=games["mu"].abs())
    data["bin"] = pd.cut(data["abs_mu"], bins, include_lowest=True)

    # mean and standard error in each bin with the x position at the bins average spread
    groups = data.groupby("bin", observed=True)
    table = pd.DataFrame({"abs_mu": groups["abs_mu"].mean(), "n": groups.size()})
    for col in columns:
        table[col] = groups[col].mean()
        table[col + "_se"] = groups[col].sem()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for (col, label), colour, marker in zip(columns.items(), COLOURS, MARKERS):
        ax.errorbar(table["abs_mu"], table[col], yerr=1.96 * table[col + "_se"], color=colour,
                    marker=marker, markersize=8, linewidth=2, capsize=3, label=label)
        # name each line at its right end so colour isnt the only way to tell them apart
        ax.annotate(label, (table["abs_mu"].iloc[-1], table[col].iloc[-1]), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#3d3d3a")

    ax.set_xlabel("size of the spread |mu| (points)")
    ax.set_ylabel("volatility sigma (points)")
    ax.set_title("implied vs realised volatility by spread", loc="left")
    ax.grid(axis="y", color="#e4e3dd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower left")
    ax.set_xlim(right=table["abs_mu"].max() + 4)

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return table
