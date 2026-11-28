"""how well win probabilities predicted who actually won"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clutch.models.implied_vol import COLOURS, MARKERS

# keep probabilities off exactly 0 and 1 so a confident miss doesnt give an infinite log loss
EPS = 1e-12


def brier_score(p, won) -> float:
    """mean squared gap between the probability and what happened where lower is better"""
    p, won = np.asarray(p, dtype=float), np.asarray(won, dtype=float)
    return float(np.mean((p - won) ** 2))


def log_loss(p, won) -> float:
    """average surprise at the result which punishes confident misses hard where lower is better"""
    p, won = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS), np.asarray(won, dtype=float)
    return float(-np.mean(won * np.log(p) + (1 - won) * np.log(1 - p)))


def plot_reliability(probs: dict, won, path, n_bins: int = 10, min_games: int = 20) -> pd.DataFrame:
    """share of home wins against predicted probability for each forecast saved as a png"""
    won = np.asarray(won, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)

    rows = []
    for label, p in probs.items():
        data = pd.DataFrame({"p": np.asarray(p, dtype=float), "won": won})
        data["bin"] = pd.cut(data["p"], edges, include_lowest=True)
        groups = data.groupby("bin", observed=True)
        table = pd.DataFrame({"p": groups["p"].mean(), "won": groups["won"].mean(), "n": groups.size()})
        # binomial standard error of the win share in each bin
        table["se"] = np.sqrt(table["won"] * (1 - table["won"]) / table["n"])
        rows.append(table.assign(forecast=label))
    table = pd.concat(rows)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], color="#a3a29a", linewidth=1, linestyle="--", label="perfectly calibrated")
    for (label, part), colour, marker in zip(table.groupby("forecast", sort=False), COLOURS, MARKERS):
        # bins with only a handful of games are too noisy to draw but stay in the table
        part = part[part["n"] >= min_games]
        ax.errorbar(part["p"], part["won"], yerr=1.96 * part["se"], color=colour, marker=marker,
                    markersize=8, linewidth=2, capsize=3, label=label)

    ax.set_xlabel("predicted home win probability")
    ax.set_ylabel("share of games home actually won")
    ax.set_title("reliability of tip off win probabilities", loc="left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(color="#e4e3dd", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return table
