"""how well win probabilities predicted who actually won"""
import numpy as np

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
