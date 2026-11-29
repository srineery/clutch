"""best of seven series prices from per game win probabilities"""
import numpy as np
import pandas as pd

from clutch.models.brownian import win_prob

# games 1 2 5 and 7 are at the higher seed and 3 4 and 6 are away
HOME_GAMES = [True, True, False, False, True, False, True]

# average home margin from fit_sigma over 2023-24 and 2024-25
HOME_EDGE = 1.85

# spread of final margins around the spread which calibrated as well as the market
SIGMA = 13.53


def game_probs(gap: float, home_edge: float = HOME_EDGE, sigma: float = SIGMA) -> np.ndarray:
    """higher seed win probability in each of the seven games given how many points better it is"""
    # the edge adds at home and comes off on the road
    mu = np.where(HOME_GAMES, gap + home_edge, gap - home_edge)
    return win_prob(0, 0, mu, sigma)


def series_win_prob(p_games) -> float:
    """chance a team wins a best of seven given its win probability in each game"""
    p_games = np.asarray(p_games, dtype=float)

    # who wins the series doesnt change if every game is played out so count wins over all seven
    # wins[k] is the chance of exactly k wins so far
    wins = np.zeros(len(p_games) + 1)
    wins[0] = 1.0
    for p in p_games:
        wins[1:] = wins[1:] * (1 - p) + wins[:-1] * p
        wins[0] *= 1 - p

    # four or more wins out of seven takes the series
    return float(wins[(len(p_games) + 1) // 2:].sum())


def team_ratings(games: pd.DataFrame, home_edge: float = HOME_EDGE) -> pd.Series:
    """points per game each team is better than average with home court taken out"""
    # a home win by more than the edge counts for the home team and against the away team
    edge = np.where(games["neutral_site"], 0, home_edge)
    margin = games["home_pts"] - games["away_pts"] - edge
    both = pd.concat([
        pd.DataFrame({"team": games["home"], "margin": margin}),
        pd.DataFrame({"team": games["away"], "margin": -margin}),
    ])
    return both.groupby("team")["margin"].mean().rename("rating")


def price_series(ratings: pd.Series, higher: str, lower: str, **kwargs) -> float:
    """chance the higher seed wins the series from the two teams ratings"""
    return series_win_prob(game_probs(ratings[higher] - ratings[lower], **kwargs))
