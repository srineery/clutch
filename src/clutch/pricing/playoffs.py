"""best of seven series prices from per game win probabilities"""
import numpy as np

# games 1 2 5 and 7 are at the higher seed and 3 4 and 6 are away
HOME_GAMES = [True, True, False, False, True, False, True]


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
