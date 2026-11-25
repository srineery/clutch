"""closing spreads and moneylines matched to games with the vig removed"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.static import teams

from clutch.data.pbp import list_games

# paths
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "odds"
PROCESSED_DIR = DATA_DIR / "processed"

# odds file from github kyleskom nba machine learning sports betting with one table per season
ODDS_DB = RAW_DIR / "OddsData.sqlite"

# full team names to nba tricodes plus the short clippers name the odds file uses
TEAM_CODES = {t["full_name"]: t["abbreviation"] for t in teams.get_teams()}
TEAM_CODES["LA Clippers"] = "LAC"


def load_odds(season: str) -> pd.DataFrame:
    """one row per game from the odds file with tricodes and the home spread in betting sign"""
    with sqlite3.connect(f"file:{ODDS_DB}?mode=ro", uri=True) as con:
        raw = pd.read_sql(f'select * from "{season}"', con)

    # stop if a team name has no tricode since the join would silently drop its games
    names = set(raw["Home"]) | set(raw["Away"])
    unknown = names - set(TEAM_CODES)
    if unknown:
        raise ValueError(f"no tricode for {sorted(unknown)}")

    odds = pd.DataFrame({
        "date": pd.to_datetime(raw["Date"]),
        "home": raw["Home"].map(TEAM_CODES),
        "away": raw["Away"].map(TEAM_CODES),
        # the file has positive spread when home is favoured so flip it to the usual minus for favourite
        "spread_home": -raw["Spread"],
        "ml_home": raw["ML_Home"],
        "ml_away": raw["ML_Away"],
        # kept to check the join against our own results
        "odds_margin": raw["Win_Margin"],
    })
    return odds.sort_values(["date", "home"]).reset_index(drop=True)


def match_odds(season: str) -> pd.DataFrame:
    """odds joined to the regular season games with a check that both agree on the result"""
    games = list_games(season)
    odds = load_odds(season)

    # one to one so a duplicate odds row raises instead of doubling a game
    joined = games.merge(odds, on=["date", "home", "away"], how="left", validate="one_to_one")

    matched = joined["ml_home"].notna()
    print(f"{season}: {matched.sum()}/{len(games)} games matched to odds")
    if (~matched).any():
        print(joined.loc[~matched, ["game_id", "date", "home", "away"]].to_string(index=False))

    # flag games where the odds file has a different result so they can be dropped later
    joined = joined[matched].copy()
    joined["odds_margin_ok"] = joined["odds_margin"] == joined["home_pts"] - joined["away_pts"]
    n_bad = (~joined["odds_margin_ok"]).sum()
    print(f"{season}: {n_bad} matched games where the odds file disagrees on the result")

    cols = ["game_id", "season", "date", "home", "away", "spread_home", "ml_home", "ml_away", "odds_margin_ok"]
    return joined[cols].reset_index(drop=True)


def american_to_prob(ml):
    """american moneyline to the win probability it pays out at including the vig"""
    ml = np.asarray(ml, dtype=float)
    # favourites like -250 risk 250 to win 100 and underdogs like +205 risk 100 to win 205
    return np.where(ml < 0, -ml, 100) / (np.abs(ml) + 100)


def devig(ml_home, ml_away, method: str = "normalise"):
    """home win probability with the bookmaker margin taken out"""
    q_home = american_to_prob(ml_home)
    q_away = american_to_prob(ml_away)

    if method == "normalise":
        # scale both sides down so they add to one
        return q_home / (q_home + q_away)
    if method == "midpoint":
        # halfway between the price to back home and the price to back away read as a home price
        return (q_home + (1 - q_away)) / 2
    raise ValueError(f"unknown method {method!r}")


def build_odds(season: str) -> pd.DataFrame:
    """matched odds with home win probability under both vig methods and the drift mu saved to parquet"""
    odds = match_odds(season)

    odds["p_normalise"] = devig(odds["ml_home"], odds["ml_away"], "normalise")
    odds["p_midpoint"] = devig(odds["ml_home"], odds["ml_away"], "midpoint")

    # expected home margin over the game is minus the home spread
    odds["mu"] = -odds["spread_home"]

    # a home favourite on the moneyline should also be favoured on the spread
    clash = (odds["p_normalise"] > 0.5) != (odds["mu"] > 0)
    print(f"{season}: {clash.sum()} games where the spread and moneyline disagree on the favourite")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    odds.to_parquet(PROCESSED_DIR / f"odds_{season}.parquet", index=False)
    return odds
