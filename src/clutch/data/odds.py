"""closing spreads and moneylines matched to games with the vig removed"""
import sqlite3
from pathlib import Path

import pandas as pd
from nba_api.stats.static import teams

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
