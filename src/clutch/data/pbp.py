"""Play-by-play ingestion (nba_api PlayByPlayV3) and score-margin paths X_t."""
import time
import json
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3

# paths 
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "pbp"
PROCESSED_DIR = DATA_DIR / "processed"

# nba.com request settings
LEAGUE_ID = "00"                  
SEASON_TYPE = "Regular Season"
REQUEST_TIMEOUT = 30              
PAUSE_SECONDS = 1.0               
MAX_RETRIES = 3                   
BACKOFF_BASE = 2          


def list_games(season: str) -> pd.DataFrame:
    """Return one row per regular-season game for `season` (e.g. "2024-25").

    Columns: game_id, season, date, home, away, neutral_site. Cached as Parquet in PROCESSED_DIR.
    """
    path = PROCESSED_DIR / f"games_{season}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    finder = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable=SEASON_TYPE,
        league_id_nullable=LEAGUE_ID,
        timeout=REQUEST_TIMEOUT,
    )
    rows = finder.get_data_frames()[0]
    time.sleep(PAUSE_SECONDS)

    # neutral site is if both rows for a game have " @ " in the matchup 
    is_at = rows["MATCHUP"].str.contains(" @ ", regex=False)
    teams = rows["MATCHUP"].str.split(r" @ | vs\. ", regex=True, expand=True)
    rows = rows.assign(
        home=teams[1].where(is_at, teams[0]),
        away=teams[0].where(is_at, teams[1]),
        at_row=is_at,
    )

    games = (
        rows.groupby("GAME_ID")
        .agg(
            date=("GAME_DATE", "first"),
            home=("home", "first"),
            away=("away", "first"),
            n_home=("home", "nunique"),
            n_away=("away", "nunique"),
            n_at_rows=("at_row", "sum"),
        )
        .reset_index()
        .rename(columns={"GAME_ID": "game_id"})
    )
    if ((games["n_home"] != 1) | (games["n_away"] != 1)).any():
        raise ValueError("Rows for the same game disagree on home/away teams.")
    games["neutral_site"] = games["n_at_rows"] == 2

    # regular season games have game_id starting with "002", remove anything else (playoffs, summer league, etc.)
    games = games[games["game_id"].str.startswith("002")]

    games["season"] = season
    games["date"] = pd.to_datetime(games["date"])
    games = (
        games[["game_id", "season", "date", "home", "away", "neutral_site"]]
        .sort_values(["date", "game_id"])
        .reset_index(drop=True)
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(path, index=False)
    return games


def fetch_game(game_id: str, season: str) -> dict:
    """Return the raw PlayByPlayV3 response for one game, downloading only if not cached.

    Cached as JSON at RAW_DIR/<season>/<game_id>.json. Retries with exponential backoff.
    """
    path = RAW_DIR / season / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text())

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            data = PlayByPlayV3(game_id=game_id, timeout=REQUEST_TIMEOUT).get_dict()
            if not data.get("game", {}).get("actions"):
                raise ValueError(f"Empty play-by-play returned for game {game_id}")
            break
        except Exception as err:  # timeouts, connection errors, bad or empty responses
            last_error = err
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE ** attempt)
    else:
        raise RuntimeError(
            f"Failed to fetch game {game_id} after {MAX_RETRIES} attempts"
        ) from last_error

    time.sleep(PAUSE_SECONDS)

    # Write to a temporary file first, then rename, so an interrupted run never
    # leaves a half-written file that later looks like a valid cache hit.
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return data
