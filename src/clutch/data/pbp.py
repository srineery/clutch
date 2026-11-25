"""Play-by-play ingestion (nba_api PlayByPlayV3) and score-margin paths X_t."""
import json
import time
from pathlib import Path

import pandas as pd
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
    """One row per regular season game: game_id, season, date, home, away, neutral_site."""
    path = PROCESSED_DIR / f"games_{season}.parquet"
    if path.exists():
        return pd.read_parquet(path)

    rows = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable=SEASON_TYPE,
        league_id_nullable=LEAGUE_ID,
        timeout=REQUEST_TIMEOUT,
    ).get_data_frames()[0]
    time.sleep(PAUSE_SECONDS)

    # each game comes back twice (one row per team)
    # matchup is either "HOME vs. AWAY" or "AWAY @ HOME" so read the teams off the text
    is_at = rows["MATCHUP"].str.contains(" @ ", regex=False)
    teams = rows["MATCHUP"].str.split(r" @ | vs\. ", regex=True, expand=True)
    rows["home"] = teams[1].where(is_at, teams[0])
    rows["away"] = teams[0].where(is_at, teams[1])
    rows["is_at"] = is_at

    games = rows.groupby("GAME_ID").agg(
        date=("GAME_DATE", "first"),
        home=("home", "first"),
        away=("away", "first"),
        n_home=("home", "nunique"),
        n_away=("away", "nunique"),
        n_at=("is_at", "sum"),
    ).reset_index()
    games = games.rename(columns={"GAME_ID": "game_id"})

    # both rows should agree on who is home and away
    if (games["n_home"] != 1).any() or (games["n_away"] != 1).any():
        raise ValueError("rows for the same game disagree on home/away")

    # neutral site is if both rows for a game have " @ " in the matchup
    games["neutral_site"] = games["n_at"] == 2

    # regular season games have game_id starting with "002", remove anything else (playoffs, cup final etc.)
    games = games[games["game_id"].str.startswith("002")].copy()

    games["season"] = season
    games["date"] = pd.to_datetime(games["date"])
    games = games[["game_id", "season", "date", "home", "away", "neutral_site"]]
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(path, index=False)
    return games


def fetch_game(game_id: str, season: str) -> dict:
    """Raw PlayByPlayV3 json for one game, downloaded once then read from RAW_DIR/<season>/."""
    path = RAW_DIR / season / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text())

    # retry with backoff (2s, 4s, ...) since nba.com times out sometimes
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            data = PlayByPlayV3(game_id=game_id, timeout=REQUEST_TIMEOUT).get_dict()
            # sometimes a "successful" response has no plays in it, don't cache that
            if not data.get("game", {}).get("actions"):
                raise ValueError(f"empty play-by-play for {game_id}")
            break
        except Exception as err:
            last_error = err
            if attempt < MAX_RETRIES:
                time.sleep(BACKOFF_BASE ** attempt)
    else:
        raise RuntimeError(f"failed to fetch {game_id} after {MAX_RETRIES} tries") from last_error

    time.sleep(PAUSE_SECONDS)

    # write to a .tmp file then rename so a ctrl-c mid write can't leave a broken cache file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return data


def fetch_season(season: str, print_every: int = 25) -> list[str]:
    """Fetch every game in a season. Cached games are skipped, returns the game_ids that failed."""
    games = list_games(season)
    game_ids = games["game_id"].tolist()
    total = len(game_ids)

    already = sum((RAW_DIR / season / f"{g}.json").exists() for g in game_ids)
    print(f"{season}: {total} games, {already} cached, {total - already} to download")

    failed = []
    downloaded = 0
    start = time.time()

    for i, game_id in enumerate(game_ids, start=1):
        cached = (RAW_DIR / season / f"{game_id}.json").exists()
        try:
            fetch_game(game_id, season)
            if not cached:
                downloaded += 1
        except RuntimeError as err:
            # don't stop the whole season for one bad game, re-running will retry it
            failed.append(game_id)
            print(f"  failed {game_id}: {err.__cause__!r}")

        if i % print_every == 0 or i == total:
            # eta based only on games actually downloaded (cached ones are instant)
            per_game = (time.time() - start) / downloaded if downloaded else 0
            mins_left = per_game * (total - i) / 60
            print(f"  {i}/{total} | {downloaded} downloaded | {len(failed)} failed | ~{mins_left:.0f} min left")

    print(f"{season}: done, {len(failed)} failed {failed if failed else ''}")
    return failed
