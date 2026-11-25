"""play by play download and score margin paths"""
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import LeagueGameFinder, PlayByPlayV3

# paths
REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "pbp"
PROCESSED_DIR = DATA_DIR / "processed"

# nba request settings
LEAGUE_ID = "00"
SEASON_TYPE = "Regular Season"
REQUEST_TIMEOUT = 30
PAUSE_SECONDS = 1.0
MAX_RETRIES = 3
BACKOFF_BASE = 2


def list_games(season: str) -> pd.DataFrame:
    """one row per regular season game with teams date neutral site and final points"""
    path = PROCESSED_DIR / f"games_{season}.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        # older cache files have no points so refetch those
        if "home_pts" in cached.columns:
            return cached

    rows = LeagueGameFinder(
        season_nullable=season,
        season_type_nullable=SEASON_TYPE,
        league_id_nullable=LEAGUE_ID,
        timeout=REQUEST_TIMEOUT,
    ).get_data_frames()[0]
    time.sleep(PAUSE_SECONDS)

    # each game comes back twice and the matchup text names both teams so read home and away off it
    is_at = rows["MATCHUP"].str.contains(" @ ", regex=False)
    teams = rows["MATCHUP"].str.split(r" @ | vs\. ", regex=True, expand=True)
    rows["home"] = teams[1].where(is_at, teams[0])
    rows["away"] = teams[0].where(is_at, teams[1])
    rows["is_at"] = is_at

    # final points for each side used later to check the margins
    rows["home_pts"] = rows["PTS"].where(rows["TEAM_ABBREVIATION"] == rows["home"])
    rows["away_pts"] = rows["PTS"].where(rows["TEAM_ABBREVIATION"] == rows["away"])

    games = rows.groupby("GAME_ID").agg(
        date=("GAME_DATE", "first"),
        home=("home", "first"),
        away=("away", "first"),
        n_home=("home", "nunique"),
        n_away=("away", "nunique"),
        n_at=("is_at", "sum"),
        home_pts=("home_pts", "max"),
        away_pts=("away_pts", "max"),
    ).reset_index()
    games = games.rename(columns={"GAME_ID": "game_id"})

    # both rows should agree on who is home and away
    if (games["n_home"] != 1).any() or (games["n_away"] != 1).any():
        raise ValueError("rows for the same game disagree on home/away")

    # neutral site is when both rows for a game use the away format
    games["neutral_site"] = games["n_at"] == 2

    # regular season game ids start with 002 so drop anything else like playoffs or the cup final
    games = games[games["game_id"].str.startswith("002")].copy()

    games["season"] = season
    games["date"] = pd.to_datetime(games["date"])
    games = games[["game_id", "season", "date", "home", "away", "neutral_site", "home_pts", "away_pts"]]
    games = games.sort_values(["date", "game_id"]).reset_index(drop=True)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(path, index=False)
    return games


def fetch_game(game_id: str, season: str) -> dict:
    """raw play by play json for one game downloaded once then read from the cache"""
    path = RAW_DIR / season / f"{game_id}.json"
    if path.exists():
        return json.loads(path.read_text())

    # retry with growing waits since nba times out sometimes
    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            data = PlayByPlayV3(game_id=game_id, timeout=REQUEST_TIMEOUT).get_dict()
            # sometimes a response comes back with no plays so dont cache that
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

    # write to a temp file then rename so stopping mid write cant leave a broken cache file
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)
    return data


def fetch_season(season: str, print_every: int = 25) -> list[str]:
    """fetch every game in a season skipping cached ones and return the ids that failed"""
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
            # dont stop the whole season for one bad game since rerunning retries it
            failed.append(game_id)
            print(f"  failed {game_id}: {err.__cause__!r}")

        if i % print_every == 0 or i == total:
            # eta only counts games actually downloaded since cached ones are instant
            per_game = (time.time() - start) / downloaded if downloaded else 0
            mins_left = per_game * (total - i) / 60
            print(f"  {i}/{total} | {downloaded} downloaded | {len(failed)} failed | ~{mins_left:.0f} min left")

    print(f"{season}: done, {len(failed)} failed {failed if failed else ''}")
    return failed


# regulation maps to t between 0 and 1 and overtime carries on past 1 at the same rate
GAME_SECONDS = 4 * 720


def parse_clock(clock: pd.Series) -> pd.Series:
    """nba clock text to seconds left in the period"""
    parts = clock.str.extract(r"PT(\d+)M([\d.]+)S").astype(float)
    return parts[0] * 60 + parts[1]


def game_time(period: pd.Series, secs_left: pd.Series) -> pd.Series:
    """fraction of regulation played with overtime going past 1"""
    regulation = (720 * (period - 1) + (720 - secs_left)) / GAME_SECONDS
    overtime = 1 + (300 * (period - 5) + (300 - secs_left)) / GAME_SECONDS
    return pd.Series(np.where(period <= 4, regulation, overtime), index=period.index)


def to_margins(data: dict) -> pd.DataFrame:
    """home minus away margin path for one game with a row per score change"""
    game = data["game"]
    actions = pd.DataFrame(game["actions"])

    t = game_time(actions["period"], parse_clock(actions["clock"]))

    # scores are blank on plays where nobody scored so carry the last score forward
    home = pd.to_numeric(actions["scoreHome"], errors="coerce").ffill().fillna(0)
    away = pd.to_numeric(actions["scoreAway"], errors="coerce").ffill().fillna(0)

    # scores never go down so this ignores rows like replays that repeat an old score
    home = home.cummax()
    away = away.cummax()

    path = pd.DataFrame({"t": t, "x": (home - away).astype(int)})
    path = path.sort_values("t", kind="stable")

    # plays can share a timestamp like two free throws so keep the score after the last one
    path = path.drop_duplicates("t", keep="last")

    # only keep rows where the margin actually changes
    path = path[path["x"].diff() != 0]

    # make sure every path starts at tip off with a zero margin
    if path.empty or path["t"].iloc[0] > 0:
        path = pd.concat([pd.DataFrame({"t": [0.0], "x": [0]}), path])

    path.insert(0, "game_id", game["gameId"])
    return path.reset_index(drop=True)


def build_margins(season: str) -> pd.DataFrame:
    """margin paths for every cached game plus a check of each final margin against the result"""
    games = list_games(season)

    paths = []
    missing = []
    for game_id in games["game_id"]:
        if not (RAW_DIR / season / f"{game_id}.json").exists():
            missing.append(game_id)
            continue
        paths.append(to_margins(fetch_game(game_id, season)))

    if missing:
        print(f"{season}: {len(missing)} games not downloaded yet, skipped them")

    margins = pd.concat(paths, ignore_index=True)

    # final margin is the last point and overtime is any path going past 1
    finals = margins.groupby("game_id").agg(final_margin=("x", "last"), t_max=("t", "max"))
    finals["overtime"] = finals["t_max"] > 1
    games = games.drop(columns=["final_margin", "overtime", "margin_ok"], errors="ignore")
    games = games.merge(finals[["final_margin", "overtime"]], on="game_id", how="left")

    # check against the actual result
    games["margin_ok"] = games["final_margin"] == games["home_pts"] - games["away_pts"]
    bad = games[games["final_margin"].notna() & ~games["margin_ok"]]
    print(f"{season}: {len(paths)} games built, {len(bad)} final margins don't match the result")
    if len(bad):
        print(bad[["game_id", "home", "away", "final_margin", "home_pts", "away_pts"]].to_string(index=False))

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    margins.to_parquet(PROCESSED_DIR / f"margins_{season}.parquet", index=False)
    games.to_parquet(PROCESSED_DIR / f"games_{season}.parquet", index=False)
    return margins
