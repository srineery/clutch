"""Offline tests for clutch.data.pbp. NBA.com is replaced by fakes; no network needed."""
import json

import pandas as pd
import pytest

from clutch.data import pbp


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Point all data paths at a temp folder and remove sleeps."""
    monkeypatch.setattr(pbp, "RAW_DIR", tmp_path / "raw" / "pbp")
    monkeypatch.setattr(pbp, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(pbp.time, "sleep", lambda s: None)


# ---------- list_games ----------

def fake_finder(rows, calls):
    class FakeFinder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def get_data_frames(self):
            return [pd.DataFrame(rows)]

    return FakeFinder


GAME_ROWS = [
    # normal game: one "vs." row (home) and one "@" row (away)
    {"GAME_ID": "0022400001", "GAME_DATE": "2024-10-22", "TEAM_ABBREVIATION": "BOS", "MATCHUP": "BOS vs. NYK"},
    {"GAME_ID": "0022400001", "GAME_DATE": "2024-10-22", "TEAM_ABBREVIATION": "NYK", "MATCHUP": "NYK @ BOS"},
    # neutral site: "@" on both rows
    {"GAME_ID": "0022400147", "GAME_DATE": "2024-11-02", "TEAM_ABBREVIATION": "MIA", "MATCHUP": "MIA @ WAS"},
    {"GAME_ID": "0022400147", "GAME_DATE": "2024-11-02", "TEAM_ABBREVIATION": "WAS", "MATCHUP": "MIA @ WAS"},
    # not a regular-season ID: must be dropped
    {"GAME_ID": "0062400001", "GAME_DATE": "2024-12-17", "TEAM_ABBREVIATION": "MIL", "MATCHUP": "MIL vs. OKC"},
    {"GAME_ID": "0062400001", "GAME_DATE": "2024-12-17", "TEAM_ABBREVIATION": "OKC", "MATCHUP": "OKC @ MIL"},
]


def test_list_games_one_row_per_game_with_home_away(monkeypatch):
    calls = []
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(GAME_ROWS, calls))
    games = pbp.list_games("2024-25")

    assert list(games.columns) == ["game_id", "season", "date", "home", "away", "neutral_site"]
    assert games["game_id"].tolist() == ["0022400001", "0022400147"]
    normal = games.iloc[0]
    assert (normal["home"], normal["away"], normal["neutral_site"]) == ("BOS", "NYK", False)
    neutral = games.iloc[1]
    assert (neutral["home"], neutral["away"], neutral["neutral_site"]) == ("WAS", "MIA", True)
    assert pd.api.types.is_datetime64_any_dtype(games["date"])


def test_list_games_uses_cache_on_second_call(monkeypatch):
    calls = []
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(GAME_ROWS, calls))
    first = pbp.list_games("2024-25")
    second = pbp.list_games("2024-25")

    assert len(calls) == 1
    assert (pbp.PROCESSED_DIR / "games_2024-25.parquet").exists()
    pd.testing.assert_frame_equal(first, second, check_dtype=False)


def test_list_games_rejects_inconsistent_rows(monkeypatch):
    bad = [
        {"GAME_ID": "0022400002", "GAME_DATE": "2024-10-23", "TEAM_ABBREVIATION": "LAL", "MATCHUP": "LAL vs. DEN"},
        {"GAME_ID": "0022400002", "GAME_DATE": "2024-10-23", "TEAM_ABBREVIATION": "DEN", "MATCHUP": "DEN @ PHX"},
    ]
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(bad, []))
    with pytest.raises(ValueError):
        pbp.list_games("2024-25")


# ---------- fetch_game ----------

GOOD = {"meta": {}, "game": {"gameId": "0022400001", "actions": [{"period": 1, "clock": "PT12M00.00S"}]}}


def fake_pbp(responses, calls):
    """Each call pops the next response; an Exception instance is raised instead of returned."""
    class FakePBP:
        def __init__(self, **kwargs):
            calls.append(kwargs)
            self.response = responses.pop(0)

        def get_dict(self):
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    return FakePBP


def test_fetch_game_downloads_then_uses_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp([GOOD], calls))
    first = pbp.fetch_game("0022400001", "2024-25")
    second = pbp.fetch_game("0022400001", "2024-25")

    assert first == second == GOOD
    assert len(calls) == 1
    path = pbp.RAW_DIR / "2024-25" / "0022400001.json"
    assert json.loads(path.read_text()) == GOOD
    assert not list(path.parent.glob("*.tmp"))


def test_fetch_game_retries_then_succeeds(monkeypatch):
    calls = []
    responses = [TimeoutError("slow"), ConnectionError("reset"), GOOD]
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp(responses, calls))
    assert pbp.fetch_game("0022400001", "2024-25") == GOOD
    assert len(calls) == 3


def test_fetch_game_gives_up_after_max_retries(monkeypatch):
    calls = []
    responses = [TimeoutError("slow")] * pbp.MAX_RETRIES
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp(responses, calls))
    with pytest.raises(RuntimeError):
        pbp.fetch_game("0022400001", "2024-25")
    assert len(calls) == pbp.MAX_RETRIES
    assert not (pbp.RAW_DIR / "2024-25" / "0022400001.json").exists()


def test_fetch_game_treats_empty_response_as_failure(monkeypatch):
    calls = []
    empty = {"meta": {}, "game": {"actions": []}}
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp([empty, GOOD], calls))
    assert pbp.fetch_game("0022400001", "2024-25") == GOOD
    assert len(calls) == 2
