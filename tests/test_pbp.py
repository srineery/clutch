"""tests for the play by play module using fake nba responses"""
import json

import pandas as pd
import pytest

from clutch.data import pbp


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    # point data folders at a temp dir and skip all the sleeps
    monkeypatch.setattr(pbp, "RAW_DIR", tmp_path / "raw" / "pbp")
    monkeypatch.setattr(pbp, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(pbp.time, "sleep", lambda s: None)


# list games

def fake_finder(rows, calls):
    class FakeFinder:
        def __init__(self, **kwargs):
            calls.append(kwargs)

        def get_data_frames(self):
            return [pd.DataFrame(rows)]

    return FakeFinder


GAME_ROWS = [
    # normal game
    {"GAME_ID": "0022400001", "GAME_DATE": "2024-10-22", "TEAM_ABBREVIATION": "BOS", "MATCHUP": "BOS vs. NYK", "PTS": 132},
    {"GAME_ID": "0022400001", "GAME_DATE": "2024-10-22", "TEAM_ABBREVIATION": "NYK", "MATCHUP": "NYK @ BOS", "PTS": 109},
    # neutral site where both rows use the away format
    {"GAME_ID": "0022400147", "GAME_DATE": "2024-11-02", "TEAM_ABBREVIATION": "MIA", "MATCHUP": "MIA @ WAS", "PTS": 118},
    {"GAME_ID": "0022400147", "GAME_DATE": "2024-11-02", "TEAM_ABBREVIATION": "WAS", "MATCHUP": "MIA @ WAS", "PTS": 98},
    # not regular season so it should get dropped
    {"GAME_ID": "0062400001", "GAME_DATE": "2024-12-17", "TEAM_ABBREVIATION": "MIL", "MATCHUP": "MIL vs. OKC", "PTS": 97},
    {"GAME_ID": "0062400001", "GAME_DATE": "2024-12-17", "TEAM_ABBREVIATION": "OKC", "MATCHUP": "OKC @ MIL", "PTS": 81},
]


def test_list_games_one_row_per_game(monkeypatch):
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(GAME_ROWS, []))
    games = pbp.list_games("2024-25")

    assert list(games.columns) == [
        "game_id", "season", "date", "home", "away", "neutral_site", "home_pts", "away_pts"
    ]
    assert games["game_id"].tolist() == ["0022400001", "0022400147"]

    normal, neutral = games.iloc[0], games.iloc[1]
    assert (normal["home"], normal["away"], normal["neutral_site"]) == ("BOS", "NYK", False)
    assert (neutral["home"], neutral["away"], neutral["neutral_site"]) == ("WAS", "MIA", True)
    assert (normal["home_pts"], normal["away_pts"]) == (132, 109)
    assert (neutral["home_pts"], neutral["away_pts"]) == (98, 118)
    assert pd.api.types.is_datetime64_any_dtype(games["date"])


def test_list_games_uses_cache(monkeypatch):
    calls = []
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(GAME_ROWS, calls))
    first = pbp.list_games("2024-25")
    second = pbp.list_games("2024-25")

    assert len(calls) == 1
    assert (pbp.PROCESSED_DIR / "games_2024-25.parquet").exists()
    pd.testing.assert_frame_equal(first, second, check_dtype=False)


def test_list_games_rejects_inconsistent_rows(monkeypatch):
    bad = [
        {"GAME_ID": "0022400002", "GAME_DATE": "2024-10-23", "TEAM_ABBREVIATION": "LAL", "MATCHUP": "LAL vs. DEN", "PTS": 100},
        {"GAME_ID": "0022400002", "GAME_DATE": "2024-10-23", "TEAM_ABBREVIATION": "DEN", "MATCHUP": "DEN @ PHX", "PTS": 90},
    ]
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(bad, []))
    with pytest.raises(ValueError):
        pbp.list_games("2024-25")


# fetch game

GOOD = {"meta": {}, "game": {"gameId": "0022400001", "actions": [{"period": 1, "clock": "PT12M00.00S"}]}}


def fake_pbp(responses, calls):
    # each call uses the next response and exceptions get raised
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


def test_fetch_game_retries_then_works(monkeypatch):
    calls = []
    responses = [TimeoutError("slow"), ConnectionError("reset"), GOOD]
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp(responses, calls))
    assert pbp.fetch_game("0022400001", "2024-25") == GOOD
    assert len(calls) == 3


def test_fetch_game_gives_up(monkeypatch):
    calls = []
    responses = [TimeoutError("slow")] * pbp.MAX_RETRIES
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp(responses, calls))
    with pytest.raises(RuntimeError):
        pbp.fetch_game("0022400001", "2024-25")
    assert len(calls) == pbp.MAX_RETRIES
    assert not (pbp.RAW_DIR / "2024-25" / "0022400001.json").exists()


def test_fetch_game_empty_response_is_retried(monkeypatch):
    calls = []
    empty = {"meta": {}, "game": {"actions": []}}
    monkeypatch.setattr(pbp, "PlayByPlayV3", fake_pbp([empty, GOOD], calls))
    assert pbp.fetch_game("0022400001", "2024-25") == GOOD
    assert len(calls) == 2


# fetch season

def test_fetch_season_skips_cached_and_keeps_going(monkeypatch, capsys):
    games = pd.DataFrame({"game_id": ["0022400001", "0022400002", "0022400003"]})
    monkeypatch.setattr(pbp, "list_games", lambda season: games)

    fetched = []

    def fake_fetch_game(game_id, season):
        fetched.append(game_id)
        if game_id == "0022400002":
            raise RuntimeError("gave up") from TimeoutError("slow")
        path = pbp.RAW_DIR / season / f"{game_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}")

    monkeypatch.setattr(pbp, "fetch_game", fake_fetch_game)

    assert pbp.fetch_season("2024-25") == ["0022400002"]
    assert fetched == ["0022400001", "0022400002", "0022400003"]
    assert "failed 0022400002" in capsys.readouterr().out

    # second run should see 2 cached and only retry the failed one
    assert pbp.fetch_season("2024-25") == ["0022400002"]
    assert "2 cached" in capsys.readouterr().out


def test_list_games_refetches_old_cache_without_points(monkeypatch):
    calls = []
    monkeypatch.setattr(pbp, "LeagueGameFinder", fake_finder(GAME_ROWS, calls))
    pbp.PROCESSED_DIR.mkdir(parents=True)
    pd.DataFrame({"game_id": ["0022400001"]}).to_parquet(pbp.PROCESSED_DIR / "games_2024-25.parquet")

    games = pbp.list_games("2024-25")
    assert len(calls) == 1
    assert "home_pts" in games.columns


# clock and margins

def test_parse_clock():
    clock = pd.Series(["PT12M00.00S", "PT11M32.00S", "PT00M00.50S"])
    assert pbp.parse_clock(clock).tolist() == [720.0, 692.0, 0.5]


def test_game_time_regulation_and_overtime():
    period = pd.Series([1, 2, 4, 5, 6])
    secs_left = pd.Series([720.0, 0.0, 0.0, 0.0, 150.0])
    t = pbp.game_time(period, secs_left)
    # tip off then half time then end of regulation then end of ot1 then middle of ot2
    assert t.tolist() == pytest.approx([0.0, 0.5, 1.0, 1 + 300 / 2880, 1 + 450 / 2880])


def action(period, clock, home="", away=""):
    return {"period": period, "clock": clock, "scoreHome": home, "scoreAway": away}


def test_to_margins_path():
    data = {"game": {"gameId": "0022400001", "actions": [
        action(1, "PT12M00.00S", "0", "0"),     # start of game
        action(1, "PT11M40.00S"),               # missed shot with a blank score
        action(1, "PT11M30.00S", "2", "0"),     # home scores 2
        action(1, "PT11M00.00S"),               # rebound with a blank score
        action(1, "PT10M00.00S", "2", "1"),     # away free throw 1
        action(1, "PT10M00.00S", "2", "2"),     # away free throw 2 at the same time
        action(2, "PT12M00.00S"),               # start of 2nd with no change
        action(4, "PT00M00.00S", "2", "2"),     # end of regulation still tied
        action(5, "PT04M00.00S", "5", "2"),     # home 3 in overtime
    ]}}
    m = pbp.to_margins(data)

    assert (m["game_id"] == "0022400001").all()
    assert m["x"].tolist() == [0, 2, 0, 3]
    assert m["t"].iloc[0] == 0.0
    assert m["t"].iloc[2] == pytest.approx(120 / 2880)    # only the last free throw is kept
    assert m["t"].iloc[-1] > 1                            # overtime goes past t = 1
    assert m["t"].is_monotonic_increasing


def test_to_margins_ignores_stale_score_after_buzzer():
    # like game 0022301202 where the replay and end rows repeat the score from before the last shot
    data = {"game": {"gameId": "0022301202", "actions": [
        action(1, "PT12M00.00S", "0", "0"),
        action(4, "PT00M05.40S", "119", "112"),
        action(4, "PT00M00.30S", "122", "112"),     # buzzer 3
        action(4, "PT00M00.00S", "119", "112"),     # instant replay with the old score
        action(4, "PT00M00.00S", "119", "112"),     # end of 4th with the old score
    ]}}
    m = pbp.to_margins(data)

    assert m["x"].tolist() == [0, 7, 10]


def test_build_margins_checks_final_margin(monkeypatch, capsys):
    games = pd.DataFrame({
        "game_id": ["0022400001", "0022400002", "0022400003"],
        "home": ["BOS", "LAL", "MIA"], "away": ["NYK", "DEN", "WAS"],
        "home_pts": [3, 100, 90], "away_pts": [0, 99, 80],
    })
    monkeypatch.setattr(pbp, "list_games", lambda season: games)

    raw = {
        # matches the result
        "0022400001": [action(1, "PT12M00.00S", "0", "0"), action(4, "PT00M00.00S", "3", "0")],
        # play by play says 100 97 but the box score says 100 99
        "0022400002": [action(1, "PT12M00.00S", "0", "0"), action(4, "PT00M00.00S", "100", "97")],
        # 0022400003 not downloaded
    }
    folder = pbp.RAW_DIR / "2024-25"
    folder.mkdir(parents=True)
    for gid, acts in raw.items():
        (folder / f"{gid}.json").write_text(json.dumps({"game": {"gameId": gid, "actions": acts}}))

    margins = pbp.build_margins("2024-25")
    out = capsys.readouterr().out
    assert set(margins["game_id"]) == {"0022400001", "0022400002"}
    assert "1 games not downloaded" in out
    assert "1 final margins don't match" in out

    saved = pd.read_parquet(pbp.PROCESSED_DIR / "games_2024-25.parquet").set_index("game_id")
    assert saved.loc["0022400001", "margin_ok"]
    assert not saved.loc["0022400002", "margin_ok"]
    assert (pbp.PROCESSED_DIR / "margins_2024-25.parquet").exists()
