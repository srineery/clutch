"""tests for the odds module using a small fake odds file"""
import sqlite3

import pandas as pd
import pytest

from clutch.data import odds


def make_db(path, rows, season="2024-25"):
    with sqlite3.connect(path) as con:
        pd.DataFrame(rows).to_sql(season, con, index=False)


ROW = {"Date": "2024-10-22", "Home": "Boston Celtics", "Away": "New York Knicks", "OU": 221.5,
       "Spread": 6.0, "ML_Home": -250, "ML_Away": 205, "Points": 241, "Win_Margin": 23}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "ODDS_DB", tmp_path / "OddsData.sqlite")
    monkeypatch.setattr(odds, "PROCESSED_DIR", tmp_path / "processed")


def test_load_odds_maps_teams_and_flips_spread():
    clippers = ROW | {"Date": "2024-10-23", "Home": "LA Clippers", "Away": "Phoenix Suns",
                      "Spread": -1.5, "ML_Home": 105, "ML_Away": -125, "Win_Margin": 3}
    make_db(odds.ODDS_DB, [clippers, ROW])
    o = odds.load_odds("2024-25")

    assert list(o.columns) == ["date", "home", "away", "spread_home", "ml_home", "ml_away", "odds_margin"]
    assert o["home"].tolist() == ["BOS", "LAC"]       # sorted by date and short clippers name mapped
    assert o["away"].tolist() == ["NYK", "PHX"]
    assert o["spread_home"].tolist() == [-6.0, 1.5]   # home favourite gets a minus spread
    assert o["ml_home"].tolist() == [-250, 105]
    assert pd.api.types.is_datetime64_any_dtype(o["date"])


def test_load_odds_rejects_unknown_team():
    make_db(odds.ODDS_DB, [ROW | {"Away": "Seattle SuperSonics"}])
    with pytest.raises(ValueError, match="Seattle SuperSonics"):
        odds.load_odds("2024-25")


GAMES = pd.DataFrame({
    "game_id": ["0022400001", "0022400002", "0022400003"],
    "season": "2024-25",
    "date": pd.to_datetime(["2024-10-22", "2024-10-22", "2024-10-23"]),
    "home": ["BOS", "LAL", "DET"], "away": ["NYK", "MIN", "IND"],
    "home_pts": [132.0, 110.0, 100.0], "away_pts": [109.0, 103.0, 115.0],
})


def test_match_odds_joins_and_flags_bad_results(monkeypatch, capsys):
    monkeypatch.setattr(odds, "list_games", lambda season: GAMES)
    lakers = ROW | {"Home": "Los Angeles Lakers", "Away": "Minnesota Timberwolves", "Win_Margin": 99}
    playoff = ROW | {"Date": "2025-05-01"}
    # pistons game has no odds row
    make_db(odds.ODDS_DB, [ROW, lakers, playoff])
    m = odds.match_odds("2024-25")

    assert m["game_id"].tolist() == ["0022400001", "0022400002"]   # unmatched and playoff rows gone
    assert m["odds_margin_ok"].tolist() == [True, False]           # lakers result disagrees
    assert m["spread_home"].tolist() == [-6.0, -6.0]
    out = capsys.readouterr().out
    assert "2/3 games matched" in out
    assert "0022400003" in out


def test_match_odds_rejects_duplicate_odds_rows(monkeypatch):
    monkeypatch.setattr(odds, "list_games", lambda season: GAMES)
    make_db(odds.ODDS_DB, [ROW, ROW])
    with pytest.raises(pd.errors.MergeError):
        odds.match_odds("2024-25")


def test_american_to_prob():
    assert odds.american_to_prob([-250, 205, 100, -100]) == pytest.approx([250 / 350, 100 / 305, 0.5, 0.5])


def test_devig_both_methods():
    # celtics -250 knicks +205 adds to about 1.04 before the vig comes out
    assert odds.devig(-250, 205, "normalise") == pytest.approx((250 / 350) / (250 / 350 + 100 / 305))
    assert odds.devig(-250, 205, "midpoint") == pytest.approx((250 / 350 + 205 / 305) / 2)

    # an even game is a coin flip either way and both methods agree on who is favoured
    for method in ["normalise", "midpoint"]:
        assert odds.devig(-110, -110, method) == pytest.approx(0.5)
        assert odds.devig(150, -180, method) < 0.5


def test_devig_rejects_unknown_method():
    with pytest.raises(ValueError, match="shin"):
        odds.devig(-110, -110, "shin")


def test_build_odds_adds_probabilities_and_mu(monkeypatch, capsys):
    monkeypatch.setattr(odds, "list_games", lambda season: GAMES)
    # lakers are favoured on the spread but the underdog on the moneyline
    lakers = ROW | {"Home": "Los Angeles Lakers", "Away": "Minnesota Timberwolves",
                    "Spread": 1.0, "ML_Home": 110, "ML_Away": -130, "Win_Margin": 7}
    make_db(odds.ODDS_DB, [ROW, lakers])
    o = odds.build_odds("2024-25")

    assert o["mu"].tolist() == [6.0, 1.0]
    assert o["p_normalise"].iloc[0] == pytest.approx(odds.devig(-250, 205, "normalise"))
    assert o["p_midpoint"].iloc[0] == pytest.approx(odds.devig(-250, 205, "midpoint"))
    assert "1 games where the spread and moneyline disagree" in capsys.readouterr().out

    saved = pd.read_parquet(odds.PROCESSED_DIR / "odds_2024-25.parquet")
    pd.testing.assert_frame_equal(saved, o)
