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
