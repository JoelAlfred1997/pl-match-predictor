import pandas as pd

from plp.features.form import compute_form, compute_rest_days


def _synthetic():
    return pd.DataFrame(
        [
            {
                "match_id": i,
                "date": pd.Timestamp("2020-08-01") + pd.Timedelta(days=i * 7),
                "season": "2020-2021",
                "home_team": "A" if i % 2 == 0 else "B",
                "away_team": "B" if i % 2 == 0 else "A",
                "home_goals": 2,
                "away_goals": 1,
                "home_shots": 15,
                "away_shots": 8,
                "home_sot": 5,
                "away_sot": 3,
                "home_corners": 6,
                "away_corners": 4,
                "result": "H",
            }
            for i in range(8)
        ]
    )


def test_rolling_excludes_current_match():
    df = _synthetic()
    out = compute_form(df, windows=(3,))
    # First row: no prior history, rolling should be NaN
    first = out.iloc[0]
    assert pd.isna(first["home_goals_for_roll3"]) or first["home_goals_for_roll3"] == 0


def test_rest_days_computed():
    df = _synthetic()
    out = compute_rest_days(df)
    assert "home_rest_days" in out.columns
    assert "away_rest_days" in out.columns
    # Gap between consecutive matches is 7 days; each team plays every match here.
    assert (out["home_rest_days"].dropna() == 7).all()
