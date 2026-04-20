import pandas as pd

from plp.features.elo import DEFAULT_ELO, compute_elo


def _fake_matches():
    return pd.DataFrame(
        [
            {
                "match_id": 0,
                "date": pd.Timestamp("2020-08-01"),
                "season": "2020-2021",
                "home_team": "A",
                "away_team": "B",
                "home_goals": 2,
                "away_goals": 0,
                "result": "H",
            },
            {
                "match_id": 1,
                "date": pd.Timestamp("2020-08-08"),
                "season": "2020-2021",
                "home_team": "B",
                "away_team": "A",
                "home_goals": 1,
                "away_goals": 1,
                "result": "D",
            },
            {
                "match_id": 2,
                "date": pd.Timestamp("2020-08-15"),
                "season": "2020-2021",
                "home_team": "A",
                "away_team": "C",
                "home_goals": 0,
                "away_goals": 3,
                "result": "A",
            },
        ]
    )


def test_elo_starts_at_1500():
    df = _fake_matches()
    out = compute_elo(df)
    assert out.loc[0, "home_elo_pre"] == DEFAULT_ELO
    assert out.loc[0, "away_elo_pre"] == DEFAULT_ELO


def test_elo_moves_in_right_direction():
    df = _fake_matches()
    out = compute_elo(df)
    # After A beats B 2-0, A's rating before match 1 should be > 1500 > B's.
    # In match 1, A is away (so away_elo_pre), B is home (home_elo_pre).
    assert out.loc[1, "away_elo_pre"] > DEFAULT_ELO
    assert out.loc[1, "home_elo_pre"] < DEFAULT_ELO


def test_elo_no_leakage_for_current_match():
    """The elo_pre value for a match should not be affected by that match's own result."""
    df = _fake_matches()
    out = compute_elo(df)
    # Match 0: both 1500 (neither team has played yet).
    assert out.loc[0, "elo_diff"] == 0.0


def test_between_season_regression():
    rows = [
        {
            "match_id": i,
            "date": pd.Timestamp("2020-08-01") + pd.Timedelta(days=i * 7),
            "season": "2020-2021",
            "home_team": "A",
            "away_team": "B",
            "home_goals": 5,
            "away_goals": 0,
            "result": "H",
        }
        for i in range(5)
    ]
    # One new-season match where A and B play again
    rows.append(
        {
            "match_id": 5,
            "date": pd.Timestamp("2021-08-15"),
            "season": "2021-2022",
            "home_team": "A",
            "away_team": "B",
            "home_goals": 1,
            "away_goals": 1,
            "result": "D",
        }
    )
    df = pd.DataFrame(rows)
    out = compute_elo(df)
    # After 5 big wins, A's rating far above 1500 in-season.
    # At the start of next season, the gap to 1500 should be ~2/3 of what it was.
    pre_new_season_a = out.loc[5, "home_elo_pre"]
    end_old_season_a_gap = out.loc[4, "home_elo_pre"] - 1500  # pre-match 5 in old season
    assert pre_new_season_a < 1500 + end_old_season_a_gap  # strictly less (regressed)
