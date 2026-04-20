"""Rolling-form features per team, split by home/away."""

from __future__ import annotations

import numpy as np
import pandas as pd

# Stats we roll. (col_home, col_away) pairs from the match-level frame.
# When building team-level series we reshape to long form first.
STATS_COLS = ["goals_for", "goals_against", "shots", "sot", "corners", "points"]


def _to_team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """Reshape match-level frame into two rows per match (one per team)."""
    home = matches.rename(
        columns={
            "home_team": "team",
            "away_team": "opponent",
            "home_goals": "goals_for",
            "away_goals": "goals_against",
            "home_shots": "shots",
            "home_sot": "sot",
            "home_corners": "corners",
        }
    )[
        [
            "match_id",
            "date",
            "season",
            "team",
            "opponent",
            "goals_for",
            "goals_against",
            "shots",
            "sot",
            "corners",
            "result",
        ]
    ].copy()
    home["venue"] = "H"
    home["points"] = home["result"].map({"H": 3, "D": 1, "A": 0})

    away = matches.rename(
        columns={
            "away_team": "team",
            "home_team": "opponent",
            "away_goals": "goals_for",
            "home_goals": "goals_against",
            "away_shots": "shots",
            "away_sot": "sot",
            "away_corners": "corners",
        }
    )[
        [
            "match_id",
            "date",
            "season",
            "team",
            "opponent",
            "goals_for",
            "goals_against",
            "shots",
            "sot",
            "corners",
            "result",
        ]
    ].copy()
    away["venue"] = "A"
    away["points"] = away["result"].map({"A": 3, "D": 1, "H": 0})

    long = pd.concat([home, away], ignore_index=True)
    return long.sort_values(["team", "date"], kind="mergesort").reset_index(drop=True)


def _rolling_per_team(long_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """For each team, rolling mean over `window` matches using `closed='left'`
    so the current match is excluded (strict no-leakage)."""
    out = long_df[["match_id", "team", "venue"]].copy()
    for col in STATS_COLS:
        out[f"{col}_roll{window}"] = (
            long_df.groupby("team", group_keys=False)[col]
            .rolling(window, closed="left", min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
        )
    return out


def compute_form(matches: pd.DataFrame, windows=(5, 10)) -> pd.DataFrame:
    """Add home_*_rollN and away_*_rollN feature columns to `matches`."""
    long = _to_team_long(matches)
    df = matches.copy()

    for w in windows:
        rolled = _rolling_per_team(long, w)

        home = rolled[rolled["venue"] == "H"].drop(columns=["venue"])
        home = home.rename(columns={"team": "home_team"})
        home = home.rename(
            columns={c: f"home_{c}" for c in home.columns if c.endswith(f"_roll{w}")}
        )
        df = df.merge(home, on=["match_id", "home_team"], how="left")

        away = rolled[rolled["venue"] == "A"].drop(columns=["venue"])
        away = away.rename(columns={"team": "away_team"})
        away = away.rename(
            columns={c: f"away_{c}" for c in away.columns if c.endswith(f"_roll{w}")}
        )
        df = df.merge(away, on=["match_id", "away_team"], how="left")

    # Diff features the model can lean on directly.
    for w in windows:
        df[f"points_diff_roll{w}"] = df[f"home_points_roll{w}"] - df[f"away_points_roll{w}"]
        df[f"goal_diff_roll{w}"] = (
            df[f"home_goals_for_roll{w}"] - df[f"home_goals_against_roll{w}"]
        ) - (df[f"away_goals_for_roll{w}"] - df[f"away_goals_against_roll{w}"])
    return df


def compute_rest_days(matches: pd.DataFrame) -> pd.DataFrame:
    """Days since the team's previous match, separately for home and away."""
    long = _to_team_long(matches)
    long["last_date"] = long.groupby("team")["date"].shift(1)
    long["rest_days"] = (long["date"] - long["last_date"]).dt.days
    long["rest_days"] = long["rest_days"].clip(upper=60)  # off-season cap

    home = long[long["venue"] == "H"][["match_id", "rest_days"]].rename(
        columns={"rest_days": "home_rest_days"}
    )
    away = long[long["venue"] == "A"][["match_id", "rest_days"]].rename(
        columns={"rest_days": "away_rest_days"}
    )

    df = matches.merge(home, on="match_id", how="left").merge(away, on="match_id", how="left")
    df["rest_diff"] = df["home_rest_days"] - df["away_rest_days"]
    return df


def compute_h2h(matches: pd.DataFrame, window: int = 6) -> pd.DataFrame:
    """Home team's PPG in the last `window` meetings between these two teams
    (either venue), as-of the current match.
    """
    df = matches.sort_values("date", kind="mergesort").reset_index(drop=True).copy()

    # Build an unordered pair key so (Arsenal, Chelsea) == (Chelsea, Arsenal)
    pair = np.where(
        df["home_team"] < df["away_team"],
        df["home_team"] + "|" + df["away_team"],
        df["away_team"] + "|" + df["home_team"],
    )
    df["_pair"] = pair

    # For each row, points the *home team* got in that match (regardless of venue).
    df["_home_points_this_match"] = df["result"].map({"H": 3, "D": 1, "A": 0}).astype(float)

    # We need, for each row, the mean of _home_points_this_match over the
    # previous `window` rows with the same _pair. We re-key per-row: swap so
    # the 'home team' perspective is consistent across the pair's history.
    #
    # Trick: compute rolling mean on the pair, but on a series where each row
    # is "points earned by the team that is home *today*". That requires a
    # row-specific transformation, so we loop small groups.

    out = np.full(len(df), np.nan)
    for _pair_key, idx in df.groupby("_pair", sort=False).groups.items():
        sub = df.loc[idx]
        history: list[tuple[str, str, str]] = []  # (home_today, away_today, result)
        for i, row in zip(sub.index, sub.itertuples(index=False), strict=True):
            if history:
                pts_from_home_pov = []
                for hh, _aa, res in history[-window:]:
                    if row.home_team == hh:
                        pts_from_home_pov.append({"H": 3, "D": 1, "A": 0}[res])
                    else:
                        pts_from_home_pov.append({"A": 3, "D": 1, "H": 0}[res])
                out[i] = float(np.mean(pts_from_home_pov))
            history.append((row.home_team, row.away_team, row.result))

    df["h2h_home_ppg"] = out
    df = df.drop(columns=["_pair", "_home_points_this_match"])
    return df
