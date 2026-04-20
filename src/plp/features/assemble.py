"""End-to-end feature assembly.

Input:  data/processed/matches.parquet
Output: data/processed/features.parquet

Features produced (all strictly as-of pre-match):
    elo_diff, home_elo_pre, away_elo_pre, elo_win_prob
    {home,away}_{goals_for,goals_against,shots,sot,corners,points}_roll{5,10}
    points_diff_roll{5,10}, goal_diff_roll{5,10}
    {home,away}_rest_days, rest_diff
    h2h_home_ppg
    b365_prob_h, b365_prob_d, b365_prob_a   # de-vigged market probabilities
    target   ∈ {0, 1, 2}  (H=0, D=1, A=2)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from plp.features.elo import compute_elo
from plp.features.form import compute_form, compute_h2h, compute_rest_days
from plp.paths import FEATURES_PARQUET, MATCHES_PARQUET, ensure_dirs

RESULT_TO_CLASS = {"H": 0, "D": 1, "A": 2}


def _devig_odds(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Bet365 decimal odds to de-vigged (normalised) probabilities."""
    df = df.copy()
    mask = df[["b365_h", "b365_d", "b365_a"]].notna().all(axis=1)
    inv = 1.0 / df.loc[mask, ["b365_h", "b365_d", "b365_a"]]
    inv = inv.div(inv.sum(axis=1), axis=0)
    df.loc[mask, "b365_prob_h"] = inv["b365_h"]
    df.loc[mask, "b365_prob_d"] = inv["b365_d"]
    df.loc[mask, "b365_prob_a"] = inv["b365_a"]
    return df


def assemble() -> pd.DataFrame:
    ensure_dirs()
    matches = pd.read_parquet(MATCHES_PARQUET)

    df = compute_elo(matches)
    df = compute_form(df, windows=(5, 10))
    df = compute_rest_days(df)
    df = compute_h2h(df, window=6)
    df = _devig_odds(df)

    df["target"] = df["result"].map(RESULT_TO_CLASS).astype("int8")

    FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_PARQUET, index=False)
    return df


def feature_columns() -> list[str]:
    """Canonical feature list used by all models."""
    cols = [
        "home_elo_pre",
        "away_elo_pre",
        "elo_diff",
        "elo_win_prob",
        "home_rest_days",
        "away_rest_days",
        "rest_diff",
        "h2h_home_ppg",
    ]
    for w in (5, 10):
        for side in ("home", "away"):
            for s in ("goals_for", "goals_against", "shots", "sot", "corners", "points"):
                cols.append(f"{side}_{s}_roll{w}")
        cols.extend([f"points_diff_roll{w}", f"goal_diff_roll{w}"])
    return cols


def main() -> None:
    df = assemble()
    print(f"Features: {len(df):,} rows x {len(df.columns)} cols -> {FEATURES_PARQUET}")
    print(f"Modelling columns: {len(feature_columns())}")
    print("Non-null counts of key features:")
    for c in ["elo_diff", "h2h_home_ppg", "b365_prob_h", "points_diff_roll5"]:
        if c in df.columns:
            print(f"  {c}: {df[c].notna().sum():,} / {len(df):,}")


if __name__ == "__main__":
    main()
