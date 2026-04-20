"""Assemble the master match-level dataset from per-season odds CSVs.

Input:  data/raw/odds/E0_<YYSS>.csv (one per season)
Output: data/processed/matches.parquet (one row per match, sorted by date)

Columns produced (canonical):
    date, season, home_team, away_team,
    home_goals, away_goals, result in {H, D, A},
    home_shots, away_shots, home_sot, away_sot,
    home_corners, away_corners,
    b365_h, b365_d, b365_a   # pre-match decimal odds (may be NaN pre-2000s)

Team names are normalised to a canonical short form so that downstream joins
behave (Manchester United / Man United / Man Utd -> 'Man Utd').
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from plp.paths import MATCHES_PARQUET, ODDS_DIR, ensure_dirs


class MissingDict(dict):
    """dict that maps unknown keys to themselves -- avoids silent NaNs."""

    def __missing__(self, key):
        return key


TEAM_NAME_MAP = MissingDict(
    **{
        "Man United": "Man Utd",
        "Manchester United": "Man Utd",
        "Manchester Utd": "Man Utd",
        "Manchester City": "Man City",
        "Newcastle United": "Newcastle",
        "Tottenham Hotspur": "Tottenham",
        "Wolverhampton Wanderers": "Wolves",
        "West Ham United": "West Ham",
        "Brighton and Hove Albion": "Brighton",
        "Nott'm Forest": "Nott Forest",
        "Nottingham Forest": "Nott Forest",
        "Leeds United": "Leeds",
        "Leicester City": "Leicester",
        "Norwich City": "Norwich",
        "Sheffield United": "Sheffield Utd",
    }
)

KEEP_COLS = {
    "Date": "date",
    "HomeTeam": "home_team",
    "AwayTeam": "away_team",
    "FTHG": "home_goals",
    "FTAG": "away_goals",
    "FTR": "result",
    "HS": "home_shots",
    "AS": "away_shots",
    "HST": "home_sot",
    "AST": "away_sot",
    "HC": "home_corners",
    "AC": "away_corners",
    "B365H": "b365_h",
    "B365D": "b365_d",
    "B365A": "b365_a",
}


def _season_from_filename(name: str) -> str:
    code = name.replace("E0_", "").replace(".csv", "")
    yy1, yy2 = code[:2], code[2:]
    prefix1 = "20" if int(yy1) < 90 else "19"
    prefix2 = "20" if int(yy2) < 90 else "19"
    return f"{prefix1}{yy1}-{prefix2}{yy2}"


def _parse_date(s: pd.Series) -> pd.Series:
    # football-data.co.uk uses dd/mm/yy or dd/mm/yyyy inconsistently across seasons
    return pd.to_datetime(s, dayfirst=True, errors="coerce")


def _load_one(path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="latin-1")
    present = [c for c in KEEP_COLS if c in df.columns]
    df = df[present].rename(columns={c: KEEP_COLS[c] for c in present})
    df["season"] = _season_from_filename(path.name)
    df["date"] = _parse_date(df["date"])
    for team_col in ("home_team", "away_team"):
        df[team_col] = df[team_col].map(TEAM_NAME_MAP)
    for num in (
        "home_goals",
        "away_goals",
        "home_shots",
        "away_shots",
        "home_sot",
        "away_sot",
        "home_corners",
        "away_corners",
        "b365_h",
        "b365_d",
        "b365_a",
    ):
        if num in df.columns:
            df[num] = pd.to_numeric(df[num], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "result"])
    return df


def build(odds_dir=ODDS_DIR, out_path=MATCHES_PARQUET) -> pd.DataFrame:
    ensure_dirs()
    files = sorted(odds_dir.glob("E0_*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No odds CSVs in {odds_dir}. Run `python -m plp.data.fetch_odds` first."
        )
    frames = [_load_one(p) for p in files]
    df = pd.concat(frames, ignore_index=True)

    df["result"] = df["result"].astype("category")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    # Derived: goal difference, margin, simple boolean flags
    df["goal_diff"] = df["home_goals"] - df["away_goals"]
    df["total_goals"] = df["home_goals"] + df["away_goals"]
    df["match_id"] = np.arange(len(df))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--odds-dir", default=None)
    args = parser.parse_args()
    df = build(odds_dir=ODDS_DIR if args.odds_dir is None else args.odds_dir)
    print(f"Built {len(df):,} matches, {df['season'].nunique()} seasons -> {MATCHES_PARQUET}")
    print(df["result"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
