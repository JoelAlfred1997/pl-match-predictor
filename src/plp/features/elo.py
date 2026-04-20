"""Elo rating system adapted for football.

Conventions:
  - All teams start at 1500.
  - Home field advantage (HFA) is applied as an Elo bonus for the home team
    in the expected-score formula -- it does *not* alter the post-match rating
    update.
  - K-factor = 20 (standard for chess, reasonable for football).
  - Margin-of-victory multiplier per FiveThirtyEight: K * ln(|gd|+1).
  - Between seasons we regress ratings 1/3 of the way back to 1500 to reflect
    squad turnover and the promotion/relegation churn.

Usage:
    df = compute_elo(matches)  # adds home_elo_pre, away_elo_pre, elo_diff
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

DEFAULT_ELO = 1500.0
K_FACTOR = 20.0
HOME_FIELD_ADVANTAGE = 70.0  # Elo points
SEASON_REGRESSION = 1.0 / 3.0  # fraction towards DEFAULT_ELO between seasons


def _expected_score(r_home: float, r_away: float) -> float:
    """Probability the home side wins (ignoring draws) given Elo difference."""
    diff = r_home + HOME_FIELD_ADVANTAGE - r_away
    return 1.0 / (1.0 + 10 ** (-diff / 400.0))


def _update(r: float, score: float, expected: float, mov_mult: float) -> float:
    return r + K_FACTOR * mov_mult * (score - expected)


def compute_elo(matches: pd.DataFrame) -> pd.DataFrame:
    """Add pre-match Elo ratings to each row. Does not leak -- ratings reflect
    the state *before* the match. Expects matches sorted by date.
    """
    df = matches.sort_values("date", kind="mergesort").reset_index(drop=True).copy()

    ratings: dict[str, float] = defaultdict(lambda: DEFAULT_ELO)
    seen_season: str | None = None

    home_pre = np.empty(len(df))
    away_pre = np.empty(len(df))

    for i, row in enumerate(df.itertuples(index=False)):
        season = row.season
        home = row.home_team
        away = row.away_team

        if seen_season is not None and season != seen_season:
            # Regress all ratings towards the mean between seasons.
            for t, r in list(ratings.items()):
                ratings[t] = r + SEASON_REGRESSION * (DEFAULT_ELO - r)
        seen_season = season

        r_h = ratings[home]
        r_a = ratings[away]
        home_pre[i] = r_h
        away_pre[i] = r_a

        if pd.isna(row.home_goals) or pd.isna(row.away_goals):
            continue

        gh, ga = int(row.home_goals), int(row.away_goals)
        gd = abs(gh - ga)
        mov_mult = np.log(gd + 1) if gd > 0 else 1.0

        expected_h = _expected_score(r_h, r_a)
        if gh > ga:
            score_h = 1.0
        elif gh == ga:
            score_h = 0.5
        else:
            score_h = 0.0

        ratings[home] = _update(r_h, score_h, expected_h, mov_mult)
        ratings[away] = _update(r_a, 1.0 - score_h, 1.0 - expected_h, mov_mult)

    df["home_elo_pre"] = home_pre
    df["away_elo_pre"] = away_pre
    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"]
    df["elo_win_prob"] = [_expected_score(h, a) for h, a in zip(home_pre, away_pre, strict=True)]
    return df
