"""Sanity tests for the built match-level dataset. Requires `make data` to have run."""

from pathlib import Path

import pandas as pd
import pytest

from plp.paths import MATCHES_PARQUET


@pytest.fixture(scope="module")
def matches() -> pd.DataFrame:
    if not Path(MATCHES_PARQUET).exists():
        pytest.skip("Processed matches.parquet not present. Run `make data` first.")
    return pd.read_parquet(MATCHES_PARQUET)


def test_no_duplicate_matches(matches):
    dups = matches.duplicated(subset=["date", "home_team", "away_team"])
    assert dups.sum() == 0


def test_result_is_hda(matches):
    assert set(matches["result"].unique()) <= {"H", "D", "A"}


def test_goals_consistent_with_result(matches):
    mask = (
        ((matches["result"] == "H") & (matches["home_goals"] > matches["away_goals"]))
        | ((matches["result"] == "A") & (matches["home_goals"] < matches["away_goals"]))
        | ((matches["result"] == "D") & (matches["home_goals"] == matches["away_goals"]))
    )
    assert mask.all(), matches.loc[~mask].head().to_dict("records")


def test_sorted_by_date(matches):
    assert matches["date"].is_monotonic_increasing


def test_home_win_rate_is_realistic(matches):
    rate = (matches["result"] == "H").mean()
    assert 0.40 < rate < 0.50, f"home-win rate {rate:.3f} outside plausible EPL range"
