"""Betting simulation vs bookmaker odds, with Kelly staking."""

from __future__ import annotations

import numpy as np
import pandas as pd


def kelly_fraction(p: float, odds: float) -> float:
    """Full-Kelly stake as a fraction of bankroll. Negative => don't bet."""
    b = odds - 1.0
    if b <= 0:
        return 0.0
    f = (p * (b + 1) - 1) / b
    return max(f, 0.0)


def simulate(
    probs: np.ndarray,
    y_true: np.ndarray,
    odds: pd.DataFrame,
    *,
    kelly_fraction_mult: float = 0.25,
    starting_bankroll: float = 100.0,
    edge_threshold: float = 0.02,
) -> dict[str, float]:
    """Simulate season-long betting.

    For each match, consider all three outcomes; bet on any where model prob
    times odds exceeds 1+edge_threshold. Stake is fractional Kelly against
    *current* bankroll (compounding).
    """
    bankroll = starting_bankroll
    history = [bankroll]
    bets = 0
    wins = 0
    total_staked = 0.0

    odds_arr = odds[["b365_h", "b365_d", "b365_a"]].to_numpy(dtype=float)

    for i in range(len(probs)):
        row_odds = odds_arr[i]
        if np.isnan(row_odds).any():
            history.append(bankroll)
            continue
        p = probs[i]
        y = int(y_true[i])
        outcome_return = 0.0
        total_staked_this_match = 0.0
        for k in range(3):
            edge = p[k] * row_odds[k] - 1.0
            if edge <= edge_threshold:
                continue
            stake = kelly_fraction_mult * kelly_fraction(p[k], row_odds[k]) * bankroll
            if stake <= 0:
                continue
            total_staked_this_match += stake
            bets += 1
            if y == k:
                outcome_return += stake * (row_odds[k] - 1.0)
                wins += 1
            else:
                outcome_return -= stake
        bankroll += outcome_return
        total_staked += total_staked_this_match
        history.append(bankroll)

    return {
        "final_bankroll": float(bankroll),
        "roi": float((bankroll - starting_bankroll) / starting_bankroll),
        "n_bets": int(bets),
        "hit_rate": float(wins / bets) if bets else float("nan"),
        "total_staked": float(total_staked),
        "profit_per_stake": (
            float((bankroll - starting_bankroll) / total_staked) if total_staked > 0 else 0.0
        ),
        "history": history,
    }
