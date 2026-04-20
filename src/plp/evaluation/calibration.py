"""Reliability / calibration utilities."""

from __future__ import annotations

import numpy as np


def reliability_bins(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10):
    """Bin predicted probabilities and compute observed frequencies.

    Args:
        probs: (n,) predicted probability of the outcome class.
        outcomes: (n,) binary {0,1} indicators of whether that class occurred.
    Returns:
        bin_centres, observed_freq, bin_counts
    """
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.digitize(probs, edges) - 1, 0, n_bins - 1)
    observed = np.full(n_bins, np.nan)
    counts = np.zeros(n_bins, dtype=int)
    for b in range(n_bins):
        mask = idx == b
        counts[b] = mask.sum()
        if counts[b] > 0:
            observed[b] = outcomes[mask].mean()
    return centres, observed, counts


def expected_calibration_error(probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10) -> float:
    centres, observed, counts = reliability_bins(probs, outcomes, n_bins)
    total = counts.sum()
    if total == 0:
        return 0.0
    # Mean predicted prob per bin (approximate by bin centre-weighted by counts).
    gap = np.where(counts > 0, np.abs(observed - centres), 0.0)
    weights = counts / total
    return float((weights * gap).sum())
