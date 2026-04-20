"""Walk-forward (expanding-window) cross-validation over seasons.

Given a frame sorted by date with a 'season' column and `n_seasons` unique
seasons, yield `(train_idx, test_idx)` where train is seasons[0..k] and
test is season k+1, for k = min_train_seasons .. n_seasons-2.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pandas as pd


def season_walkforward(
    df: pd.DataFrame, *, min_train_seasons: int = 3
) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    seasons = list(dict.fromkeys(df["season"].tolist()))  # preserves order
    for k in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:k]
        test_season = seasons[k]
        train_idx = df.index[df["season"].isin(train_seasons)].to_numpy()
        test_idx = df.index[df["season"] == test_season].to_numpy()
        yield train_idx, test_idx, test_season
