"""Proper scoring rules and classification metrics for 3-class H/D/A.

Class encoding: H=0, D=1, A=2 (ordinal -- home-end to away-end).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, log_loss


def _one_hot(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    y = np.asarray(y).astype(int)
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1.0
    return oh


def brier_multiclass(y_true: np.ndarray, p: np.ndarray) -> float:
    """Sum-of-squares Brier score for multiclass. Lower is better.

    Range [0, 2]; a uniform 1/3 prediction scores 2/3 ~ 0.667.
    """
    return float(((p - _one_hot(y_true, p.shape[1])) ** 2).sum(axis=1).mean())


def ranked_probability_score(y_true: np.ndarray, p: np.ndarray) -> float:
    """Ranked Probability Score for ordinal 3-class problem (H<D<A).

    Formula (Epstein 1969): 1/(K-1) * sum_k ( CDF_pred - CDF_true )^2
    Lower is better. EPL bookmaker benchmark ~0.195-0.205.
    """
    K = p.shape[1]
    cdf_p = np.cumsum(p, axis=1)
    cdf_t = np.cumsum(_one_hot(y_true, K), axis=1)
    return float(((cdf_p[:, :-1] - cdf_t[:, :-1]) ** 2).sum(axis=1).mean() / (K - 1))


def all_metrics(y_true: np.ndarray, p: np.ndarray) -> dict[str, float]:
    preds = p.argmax(axis=1)
    return {
        "log_loss": float(log_loss(y_true, p, labels=[0, 1, 2])),
        "brier": brier_multiclass(y_true, p),
        "rps": ranked_probability_score(y_true, p),
        "accuracy": float(accuracy_score(y_true, preds)),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
    }
