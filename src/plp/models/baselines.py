"""Non-ML baselines a real model has to beat."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin


class AlwaysHomeWin(BaseEstimator, ClassifierMixin):
    """Predict P(H)=1 (and hence class H). Accuracy bound: the home-win rate."""

    classes_ = np.array([0, 1, 2])

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        n = len(X)
        return np.zeros(n, dtype=int)

    def predict_proba(self, X):
        n = len(X)
        p = np.zeros((n, 3))
        p[:, 0] = 1.0
        return p


class ClassPriorBaseline(BaseEstimator, ClassifierMixin):
    """Predict the training-set class frequencies for every match."""

    classes_ = np.array([0, 1, 2])

    def fit(self, X, y):
        y = np.asarray(y)
        self.prior_ = np.array([(y == k).mean() for k in self.classes_])
        return self

    def predict(self, X):
        return np.full(len(X), int(self.prior_.argmax()), dtype=int)

    def predict_proba(self, X):
        return np.tile(self.prior_, (len(X), 1))


class BookmakerBaseline(BaseEstimator, ClassifierMixin):
    """Use de-vigged Bet365 probabilities as the prediction directly.

    Requires the input to expose the three de-vigged market-probability
    columns as a DataFrame so we can look them up by row. This is not a
    'model' per se -- it's the market consensus, the benchmark the ML
    models have to beat.
    """

    classes_ = np.array([0, 1, 2])
    _required = ("b365_prob_h", "b365_prob_d", "b365_prob_a")

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def predict_proba(self, X: pd.DataFrame):
        arr = X[list(self._required)].to_numpy(dtype=float)
        # Fill NaN rows with the training prior (equal, as fallback).
        nan_rows = np.isnan(arr).any(axis=1)
        arr[nan_rows] = np.array([0.446, 0.234, 0.320])
        return arr

    def predict(self, X: pd.DataFrame):
        return self.predict_proba(X).argmax(axis=1)


class EloLogisticBaseline(BaseEstimator, ClassifierMixin):
    """P(H/D/A) from a multinomial logistic regression on Elo-diff alone.

    This is the cleanest way to show whether Elo is already doing most of
    the work before any fancy features touch the data.
    """

    classes_ = np.array([0, 1, 2])

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X: pd.DataFrame, y):
        from sklearn.linear_model import LogisticRegression

        x = X[["elo_diff"]].to_numpy(dtype=float)
        self.model_ = LogisticRegression(C=self.C, max_iter=1000).fit(x, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: pd.DataFrame):
        x = X[["elo_diff"]].to_numpy(dtype=float)
        return self.model_.predict_proba(x)

    def predict(self, X: pd.DataFrame):
        return self.model_.predict(X[["elo_diff"]].to_numpy(dtype=float))
