"""Multinomial logistic regression for 3-class H/D/A."""

from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_logistic(C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            # sklearn >= 1.5 auto-selects multinomial for multiclass; the
            # former ``multi_class`` kwarg was removed in 1.8.
            ("clf", LogisticRegression(C=C, max_iter=2000)),
        ]
    )
