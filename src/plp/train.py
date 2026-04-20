"""End-to-end training + walk-forward evaluation for all models.

Writes:
    models/{name}_final.joblib   -- model fit on all seasons (for the demo app)
    reports/metrics.csv          -- per-fold, per-model metrics
    reports/predictions.parquet  -- held-out predictions for later analysis
"""

from __future__ import annotations

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV

from plp.cv.walkforward import season_walkforward
from plp.evaluation.metrics import all_metrics
from plp.features.assemble import feature_columns
from plp.models.baselines import (
    AlwaysHomeWin,
    BookmakerBaseline,
    ClassPriorBaseline,
    EloLogisticBaseline,
)
from plp.models.gbm import make_gbm
from plp.models.logistic import make_logistic
from plp.models.poisson_dixon_coles import DixonColes
from plp.paths import FEATURES_PARQUET, MODELS_DIR, REPORTS_DIR, ensure_dirs

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _predict_proba_model(name: str, model, X_train, y_train, X_test, train_df=None):
    """Fit-and-predict dispatcher. Some 'models' (baselines, DC) have non-standard APIs."""
    if name == "dixon_coles":
        model.fit(train_df)
        return model.predict_proba(X_test)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)


def run_walkforward() -> pd.DataFrame:
    ensure_dirs()
    df = pd.read_parquet(FEATURES_PARQUET).reset_index(drop=True)
    cols = feature_columns()

    records: list[dict] = []
    preds_rows: list[pd.DataFrame] = []

    for train_idx, test_idx, test_season in season_walkforward(df, min_train_seasons=3):
        train = df.loc[train_idx]
        test = df.loc[test_idx]

        X_train = train[cols]
        y_train = train["target"].to_numpy()
        X_test = test[cols]
        y_test = test["target"].to_numpy()

        models = {
            "always_home": AlwaysHomeWin(),
            "class_prior": ClassPriorBaseline(),
            "bookmaker": BookmakerBaseline(),
            "elo_only": EloLogisticBaseline(),
            "logistic": make_logistic(C=1.0),
            "logistic_calibrated": CalibratedClassifierCV(make_logistic(C=1.0), cv=3),
            "gbm": make_gbm(),
            "gbm_calibrated": CalibratedClassifierCV(make_gbm(), cv=3),
            "dixon_coles": DixonColes(),
        }

        for name, model in models.items():
            try:
                if name == "bookmaker":
                    Xte = test[["b365_prob_h", "b365_prob_d", "b365_prob_a"]]
                    Xtr = train[["b365_prob_h", "b365_prob_d", "b365_prob_a"]]
                    p = _predict_proba_model(name, model, Xtr, y_train, Xte)
                elif name == "elo_only":
                    p = _predict_proba_model(
                        name, model, train[["elo_diff"]], y_train, test[["elo_diff"]]
                    )
                elif name == "dixon_coles":
                    p = _predict_proba_model(name, model, None, None, test, train_df=train)
                else:
                    p = _predict_proba_model(name, model, X_train, y_train, X_test)
            except Exception as e:  # noqa: BLE001
                print(f"  {name} FAILED on {test_season}: {e}")
                continue

            m = all_metrics(y_test, p)
            m["model"] = name
            m["test_season"] = test_season
            m["n_test"] = len(y_test)
            records.append(m)

            preds_rows.append(
                pd.DataFrame(
                    {
                        "match_id": test["match_id"].to_numpy(),
                        "date": test["date"].to_numpy(),
                        "season": test["season"].to_numpy(),
                        "home_team": test["home_team"].to_numpy(),
                        "away_team": test["away_team"].to_numpy(),
                        "target": y_test,
                        "p_h": p[:, 0],
                        "p_d": p[:, 1],
                        "p_a": p[:, 2],
                        "b365_h": test["b365_h"].to_numpy(),
                        "b365_d": test["b365_d"].to_numpy(),
                        "b365_a": test["b365_a"].to_numpy(),
                        "model": name,
                    }
                )
            )
        print(
            f"  fold test={test_season} done ({len(models)} models, n_test={len(test)})"
        )

    metrics_df = pd.DataFrame(records)
    preds_df = pd.concat(preds_rows, ignore_index=True)
    metrics_df.to_csv(REPORTS_DIR / "metrics.csv", index=False)
    preds_df.to_parquet(REPORTS_DIR / "predictions.parquet", index=False)

    summary = (
        metrics_df.groupby("model")[["log_loss", "brier", "rps", "accuracy", "macro_f1"]]
        .mean()
        .sort_values("log_loss")
        .round(4)
    )
    summary.to_csv(REPORTS_DIR / "metrics_summary.csv")
    print("\n=== Mean metrics across folds (sorted by log-loss) ===")
    print(summary.to_string())
    return metrics_df


def fit_final_models() -> None:
    """Fit the production models on ALL data (for the demo app)."""
    ensure_dirs()
    df = pd.read_parquet(FEATURES_PARQUET).reset_index(drop=True)
    cols = feature_columns()
    X = df[cols]
    y = df["target"].to_numpy()

    gbm = CalibratedClassifierCV(make_gbm(), cv=5)
    gbm.fit(X, y)
    joblib.dump(
        {"model": gbm, "features": cols, "classes": ["H", "D", "A"]},
        MODELS_DIR / "gbm_final.joblib",
    )

    lr = CalibratedClassifierCV(make_logistic(), cv=5)
    lr.fit(X, y)
    joblib.dump(
        {"model": lr, "features": cols, "classes": ["H", "D", "A"]},
        MODELS_DIR / "logistic_final.joblib",
    )

    dc = DixonColes().fit(df)
    joblib.dump(dc, MODELS_DIR / "dixon_coles_final.joblib")

    print(f"Saved final models to {MODELS_DIR}")


def main() -> None:
    run_walkforward()
    fit_final_models()


if __name__ == "__main__":
    main()
