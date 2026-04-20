"""Regenerate evaluation figures from reports/predictions.parquet."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from plp.evaluation.betting import simulate
from plp.evaluation.calibration import reliability_bins
from plp.paths import FIGURES_DIR, REPORTS_DIR, ensure_dirs

CLASS_NAMES = ["H", "D", "A"]


def plot_metric_bar() -> None:
    df = pd.read_csv(REPORTS_DIR / "metrics_summary.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    df["rps"].sort_values().plot.barh(ax=ax, color="#2a6f97")
    ax.set_xlabel("Mean Ranked Probability Score (lower is better)")
    ax.set_title("Model comparison -- walk-forward mean RPS")
    ax.axvline(df.loc["bookmaker", "rps"], color="red", ls="--", label="Bookmaker")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_rps.png", dpi=140)
    plt.close(fig)


def plot_confusion_matrices() -> None:
    preds = pd.read_parquet(REPORTS_DIR / "predictions.parquet")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, model in zip(axes, ["bookmaker", "gbm_calibrated", "elo_only"], strict=True):
        sub = preds[preds["model"] == model]
        y = sub["target"].to_numpy()
        pred = sub[["p_h", "p_d", "p_a"]].to_numpy().argmax(axis=1)
        cm = confusion_matrix(y, pred, labels=[0, 1, 2], normalize="true")
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            ax=ax,
            cbar=False,
        )
        ax.set_title(model)
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=140)
    plt.close(fig)


def plot_calibration() -> None:
    preds = pd.read_parquet(REPORTS_DIR / "predictions.parquet")
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    for model in ["bookmaker", "gbm", "gbm_calibrated", "logistic_calibrated"]:
        sub = preds[preds["model"] == model]
        if sub.empty:
            continue
        p = sub[["p_h", "p_d", "p_a"]].to_numpy()
        y = sub["target"].to_numpy()
        # Calibration of P(home win)
        phome = p[:, 0]
        outcome = (y == 0).astype(int)
        centres, observed, counts = reliability_bins(phome, outcome, n_bins=10)
        mask = counts > 0
        ax.plot(centres[mask], observed[mask], "o-", label=model)
    ax.set_xlabel("Predicted P(home win)")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram -- home-win probability")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration.png", dpi=140)
    plt.close(fig)


def plot_betting() -> None:
    preds = pd.read_parquet(REPORTS_DIR / "predictions.parquet")
    fig, ax = plt.subplots(figsize=(9, 5))
    rows = []
    for model in sorted(preds["model"].unique()):
        sub = preds[preds["model"] == model].sort_values("date").reset_index(drop=True)
        if sub[["b365_h", "b365_d", "b365_a"]].isna().all().all():
            continue
        probs = sub[["p_h", "p_d", "p_a"]].to_numpy()
        y = sub["target"].to_numpy()
        odds = sub[["b365_h", "b365_d", "b365_a"]]
        res = simulate(probs, y, odds, kelly_fraction_mult=0.25, edge_threshold=0.03)
        ax.plot(
            res["history"], label=f"{model} (ROI {res['roi']*100:+.1f}%, n_bets={res['n_bets']})"
        )
        rows.append({"model": model, **{k: v for k, v in res.items() if k != "history"}})
    ax.axhline(100.0, color="k", ls=":")
    ax.set_xlabel("Match index (chronological, all held-out folds)")
    ax.set_ylabel("Bankroll (starting 100)")
    ax.set_title("Betting simulation -- 1/4 Kelly, edge threshold 3%")
    ax.legend(fontsize=8, loc="best")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "betting.png", dpi=140)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(REPORTS_DIR / "betting_summary.csv", index=False)


def main() -> None:
    ensure_dirs()
    plot_metric_bar()
    plot_confusion_matrices()
    plot_calibration()
    plot_betting()
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
