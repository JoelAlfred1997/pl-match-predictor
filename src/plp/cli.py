"""Command-line interface for the project.

Usage examples:
    plp data           # fetch odds + build dataset + features
    plp train          # walk-forward training, saves final models
    plp evaluate       # regenerate figures
    plp predict --home "Arsenal" --away "Chelsea"
"""

from __future__ import annotations

import joblib
import pandas as pd
import typer

from plp.paths import FEATURES_PARQUET, MODELS_DIR

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def data() -> None:
    """Fetch odds, build dataset, assemble features."""
    from plp.data import build_dataset, fetch_odds
    from plp.features import assemble

    fetch_odds.fetch_all()
    build_dataset.build()
    assemble.assemble()
    typer.echo("Data pipeline complete.")


@app.command()
def train() -> None:
    """Walk-forward training + save final models."""
    from plp import train as train_mod

    train_mod.main()


@app.command()
def evaluate() -> None:
    """Regenerate evaluation figures."""
    from plp import evaluate as eval_mod

    eval_mod.main()


@app.command()
def predict(
    home: str = typer.Option(...),
    away: str = typer.Option(...),
    model: str = typer.Option("gbm_final", help="Model name in models/ directory"),
) -> None:
    """Predict P(H/D/A) for a single fixture."""
    bundle = joblib.load(MODELS_DIR / f"{model}.joblib")
    clf = bundle["model"]
    cols = bundle["features"]

    features = pd.read_parquet(FEATURES_PARQUET)

    # Most-recent-seen feature snapshot per team from the stored dataset.
    home_row = features[features["home_team"] == home].tail(1)
    away_row = features[features["away_team"] == away].tail(1)
    if home_row.empty or away_row.empty:
        typer.echo(f"Unknown team(s): home={home}, away={away}")
        raise typer.Exit(1)

    # Blend: take home-side columns from home_row, away-side from away_row,
    # and elo straight from the last row for each team.
    X = features.tail(1)[cols].copy()
    for c in cols:
        if c.startswith("home_") and c in home_row.columns:
            X[c] = home_row[c].iloc[0]
        if c.startswith("away_") and c in away_row.columns:
            X[c] = away_row[c].iloc[0]
    X["home_elo_pre"] = home_row["home_elo_pre"].iloc[0]
    X["away_elo_pre"] = away_row["away_elo_pre"].iloc[0]
    X["elo_diff"] = X["home_elo_pre"] - X["away_elo_pre"]

    p = clf.predict_proba(X)[0]
    typer.echo(f"{home} vs {away}")
    typer.echo(f"  P(home win) = {p[0]:.3f}")
    typer.echo(f"  P(draw)     = {p[1]:.3f}")
    typer.echo(f"  P(away win) = {p[2]:.3f}")
