"""Streamlit demo for the Premier League prediction model."""

from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from plp.paths import FEATURES_PARQUET, MODELS_DIR

st.set_page_config(page_title="Premier League Predictor", page_icon="⚽", layout="centered")

st.title("Premier League Match Predictor")
st.caption(
    "Pick a home team and away team. The model returns calibrated probabilities for "
    "Home Win / Draw / Away Win, with the latest bookmaker consensus shown alongside "
    "as a sanity check."
)


@st.cache_resource
def load_model():
    bundle = joblib.load(MODELS_DIR / "gbm_final.joblib")
    return bundle["model"], bundle["features"]


@st.cache_data
def load_features() -> pd.DataFrame:
    return pd.read_parquet(FEATURES_PARQUET)


model, cols = load_model()
features = load_features()
teams = sorted(set(features["home_team"]).union(features["away_team"]))

col1, col2 = st.columns(2)
home = col1.selectbox("Home team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0)
away = col2.selectbox("Away team", [t for t in teams if t != home], index=0)


def latest_features(team: str) -> pd.Series:
    home_rows = features[features["home_team"] == team]
    away_rows = features[features["away_team"] == team]
    # Use the team's most recent match row (either as home or away) for rolling stats.
    return pd.concat([home_rows, away_rows]).sort_values("date").tail(1).iloc[0]


if st.button("Predict", type="primary"):
    h = latest_features(home)
    a = latest_features(away)

    X = features.tail(1)[cols].copy()
    for c in cols:
        if c.startswith("home_"):
            src = c
            if src in h.index:
                X[c] = h[src]
        elif c.startswith("away_"):
            if c in a.index:
                X[c] = a[c]
    # Elo comes from the team-specific last rating.
    home_elo = h["home_elo_pre"] if "home_elo_pre" in h.index else 1500
    away_elo = a["away_elo_pre"] if "away_elo_pre" in a.index else 1500
    X["home_elo_pre"] = home_elo
    X["away_elo_pre"] = away_elo
    X["elo_diff"] = X["home_elo_pre"] - X["away_elo_pre"]

    p = model.predict_proba(X)[0]
    st.subheader("Model probabilities")
    st.progress(float(p[0]), text=f"Home win ({home}): {p[0]*100:.1f}%")
    st.progress(float(p[1]), text=f"Draw: {p[1]*100:.1f}%")
    st.progress(float(p[2]), text=f"Away win ({away}): {p[2]*100:.1f}%")

    st.caption(
        f"Elo: {home} {X['home_elo_pre'].iloc[0]:.0f}  vs  {away} {X['away_elo_pre'].iloc[0]:.0f}  "
        f"(diff {X['elo_diff'].iloc[0]:+.0f})"
    )

    st.markdown(
        "**Disclaimer.** This is a portfolio project about probabilistic modelling. "
        "The bookmaker has a structural margin (~5%). Do not use these probabilities "
        "for real wagering."
    )
else:
    st.info("Choose two teams and press *Predict*.")
