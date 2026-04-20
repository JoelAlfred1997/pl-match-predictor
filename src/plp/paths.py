"""Canonical path constants. One source of truth so nothing hard-codes paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"

ODDS_DIR = DATA_RAW / "odds"
FBREF_HTML_DIR = DATA_RAW / "fbref_html"

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MATCHES_PARQUET = DATA_PROCESSED / "matches.parquet"
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"


def ensure_dirs() -> None:
    for p in [
        DATA_RAW,
        DATA_INTERIM,
        DATA_PROCESSED,
        ODDS_DIR,
        FBREF_HTML_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ]:
        p.mkdir(parents=True, exist_ok=True)
