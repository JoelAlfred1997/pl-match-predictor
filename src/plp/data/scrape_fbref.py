"""Scrape FBref for match-level advanced stats (xG, xGA, possession).

This is a polite, caching scraper. It is *not* the default data source --
football-data.co.uk already gives us results + odds for 11+ seasons and is
more reliable. Use this only when you want xG features.

Example:
    python -m plp.data.scrape_fbref --season 2023-2024
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup, Comment

from plp.paths import FBREF_HTML_DIR, ensure_dirs

USER_AGENT = "Mozilla/5.0 (compatible; plp-portfolio/0.2; +https://github.com/joelalfred)"
FBREF_BASE = "https://fbref.com"
SEASON_URL = (
    "https://fbref.com/en/comps/9/{season}/schedule/{season}-Premier-League-Scores-and-Fixtures"
)


def _get(url: str, cache: Path, *, delay: float = 1.0) -> str:
    """Fetch `url` with on-disk caching. Re-running is free and polite."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    time.sleep(delay)
    resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    resp.raise_for_status()
    cache.write_text(resp.text, encoding="utf-8")
    return resp.text


def _unhide_commented_tables(html: str) -> str:
    """FBref wraps some tables in HTML comments to defeat naive parsers."""
    return re.sub(r"<!--|-->", "", html)


def scrape_season(season: str) -> pd.DataFrame:
    ensure_dirs()
    cache = FBREF_HTML_DIR / f"schedule_{season}.html"
    html = _get(SEASON_URL.format(season=season), cache)
    html = _unhide_commented_tables(html)
    soup = BeautifulSoup(html, "lxml")
    table = soup.select_one("table.stats_table")
    if table is None:
        raise RuntimeError(f"Could not locate schedule table for season {season}")
    df = pd.read_html(str(table))[0]
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    df = df.dropna(subset=["date", "home", "away"])
    df["season"] = season
    return df.reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--season", default="2023-2024")
    args = parser.parse_args()
    df = scrape_season(args.season)
    out = FBREF_HTML_DIR.parent / f"fbref_{args.season}.csv"
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows -> {out}")


if __name__ == "__main__":
    main()
