"""Download EPL season CSVs (results + bookmaker odds) from football-data.co.uk.

Each CSV contains one row per match with final-time result, goals, shots,
cards, and pre-match odds from several bookmakers. Free, no auth, stable URL
scheme: `mmz4281/<YYSS>/E0.csv` where YYSS is e.g. `2324` for 2023/24.
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

from plp.paths import ODDS_DIR, ensure_dirs

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/E0.csv"
DEFAULT_SEASONS = [
    "1415",
    "1516",
    "1617",
    "1718",
    "1819",
    "1920",
    "2021",
    "2122",
    "2223",
    "2324",
    "2425",
]


def fetch_season(season: str, dest: Path, *, timeout: int = 30) -> Path:
    url = BASE_URL.format(season=season)
    out = dest / f"E0_{season}.csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (plp)"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read()
    out.write_bytes(data)
    return out


def fetch_all(seasons: list[str] | None = None, *, polite_delay: float = 0.5) -> list[Path]:
    ensure_dirs()
    seasons = seasons or DEFAULT_SEASONS
    paths: list[Path] = []
    for s in seasons:
        out = fetch_season(s, ODDS_DIR)
        paths.append(out)
        print(f"  {s}: {out.stat().st_size:,} bytes -> {out.relative_to(ODDS_DIR.parent.parent)}")
        time.sleep(polite_delay)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch EPL season CSVs with bookmaker odds.")
    parser.add_argument("--seasons", nargs="*", default=None, help="Season codes like 2324.")
    args = parser.parse_args()
    print(f"Fetching {len(args.seasons or DEFAULT_SEASONS)} seasons into {ODDS_DIR}")
    fetch_all(args.seasons)
    print("Done.")


if __name__ == "__main__":
    main()
