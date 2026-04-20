# Data: sources, schema, and provenance

## Primary source

**football-data.co.uk** publishes free per-season CSV files for every major
European league, including the English Premier League (code `E0`). Each file
contains one row per match with final score, half-time score, match statistics
(shots, cards, corners, referee), and pre-match odds from ~20 bookmakers and
two composite columns (*Avg* and *Max* of the market). URLs follow the pattern:

```
https://www.football-data.co.uk/mmz4281/<YYSS>/E0.csv
```

where `YYSS` is the two-digit start year plus two-digit end year (e.g., `2324`
for the 2023/24 season).

We download 11 seasons (2014/15 through 2024/25 — the latest available at
time of writing) via `src/plp/data/fetch_odds.py`.

## Secondary source (optional)

**FBref** (<https://fbref.com>) provides deeper stats — expected goals (xG),
possession, formations, player-level data — scrapable from HTML tables. A
polite caching scraper lives at `src/plp/data/scrape_fbref.py`. It is not
required for the current build; the football-data.co.uk data is enough.

## Processed schema (`data/processed/matches.parquet`)

| column          | dtype          | notes                                            |
| --------------- | -------------- | ------------------------------------------------ |
| `match_id`      | int64          | stable integer id after sort by date             |
| `date`          | datetime64[ns] | kick-off date (no time zone)                     |
| `season`        | object         | e.g. `2023-2024`                                 |
| `home_team`     | object         | canonicalised short name                         |
| `away_team`     | object         | canonicalised short name                         |
| `home_goals`    | float64        | full-time goals                                  |
| `away_goals`    | float64        | full-time goals                                  |
| `result`        | category       | `H` / `D` / `A`                                  |
| `home_shots`    | float64        | total shots                                      |
| `away_shots`    | float64        |                                                  |
| `home_sot`      | float64        | shots on target                                  |
| `away_sot`      | float64        |                                                  |
| `home_corners`  | float64        |                                                  |
| `away_corners`  | float64        |                                                  |
| `b365_h`        | float64        | Bet365 pre-match decimal odds for home win       |
| `b365_d`        | float64        | Bet365 pre-match decimal odds for draw           |
| `b365_a`        | float64        | Bet365 pre-match decimal odds for away win       |
| `goal_diff`     | int            | `home_goals − away_goals`                        |
| `total_goals`   | int            | `home_goals + away_goals`                        |

## Dataset size (as built)

- **4,180 matches** across **11 seasons** (2014/15 → 2024/25).
- Base rates: H 44.6%, D 23.4%, A 32.0%.
- Mean bookmaker overround ≈ 1.06 (so the house takes ~6% of the nominal
  probability budget before any bet is placed).

## Team-name canonicalisation

Football data sources disagree on team names (Manchester United / Man Utd /
Manchester Utd). `src/plp/data/build_dataset.py:TEAM_NAME_MAP` is a
`MissingDict` — unknown keys map to themselves, known variants map to a
canonical short form. If you see a team name in the output that *should* be
a duplicate, add a mapping here and rebuild.

## Reproducibility

1. `python -m plp.data.fetch_odds` downloads the 11 season CSVs to
   `data/raw/odds/`.
2. `python -m plp.data.build_dataset` concatenates them into the canonical
   parquet above.
3. Neither step requires auth. Both are cached on disk — re-running is free.

## Licensing and courtesy

football-data.co.uk publishes the data free of charge and without registration.
Cite the URL if you use the data in a derivative work. Do not hammer the
endpoint in tight loops — 1 request/sec is plenty for this volume.
