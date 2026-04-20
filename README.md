# Premier League Match Prediction

End-to-end machine-learning project that predicts English Premier League match outcomes (Home Win / Draw / Away Win) from team strength, rolling form, rest, head-to-head history, and bookmaker odds — evaluated against the bookmaker market as a benchmark.

Trained and evaluated on **11 seasons of real data** (2014/15 → 2024/25, **4,180 matches**) with strict expanding-window walk-forward cross-validation across 8 held-out seasons. Ships with reproducible models, a Streamlit demo, and a Typer CLI.

---

## Headline results

Mean metrics across 8 held-out seasons (2017/18 → 2024/25), sorted by log-loss. Lower is better for log-loss / Brier / RPS; higher is better for accuracy.

| Model                 | log-loss | Brier  | RPS    | Accuracy |
| --------------------- | -------- | ------ | ------ | -------- |
| Bookmaker (benchmark) | 0.9502   | 0.5618 | 0.1942 | 55.8%    |
| Elo-only logistic     | 0.9708   | 0.5756 | 0.2005 | 54.2%    |
| Logistic (calibrated) | 0.9785   | 0.5812 | 0.2023 | 54.1%    |
| Dixon–Coles (Poisson) | 0.9811   | 0.5828 | 0.2041 | 53.4%    |
| GBM (calibrated)      | 0.9934   | 0.5916 | 0.2079 | 52.9%    |
| Always predict Home   | 20.07    | 1.114  | 0.4426 | 44.3%    |

The bookmaker wins every proper scoring rule, as the literature predicts. **Elo alone — one feature — gets within 0.006 RPS of the market.** Probability calibration consistently improves log-loss. Full breakdown in [`docs/RESULTS.md`](docs/RESULTS.md).

![Model comparison – RPS](reports/figures/model_comparison_rps.png)

---

## What's interesting about this project

- **Honest evaluation.** Walk-forward CV by season — no shuffled splits, no leakage. The bookmaker is included as a baseline because beating proper scoring rules against the market is the only finish line that matters.
- **Proper scoring rules everywhere.** Headline metric is **Ranked Probability Score** (ordinal-aware), with log-loss and Brier alongside. Accuracy is reported but never optimised for.
- **Probability calibration as a first-class step.** Both logistic and GBM are wrapped in isotonic calibration; calibration curves are in [`reports/figures/calibration.png`](reports/figures/calibration.png).
- **A goals model alongside a classifier.** Dixon–Coles (Poisson with a low-score correction) is fit by maximum likelihood and produces match-outcome probabilities by enumeration — competitive with modern boosted trees on this data.
- **A betting simulation that tells the truth.** ¼-Kelly with a 3% edge threshold; every model trends to zero bankroll over the held-out history. The simulation exists to demonstrate *why* "but my probabilities look reasonable" is not enough to beat a 5–6% overround.

---

## Repository layout

```
pl-match-prediction/
├── src/plp/                  # Importable package
│   ├── data/                 # fetch_odds.py, build_dataset.py, scrape_fbref.py
│   ├── features/             # elo.py, form.py, assemble.py
│   ├── models/               # baselines, logistic, gbm, poisson_dixon_coles
│   ├── evaluation/           # metrics (log-loss, Brier, RPS), calibration, betting
│   ├── cv/                   # walkforward.py (expanding-window season CV)
│   ├── train.py  evaluate.py  cli.py
├── app/streamlit_app.py      # Clickable demo
├── notebooks/                # 01_eda.ipynb, 02_modelling_results.ipynb
├── tests/                    # 15 pytest tests (metrics, elo, form, dataset)
├── data/
│   ├── raw/odds/             # 11 season CSVs from football-data.co.uk
│   └── processed/            # matches.parquet, features.parquet
├── models/                   # gbm_final.joblib, logistic_final.joblib, dixon_coles_final.joblib
├── reports/                  # metrics.csv, predictions.parquet, figures/*.png
├── docs/                     # DATA.md, MODEL_CARD.md, RESULTS.md
├── pyproject.toml  Makefile  Dockerfile  LICENSE
└── .github/workflows/ci.yml  .pre-commit-config.yaml
```

---

## Quick start

```bash
# One-time setup (editable install with dev + app extras)
python -m pip install -e ".[dev,app]"

# Run the test suite (15 tests)
pytest

# Single-match prediction from the CLI (uses shipped final models)
plp predict --home "Liverpool" --away "Man City"
# Liverpool vs Man City
#   P(home win) = 0.530
#   P(draw)     = 0.290
#   P(away win) = 0.180
# Team names match the dataset's short form (e.g. "Man City", "Man Utd",
# "Nott Forest"). See data/processed/features.parquet for the full list.

# Interactive Streamlit demo
streamlit run app/streamlit_app.py
```

### Reproducing the full pipeline

```bash
python -m plp.data.fetch_odds        # ~30 s   downloads 11 season CSVs
python -m plp.data.build_dataset     # ~1 s    writes data/processed/matches.parquet
python -m plp.features.assemble      # ~3 s    writes data/processed/features.parquet
python -m plp.train                  # ~10 min walk-forward CV + saves final models
python -m plp.evaluate               # ~5 s    writes reports/figures/*.png
```

Or simply: `make data && make train && make evaluate`.

A `Dockerfile` is provided for a reproducible run environment.

---

## Methodology in one paragraph

For each season *s* in 2017/18…2024/25, train on every match before *s* and predict every match *in* *s*. Features are computed strictly from prior matches (no look-ahead): pre-match Elo with a home-advantage constant, rolling form windows for goals scored/conceded and points-per-game, days of rest, head-to-head record. Three model families compete: a calibrated multinomial **logistic regression**, a calibrated **gradient-boosted machine** (XGBoost), and a **Dixon–Coles** Poisson goals model. The bookmaker's implied probabilities (vig-adjusted by normalisation) are scored alongside as a benchmark, and a class-prior and "always-home" model establish the floor.

For the full data dictionary, intended use, and limitations: [`docs/DATA.md`](docs/DATA.md), [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/RESULTS.md`](docs/RESULTS.md).

---

## Tech stack

Python 3.10+ · pandas · NumPy · scikit-learn · XGBoost · SciPy · Typer · Streamlit · joblib · pytest · ruff · black · pre-commit · GitHub Actions CI · Docker

---

## Disclaimer

This is a portfolio project about probabilistic modelling and evaluation. The bookmaker carries a structural ~5–6% margin per EPL match, and the included betting simulation shows every model trending towards zero bankroll over time. **Do not use this for real wagering.**

---

## Licence

MIT — see [`LICENSE`](LICENSE).
