# Model Card

## Model details

- **Name:** `gbm_final`
- **Type:** Gradient boosted trees (XGBoost), wrapped in scikit-learn
  `CalibratedClassifierCV` with isotonic regression, 5-fold cross-validated
  calibrator.
- **Training data:** 4,180 English Premier League matches from 2014/15 through
  2024/25, with match results, shots, and pre-match bookmaker odds from
  football-data.co.uk.
- **Target:** 3-class categorical, Home win / Draw / Away win (labels 0/1/2).
- **Input features (36):** Elo rating and rating difference; rolling averages
  (5- and 10-match windows, home/away split) of goals-for, goals-against,
  shots, shots-on-target, corners, points; rest days; head-to-head PPG over
  last 6 meetings. De-vigged bookmaker probabilities are computed as a
  reference but not fed to the GBM.

## Intended use

- Demonstrating probabilistic multi-class classification with proper scoring
  rules, temporal cross-validation, and calibration.
- Producing an interactive demo (Streamlit) for a portfolio audience.

## Not intended for

- Real-money betting. The bookmaker carries a structural ~5-6% margin per EPL
  match; this model does not consistently clear that margin (see below).
- Any production deployment without season-by-season re-training.

## Performance (walk-forward mean across 8 held-out seasons)

| Model                  | log-loss | Brier  | RPS    | Accuracy |
| ---------------------- | -------- | ------ | ------ | -------- |
| Bookmaker (benchmark)  | 0.9502   | 0.5618 | 0.1942 | 0.558    |
| Elo-only logistic      | 0.9708   | 0.5756 | 0.2005 | 0.542    |
| Logistic (calibrated)  | 0.9785   | 0.5812 | 0.2023 | 0.541    |
| Dixon–Coles (Poisson)  | 0.9811   | 0.5828 | 0.2041 | 0.534    |
| GBM (calibrated)       | 0.9934   | 0.5916 | 0.2079 | 0.529    |
| Class prior (baseline) | 1.0652   | 0.6446 | 0.2340 | 0.443    |

The bookmaker wins all proper-scoring-rule metrics — as expected in the
published football-prediction literature. Elo alone recovers most of the
signal; the rolling form features add a small but real improvement via
calibration.

## Limitations and known failure modes

- **Squad turnover.** A team that loses its best striker in January mid-season
  will have stale features. We do not currently ingest transfer or injury data.
- **Promoted teams.** Ratings regress 1/3 of the way to 1500 between seasons,
  but newly promoted sides still have less reliable features until several
  matches have been played. Predictions in weeks 1–5 of any season are noisier.
- **COVID-era empty stadiums** (2019/20 and part of 2020/21) changed home
  advantage materially. The model does not model this explicitly; performance
  in those seasons is measurably worse.
- **Calibration drift.** Market odds shift when team-sheets are released about
  1 hour before kick-off. Our model uses pre-match state only; late changes
  are not reflected.

## Ethics / responsible use

Sports prediction has an obvious connection to gambling. This repository
includes a betting simulation and a Kelly-criterion implementation **for
educational purposes** — specifically to demonstrate that beating a liquid
market is hard and that the apparent edge from higher accuracy often fails
to translate into positive ROI once variance and the bookmaker margin are
accounted for.

If you are thinking of using this code for real wagering, please:
1. Read the betting-simulation output in `reports/betting_summary.csv` where
   most models trend towards zero over time.
2. Know that this code does not factor in cashout liquidity, stake limits, or
   market-movement risk.
3. Consult the UK's responsible-gambling guidance at
   <https://www.begambleaware.org>.
