"""Dixon-Coles Poisson model for 3-class match outcomes via goal distribution.

Each team has an attack and defence strength. Home and away goals are modelled
as Poisson-distributed with rates:
    log(lambda_home) = mu + home_adv + attack_h + defence_a
    log(lambda_away) = mu           + attack_a + defence_h

Dixon-Coles (1997) corrects the joint PMF for low-score games (0-0, 1-0, 0-1,
1-1), which pure Poisson underfits.

The fit uses weighted MLE with an optional exponential time decay.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def _dc_tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
    """Dixon-Coles adjustment factor for low scores."""
    if x == 0 and y == 0:
        return 1.0 - lam * mu * rho
    if x == 0 and y == 1:
        return 1.0 + lam * rho
    if x == 1 and y == 0:
        return 1.0 + mu * rho
    if x == 1 and y == 1:
        return 1.0 - rho
    return 1.0


class DixonColes:
    def __init__(self, max_goals: int = 8, rho: float = -0.05):
        self.max_goals = max_goals
        self.rho = rho

    def fit(self, matches: pd.DataFrame, *, half_life_days: float | None = 180.0) -> DixonColes:
        df = matches.dropna(subset=["home_goals", "away_goals"]).copy()
        teams = sorted(set(df["home_team"]).union(df["away_team"]))
        n = len(teams)
        idx = {t: i for i, t in enumerate(teams)}

        home = df["home_team"].map(idx).to_numpy()
        away = df["away_team"].map(idx).to_numpy()
        gh = df["home_goals"].to_numpy(dtype=int)
        ga = df["away_goals"].to_numpy(dtype=int)

        # Time-decay weights: recent matches matter more for the fit.
        if half_life_days is None:
            weights = np.ones(len(df))
        else:
            days = (df["date"].max() - df["date"]).dt.days.to_numpy()
            weights = np.exp(-np.log(2) * days / half_life_days)

        # Params: n attack + n defence + home_adv + mu (+ rho stored as self.rho)
        def neg_log_lik(params: np.ndarray) -> float:
            attack = params[:n]
            defence = params[n : 2 * n]
            home_adv = params[-2]
            mu = params[-1]
            lam = np.exp(mu + home_adv + attack[home] + defence[away])
            nu = np.exp(mu + attack[away] + defence[home])
            ll = (
                gh * np.log(lam)
                - lam
                + ga * np.log(nu)
                - nu
                # constants dropped (factorials) for speed
            )
            # Dixon-Coles low-score adjustment
            tau = np.ones_like(lam)
            for i in range(len(df)):
                if gh[i] <= 1 and ga[i] <= 1:
                    tau[i] = _dc_tau(int(gh[i]), int(ga[i]), float(lam[i]), float(nu[i]), self.rho)
            tau = np.maximum(tau, 1e-9)
            ll = ll + np.log(tau)
            # Identifiability: penalise sum(attack) away from 0
            reg = 1e3 * (attack.sum() ** 2 + defence.sum() ** 2)
            return -float((weights * ll).sum()) + reg

        x0 = np.zeros(2 * n + 2)
        x0[-2] = 0.25  # home advantage prior
        x0[-1] = 0.1  # mu prior

        res = minimize(neg_log_lik, x0, method="L-BFGS-B")
        p = res.x
        self.teams_ = teams
        self.idx_ = idx
        self.attack_ = dict(zip(teams, p[:n], strict=True))
        self.defence_ = dict(zip(teams, p[n : 2 * n], strict=True))
        self.home_adv_ = float(p[-2])
        self.mu_ = float(p[-1])
        self.converged_ = bool(res.success)
        return self

    # -- inference --
    def _rates(self, home_team: str, away_team: str) -> tuple[float, float]:
        lam = np.exp(
            self.mu_
            + self.home_adv_
            + self.attack_.get(home_team, 0.0)
            + self.defence_.get(away_team, 0.0)
        )
        nu = np.exp(self.mu_ + self.attack_.get(away_team, 0.0) + self.defence_.get(home_team, 0.0))
        return float(lam), float(nu)

    def score_matrix(self, home_team: str, away_team: str) -> np.ndarray:
        lam, nu = self._rates(home_team, away_team)
        g = np.arange(self.max_goals + 1)
        ph = poisson.pmf(g, lam)
        pa = poisson.pmf(g, nu)
        mat = np.outer(ph, pa)
        # Apply DC correction to the four low-score cells
        for i in range(2):
            for j in range(2):
                mat[i, j] *= _dc_tau(i, j, lam, nu, self.rho)
        mat /= mat.sum()
        return mat

    def outcome_proba(self, home_team: str, away_team: str) -> np.ndarray:
        m = self.score_matrix(home_team, away_team)
        p_home = np.tril(m, -1).sum()
        p_draw = np.trace(m)
        p_away = np.triu(m, 1).sum()
        return np.array([p_home, p_draw, p_away])

    def predict_proba(self, matches: pd.DataFrame) -> np.ndarray:
        return np.vstack(
            [
                self.outcome_proba(h, a)
                for h, a in zip(matches["home_team"], matches["away_team"], strict=True)
            ]
        )
