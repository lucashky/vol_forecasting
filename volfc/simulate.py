"""Stochastic-volatility simulator with leverage effect and a noisy realised-variance proxy.

log sigma_t^2 follows an AR(1); returns r_t = sigma_t * eps_t, and the shock to next-day
log-variance is negatively correlated with eps_t (leverage). The model is NOT a GARCH, so a
GARCH forecaster is genuinely misspecified. Realised variance is sigma_t^2 times a
log-normal measurement error, mimicking an intraday estimator.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_sv(n: int, mu: float = -0.2, phi: float = 0.97, tau: float = 0.20,
                leverage: float = -0.5, rv_noise: float = 0.20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    indep = rng.standard_normal(n)
    eta = leverage * eps + np.sqrt(1.0 - leverage**2) * indep   # corr(eta_t, eps_t) = leverage
    h = np.empty(n)                                              # log-variance
    h[0] = mu
    for t in range(1, n):
        # variance of day t depends on the shock realised on day t-1 (leverage effect)
        h[t] = mu + phi * (h[t - 1] - mu) + tau * eta[t - 1]
    sigma2 = np.exp(h)
    r = np.sqrt(sigma2) * eps
    rv = sigma2 * np.exp(rv_noise * rng.standard_normal(n) - 0.5 * rv_noise**2)
    return pd.DataFrame({"r": r, "rv": rv, "true_var": sigma2})
