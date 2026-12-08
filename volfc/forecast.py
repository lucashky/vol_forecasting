"""Walk-forward forecasts of next-day realised variance. No look-ahead: each model is
re-fitted every `refit_every` days on an expanding window of past data only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from .features import build_features
from .garch import filter_variance, fit_garch

FLOOR = 1e-6


def walk_forward(df: pd.DataFrame, test_start: int, refit_every: int = 100, seed: int = 0) -> pd.DataFrame:
    feats = build_features(df)
    n = len(df)
    names = ["Naive (yesterday RV)", "Rolling mean 22d", "EWMA (RiskMetrics)", "GARCH(1,1)",
             "HAR-RV", "HAR + leverage (OLS)", "Gradient boosting"]
    pred = {k: np.full(n, np.nan) for k in names}
    har_cols = ["rv_d", "rv_w", "rv_m"]
    ext_cols = har_cols + ["neg_r", "abs_r_w", "r2"]

    # EWMA variance of returns (lambda = 0.94), running through the whole sample
    lam = 0.94
    ew = np.empty(n)
    ew[0] = df["r"].iloc[:50].var()
    for t in range(1, n):
        ew[t] = lam * ew[t - 1] + (1 - lam) * df["r"].iloc[t - 1] ** 2

    for start in range(test_start, n - 1, refit_every):
        end = min(start + refit_every, n - 1)
        # At the close of day `start` the targets rv[1..start] are known: rows 0..start-1 only.
        train = feats.iloc[:start].dropna()

        har = LinearRegression().fit(train[har_cols], train["target"])
        ext = LinearRegression().fit(train[ext_cols], train["target"])
        gbm = HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200,
                                            random_state=seed).fit(train[ext_cols], train["target"])
        g_params = fit_garch(df["r"].iloc[max(0, start - 1500):start].to_numpy())

        r_hist = df["r"].iloc[max(0, start - 1500):end].to_numpy()
        g_s2 = filter_variance(g_params, r_hist)        # g_s2[k+1] = forecast for day after r_hist[k]
        offset = start - max(0, start - 1500)

        for t in range(start, end):                     # forecast made at close of t for day t+1
            x_har = feats.loc[[t], har_cols]
            x_ext = feats.loc[[t], ext_cols]
            pred["Naive (yesterday RV)"][t] = df["rv"].iloc[t]
            pred["Rolling mean 22d"][t] = feats["rv_m"].iloc[t]
            pred["EWMA (RiskMetrics)"][t] = (lam * ew[t] + (1 - lam) * df["r"].iloc[t] ** 2)
            pred["GARCH(1,1)"][t] = g_s2[t - start + offset + 1]
            pred["HAR-RV"][t] = har.predict(x_har)[0]
            pred["HAR + leverage (OLS)"][t] = ext.predict(x_ext)[0]
            pred["Gradient boosting"][t] = gbm.predict(x_ext)[0]

    out = pd.DataFrame(pred)
    out["target"] = feats["target"]
    out = out.iloc[test_start:n - 1].copy()
    for k in names:
        out[k] = np.maximum(out[k], FLOOR)
    return out
