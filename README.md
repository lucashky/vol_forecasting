# Volatility Forecasting: GARCH vs HAR vs Machine Learning

One-day-ahead forecasts of **realised variance**, compared out of sample with a strict **walk-forward** protocol (no look-ahead, tested), the **QLIKE** loss, and the **Diebold-Mariano** test of equal predictive accuracy.

> **Data.** Simulated stochastic-volatility markets (AR(1) log-variance, leverage effect, noisy realised-variance proxy), 4,000 days each, 10 independent seeds, last 1,500 days used for testing. The simulator is *not* a GARCH, so the GARCH forecaster is genuinely misspecified. All conclusions apply to this synthetic world and must be re-checked on real data.

## Models

| Model | Information used |
|---|---|
| Naive (yesterday RV), Rolling mean 22d | Realised variance (RV) |
| EWMA (RiskMetrics), GARCH(1,1) | Daily returns only |
| HAR-RV (Corsi 2009) | RV averaged over 1, 5 and 22 days, OLS |
| HAR + leverage (OLS) | HAR features + negative-return part, recent absolute returns, squared return |
| Gradient boosting | Same features as HAR + leverage |

Models are re-fitted every 100 days on past data only. A unit test verifies that changing the future does not change any past forecast.

## Results (full tables in [`results/results.md`](results/results.md))

Averaged over 10 simulated markets:

| Model | Mean QLIKE | Std across seeds | Best in x/10 seeds |
|---|---|---|---|
| HAR + leverage (OLS) | 0.0517 | 0.0037 | 5 |
| Gradient boosting | 0.0524 | 0.0038 | 4 |
| HAR-RV | 0.0561 | 0.0036 | 1 |
| Naive (yesterday RV) | 0.0617 | 0.0021 | 0 |
| Rolling mean 22d | 0.1439 | 0.0185 | 0 |
| GARCH(1,1) | 0.1548 | 0.0258 | 0 |
| EWMA (RiskMetrics) | 0.1759 | 0.0299 | 0 |

Diebold-Mariano on one market (benchmark HAR-RV, QLIKE): HAR + leverage (p = 0.016) and gradient boosting (p = 0.010) are significantly better; GARCH, EWMA and rolling mean are significantly worse (p < 0.001); the naive forecast is not distinguishable (p = 0.18).

Interpretation:

1. **A cheap linear model is hard to beat.** Adding a leverage feature to HAR improves accuracy; gradient boosting reaches a similar level but is not better in MSE (0.262 vs 0.229) and wins QLIKE in fewer seeds.
2. **Do not read the gap between GARCH and HAR as "HAR is a better model".** HAR sees realised variance (a precise intraday-based measure), GARCH sees daily returns only. It is mostly an information advantage. A like-for-like comparison would give both models the same inputs.
3. **The choice of loss function matters.** QLIKE is robust to noise in the variance proxy; MSE is dominated by the few extreme days.

![qlike](results/qlike_comparison.png)
![example](results/forecast_example.png)

## Caveats

- Synthetic data; leverage and persistence are set by the simulator, so the benefit of the leverage feature is expected by construction.
- Gradient boosting uses default-like hyper-parameters, not tuned; a tuned model might do better.
- Forecast of variance only; no distribution or intraday data.

## Run it

```bash
pip install -r requirements.txt
pytest
python run_experiments.py
```

## References

Corsi (2009), *A simple approximate long-memory model of realized volatility*; Patton (2011), *Volatility forecast comparison using imperfect volatility proxies*; Diebold and Mariano (1995); Bollerslev (1986) for GARCH.
