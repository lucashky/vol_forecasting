## Out-of-sample accuracy, averaged over 10 simulated markets (1,500 test days each)

| Model | Mean QLIKE | Std across seeds | Mean MSE | Best QLIKE (seeds out of 10) |
|---|---|---|---|---|
| HAR + leverage (OLS) | 0.0517 | 0.0037 | 0.22898 | 5 |
| Gradient boosting | 0.0524 | 0.0038 | 0.26160 | 4 |
| HAR-RV | 0.0561 | 0.0036 | 0.25011 | 1 |
| Naive (yesterday RV) | 0.0617 | 0.0021 | 0.28965 | 0 |
| Rolling mean 22d | 0.1439 | 0.0185 | 0.66073 | 0 |
| GARCH(1,1) | 0.1548 | 0.0258 | 0.75185 | 0 |
| EWMA (RiskMetrics) | 0.1759 | 0.0299 | 0.78950 | 0 |

## Diebold-Mariano test vs HAR-RV (seed 0, QLIKE loss, Newey-West lag 10)

| Model | DM statistic | p-value | Verdict |
|---|---|---|---|
| Naive (yesterday RV) | +1.34 | 0.182 | not significant |
| Rolling mean 22d | +9.26 | 0.000 | significantly worse |
| EWMA (RiskMetrics) | +8.30 | 0.000 | significantly worse |
| GARCH(1,1) | +10.61 | 0.000 | significantly worse |
| HAR + leverage (OLS) | -2.41 | 0.016 | significantly better |
| Gradient boosting | -2.59 | 0.010 | significantly better |
