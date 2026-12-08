"""Reproduce the README tables and figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volfc.forecast import walk_forward
from volfc.losses import diebold_mariano, mse, qlike
from volfc.simulate import simulate_sv

N, TEST_START, SEEDS = 4000, 2500, list(range(10))
BENCH = "HAR-RV"
lines = []
all_q, all_m = [], []
main = None
for s in SEEDS:
    df = simulate_sv(N, seed=s)
    fc = walk_forward(df, TEST_START, refit_every=100, seed=s)
    models = [c for c in fc.columns if c != "target"]
    all_q.append({m: qlike(fc["target"].to_numpy(), fc[m].to_numpy()).mean() for m in models})
    all_m.append({m: mse(fc["target"].to_numpy(), fc[m].to_numpy()).mean() for m in models})
    if s == 0:
        main = fc

Q = pd.DataFrame(all_q)
M = pd.DataFrame(all_m)
summary = pd.DataFrame({
    "Mean QLIKE": Q.mean(),
    "Std across seeds": Q.std(),
    "Mean MSE": M.mean(),
    "Best QLIKE in x/10 seeds": (Q.rank(axis=1) == 1).sum(),
}).sort_values("Mean QLIKE")
lines.append("## Out-of-sample accuracy, averaged over 10 simulated markets (1,500 test days each)\n")
lines.append("| Model | Mean QLIKE | Std across seeds | Mean MSE | Best QLIKE (seeds out of 10) |")
lines.append("|---|---|---|---|---|")
for m, r in summary.iterrows():
    lines.append(f"| {m} | {r['Mean QLIKE']:.4f} | {r['Std across seeds']:.4f} | {r['Mean MSE']:.5f} | {int(r['Best QLIKE in x/10 seeds'])} |")

# Diebold-Mariano against HAR on the first market (seed 0)
lines.append(f"\n## Diebold-Mariano test vs {BENCH} (seed 0, QLIKE loss, Newey-West lag 10)\n")
lines.append("| Model | DM statistic | p-value | Verdict |")
lines.append("|---|---|---|---|")
y = main["target"].to_numpy()
for m in [c for c in main.columns if c not in ("target", BENCH)]:
    stat, p = diebold_mariano(qlike(y, main[m].to_numpy()), qlike(y, main[BENCH].to_numpy()))
    verdict = "significantly better" if (p < 0.05 and stat < 0) else "significantly worse" if (p < 0.05) else "not significant"
    lines.append(f"| {m} | {stat:+.2f} | {p:.3f} | {verdict} |")

open("results/results.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

# Figure 1: mean QLIKE per model
fig, ax = plt.subplots(figsize=(7, 3.8))
order = summary.index.tolist()
ax.barh(order[::-1], summary["Mean QLIKE"].to_numpy()[::-1], xerr=summary["Std across seeds"].to_numpy()[::-1], color="tab:blue")
ax.set_xlabel("Mean QLIKE (lower is better)")
ax.set_title("Out-of-sample volatility forecast accuracy")
plt.tight_layout()
plt.savefig("results/qlike_comparison.png", dpi=150)
plt.close()

# Figure 2: forecasts vs the (unobservable) true variance on 250 days
seg = slice(0, 250)
fig, ax = plt.subplots(figsize=(9, 3.8))
df0 = simulate_sv(N, seed=0)
true_next = df0["true_var"].shift(-1).iloc[TEST_START:N - 1].to_numpy()
ax.plot(true_next[seg], color="k", lw=1.5, label="True variance")
ax.plot(main["target"].to_numpy()[seg], color="lightgrey", lw=0.8, label="Realised variance (noisy)")
for m, c in [("HAR-RV", "tab:blue"), ("GARCH(1,1)", "tab:red")]:
    ax.plot(main[m].to_numpy()[seg], color=c, lw=1.1, label=m)
ax.set_xlabel("Test day")
ax.set_ylabel("Daily variance")
ax.legend(fontsize=7, ncol=2)
ax.set_title("One-day-ahead variance forecasts")
plt.tight_layout()
plt.savefig("results/forecast_example.png", dpi=150)
plt.close()
