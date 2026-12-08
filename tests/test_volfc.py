import numpy as np

from volfc.forecast import walk_forward
from volfc.garch import fit_garch
from volfc.losses import diebold_mariano, mse, qlike
from volfc.simulate import simulate_sv


def test_qlike_is_zero_at_perfect_forecast_and_minimised_at_the_mean():
    rv = np.array([0.5, 1.0, 2.0])
    assert np.allclose(qlike(rv, rv), 0.0)
    rng = np.random.default_rng(0)
    x = rng.chisquare(1, 200_000)                  # E[x] = 1
    grid = np.linspace(0.5, 1.5, 21)
    best = grid[np.argmin([qlike(x, np.full_like(x, g)).mean() for g in grid])]
    assert abs(best - 1.0) <= 0.05


def test_diebold_mariano_detects_better_forecast_and_not_noise():
    rng = np.random.default_rng(1)
    truth = rng.chisquare(3, 3000)
    good = truth * 0 + 3.0
    bad = truth * 0 + 5.0
    stat, p = diebold_mariano(mse(truth, good), mse(truth, bad))
    assert stat < 0 and p < 0.01
    a, b = rng.standard_normal(3000) ** 2, rng.standard_normal(3000) ** 2
    assert diebold_mariano(a, b)[1] > 0.01


def test_simulator_has_leverage_and_positive_variances():
    df = simulate_sv(20_000, seed=2)
    assert (df["rv"] > 0).all()
    corr = np.corrcoef(df["r"].iloc[:-1], np.log(df["true_var"].iloc[1:]))[0, 1]
    assert corr < -0.05                            # negative return -> higher next-day variance


def test_garch_fit_is_persistent_on_stochastic_volatility_data():
    df = simulate_sv(4000, seed=3)
    omega, alpha, beta = fit_garch(df["r"].to_numpy())
    assert alpha + beta > 0.9


def test_walk_forward_has_no_look_ahead():
    df = simulate_sv(1100, seed=4)
    base = walk_forward(df, test_start=700, refit_every=100)
    t_star = 900
    df2 = df.copy()
    rng = np.random.default_rng(99)
    df2.loc[t_star:, "r"] = rng.standard_normal(len(df2) - t_star) * 5.0
    df2.loc[t_star:, "rv"] = rng.random(len(df2) - t_star) * 20.0
    alt = walk_forward(df2, test_start=700, refit_every=100)
    cols = [c for c in base.columns if c != "target"]
    before = base.index < t_star
    assert np.allclose(base.loc[before, cols].to_numpy(), alt.loc[before, cols].to_numpy())
