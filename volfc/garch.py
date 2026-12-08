"""Gaussian quasi-ML GARCH(1,1)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def filter_variance(params, r, s2_init=None):
    omega, alpha, beta = params
    s2 = np.empty(len(r) + 1)
    s2[0] = np.var(r) if s2_init is None else s2_init
    for t in range(len(r)):
        s2[t + 1] = omega + alpha * r[t] ** 2 + beta * s2[t]
    return s2


def _nll(params, r):
    s2 = filter_variance(params, r)[:-1]
    if np.any(s2 <= 0):
        return 1e10
    return 0.5 * float(np.sum(np.log(s2) + r**2 / s2))


def fit_garch(r):
    v = np.var(r)
    res = minimize(_nll, np.array([0.05 * v, 0.08, 0.90]), args=(r,), method="SLSQP",
                   bounds=[(1e-10, None), (1e-6, 0.5), (0.3, 0.9995)],
                   constraints=[{"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2]}])
    return res.x
