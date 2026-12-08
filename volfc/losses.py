"""Loss functions and the Diebold-Mariano test of equal predictive accuracy."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def mse(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    return (rv - f) ** 2


def qlike(rv: np.ndarray, f: np.ndarray) -> np.ndarray:
    """QLIKE (Patton 2011): robust to noise in the variance proxy."""
    ratio = rv / f
    return ratio - np.log(ratio) - 1.0


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 10) -> tuple[float, float]:
    """DM statistic on d = loss_a - loss_b with a Newey-West long-run variance.

    Negative statistic: model A has the lower loss. Returns (statistic, two-sided p-value).
    """
    d = loss_a - loss_b
    n = len(d)
    dbar = d.mean()
    dc = d - dbar
    lrv = np.dot(dc, dc) / n
    for k in range(1, lag + 1):
        w = 1.0 - k / (lag + 1.0)
        lrv += 2.0 * w * np.dot(dc[k:], dc[:-k]) / n
    stat = dbar / np.sqrt(lrv / n)
    return float(stat), float(2.0 * (1.0 - norm.cdf(abs(stat))))
