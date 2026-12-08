"""Features known at the close of day t, used to predict realised variance on day t+1."""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["rv_d"] = df["rv"]
    out["rv_w"] = df["rv"].rolling(5).mean()
    out["rv_m"] = df["rv"].rolling(22).mean()
    out["r2"] = df["r"] ** 2
    out["neg_r"] = np.minimum(df["r"], 0.0)       # leverage: bad news raises future volatility
    out["abs_r_w"] = df["r"].abs().rolling(5).mean()
    out["target"] = df["rv"].shift(-1)            # realised variance of the next day
    return out
