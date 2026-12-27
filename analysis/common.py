"""Shared loaders, exposure regimes, scores and inference helpers."""
import os
import numpy as np, pandas as pd
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERIES = os.path.join(ROOT, "data", "daily_series_2017_2022.csv")
ENV = ["PM10", "PM2_5", "O3", "NO2", "SO2", "CO", "TEMPMED", "UMIDRELAT", "PRECIPIT", "RADIACAO", "VELVENTO", "PRESSAOATM"]
MODELS = {"hybrid": "y_pred", "elasticnet": "baseline_improved", "weekly": "baseline_weekly", "seasonal": "baseline_seasonal"}
EVAL_START = pd.Timestamp("2019-01-01")
YEARS = [2019, 2020, 2021, 2022]
COLD, PMEP, HOT, OTHER = 1, 2, 3, 0


def load(pred_csv, series_csv=SERIES):
    """Joins the walk-forward forecasts with the daily series of admissions and exposures."""
    p = pd.read_csv(pred_csv, parse_dates=["date"]).set_index("date").sort_index()
    d = pd.read_csv(series_csv, parse_dates=["date"], float_precision="round_trip").set_index("date").sort_index()
    df = p.join(d[ENV + ["HOSPCIDX"]], how="left")
    assert np.allclose(df["y_true"].values, df["HOSPCIDX"].values), "target mismatch"
    for k, c in MODELS.items():
        df[f"r_{k}"] = df["y_true"] - df[c]
    return df, d


def regimes(df, raw, lo=0.10, hi=0.90, use_pm=True, use_temp=True):
    """Mutually exclusive exposure regimes with thresholds fixed from 2017-2018 (before any evaluation)."""
    ref = raw.loc[:"2018-12-31"]
    th = {"T_lo": ref["TEMPMED"].quantile(lo), "T_hi": ref["TEMPMED"].quantile(hi),
          "PM_hi": ref["PM2_5"].quantile(hi), "NO2_hi": ref["NO2"].quantile(hi)}
    cold = df["TEMPMED"].values <= th["T_lo"]
    hot = df["TEMPMED"].values >= th["T_hi"]
    pm = df["PM2_5"].values >= th["PM_hi"]
    no2 = df["NO2"].values >= th["NO2_hi"]
    g = np.where(cold & use_temp, COLD, np.where(pm & use_pm, PMEP, np.where(hot & use_temp, HOT, OTHER)))
    return g, {"cold": cold, "hot": hot, "pm": pm, "no2": no2}, th


def conf_q(scores, level):
    """Conformal quantile: the ceil((n+1)*level)-th smallest score; inf when not attainable."""
    s = np.sort(np.asarray(scores, float))
    n = len(s)
    k = int(np.ceil((n + 1) * level - 1e-9))
    if k > n:
        return np.inf
    if k < 1:
        return -np.inf
    return s[k - 1]


def lower_q(scores, level):
    """Lower conformal quantile of signed scores: the floor((n+1)*level)-th smallest."""
    s = np.sort(np.asarray(scores, float))
    k = int(np.floor((len(s) + 1) * level + 1e-9))
    return -np.inf if k < 1 else s[k - 1]


def interval_score(y, l, u, a):
    return (u - l) + (2 / a) * np.clip(l - y, 0, None) + (2 / a) * np.clip(y - u, 0, None)


def block_index(n, B=2000, b=14, seed=2026):
    """Moving-block bootstrap: B index vectors of length n made of blocks of b consecutive days."""
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / b))
    return [np.concatenate([np.arange(s, s + b) for s in rng.integers(0, n - b + 1, size=k)])[:n] for _ in range(B)]


def pct_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def dm_test(d):
    """Diebold-Mariano statistic with a Bartlett-kernel long-run variance (lag = floor(4*(T/100)^(2/9)))."""
    d = np.asarray(d, float)
    T = len(d)
    m = d.mean()
    L = int(np.floor(4 * (T / 100) ** (2 / 9)))
    s = np.mean((d - m) ** 2)
    for l in range(1, L + 1):
        s += 2 * (1 - l / (L + 1)) * np.mean((d[l:] - m) * (d[:-l] - m))
    z = m / np.sqrt(s / T)
    return {"mean_diff": float(m), "z": float(z), "p": float(2 * (1 - norm.cdf(abs(z)))), "lags": L}
