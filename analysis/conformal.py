"""Online conformal interval constructors for a stream of out-of-sample residuals.
Every constructor uses, for day t, only residuals (and regimes) of days before t.
r: residuals y - yhat; t_index: positions of the evaluation days; W: calibration window (days); alpha: miscoverage."""
import numpy as np, pandas as pd
from common import conf_q


def _wrap(yhat, t_index, q):
    return yhat[t_index] - q, yhat[t_index] + q


def _q_from_level(s, at, pool=None):
    """Threshold for working level at. at <= 0 would need an infinite interval; the largest score in the
    window is used instead (finite, causal). Falls back to the pooled window when the group is too small."""
    if at <= 0:
        return (pool if pool is not None else s).max(), "max"
    if at >= 1:
        return 0.0, "zero"
    q = conf_q(s, 1 - at)
    if np.isfinite(q):
        return q, "ok"
    if pool is not None:
        q = conf_q(pool, 1 - at)
        if np.isfinite(q):
            return q, "pooled"
    return (pool if pool is not None else s).max(), "max"


def static_split(r, yhat, t_index, calib_mask, alpha):
    q = conf_q(np.abs(r[calib_mask]), 1 - alpha)
    return _wrap(yhat, t_index, np.full(len(t_index), q))


def rolling(r, yhat, t_index, W, alpha):
    q = np.array([conf_q(np.abs(r[max(0, t - W):t]), 1 - alpha) for t in t_index])
    return _wrap(yhat, t_index, q)


def aci(r, yhat, t_index, W, alpha, gamma=0.005, info=None):
    """Adaptive conformal inference (Gibbs and Candes 2021)."""
    a, q, how = alpha, np.empty(len(t_index)), []
    for j, t in enumerate(t_index):
        q[j], h = _q_from_level(np.abs(r[max(0, t - W):t]), a)
        how.append(h)
        a += gamma * (alpha - float(abs(r[t]) > q[j]))
    if info is not None:
        info.update(pd.Series(how).value_counts().to_dict())
    return _wrap(yhat, t_index, q)


GAMMAS = (0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064, 0.128)


def dtaci(r, yhat, t_index, W, alpha, gammas=GAMMAS, I=500, info=None):
    """Dynamically tuned ACI (Gibbs and Candes 2024, Algorithm 2): ACI experts with different step sizes are
    averaged with exponential weights; sigma and eta follow the authors' recommendation for |I| = 500."""
    g = np.array(gammas)
    K = len(g)
    sigma = 1 / (2 * I)
    eta = np.sqrt(3 / I) * np.sqrt((np.log(K * I) + 2) / ((1 - alpha) ** 2 * alpha ** 2))
    a, w, q, how = np.full(K, float(alpha)), np.ones(K), np.empty(len(t_index)), []
    for j, t in enumerate(t_index):
        s = np.abs(r[max(0, t - W):t])
        q[j], h = _q_from_level(s, float((w / w.sum() * a).sum()))
        how.append(h)
        beta = (1 + np.sum(s >= abs(r[t]))) / (len(s) + 1)
        loss = alpha * (beta - a) - np.minimum(0, beta - a)
        wb = w * np.exp(-eta * loss)
        w = (1 - sigma) * wb + wb.sum() * sigma / K
        a = a + g * (alpha - (a > beta).astype(float))
    if info is not None:
        info.update(pd.Series(how).value_counts().to_dict())
    return _wrap(yhat, t_index, q)


def quantile_tracking(r, yhat, t_index, W, alpha, rate=0.1):
    """Quantile tracking, the proportional part of conformal PID control (Angelopoulos, Candes and Tibshirani 2023).
    The threshold itself moves after each day, by rate * (largest score of the last W days) * (err - alpha). It starts
    from the conformal quantile of the burn-in scores. rate = 0.1 is the value recommended by the authors."""
    s = np.abs(r)
    q, out = conf_q(s[max(0, t_index[0] - W):t_index[0]], 1 - alpha), np.empty(len(t_index))
    for j, t in enumerate(t_index):
        out[j] = max(q, 0.0)
        q += rate * s[max(0, t - W + 1):t + 1].max() * (float(s[t] > out[j]) - alpha)
    return _wrap(yhat, t_index, out)


def mondrian(r, yhat, t_index, groups, W, alpha, info=None):
    """Mondrian (regime-wise) split conformal on a sliding window (Vovk 2013)."""
    q, how = np.empty(len(t_index)), []
    for j, t in enumerate(t_index):
        lo = max(0, t - W)
        pool = np.abs(r[lo:t])
        q[j], h = _q_from_level(pool[groups[lo:t] == groups[t]], alpha, pool)
        how.append(h)
    if info is not None:
        info.update(pd.Series(how).value_counts().to_dict())
    return _wrap(yhat, t_index, q)


def es_aci(r, yhat, t_index, groups, W, alpha, gamma=0.005, info=None):
    """Exposure-stratified ACI: Mondrian calibration set plus one ACI level per regime, updated only on days of that
    regime. A special case of group-conditional ACI with disjoint groups."""
    a = {g: alpha for g in np.unique(groups)}
    q, how = np.empty(len(t_index)), []
    for j, t in enumerate(t_index):
        lo, g = max(0, t - W), groups[t]
        pool = np.abs(r[lo:t])
        q[j], h = _q_from_level(pool[groups[lo:t] == g], a[g], pool)
        how.append(h)
        a[g] += gamma * (alpha - float(abs(r[t]) > q[j]))
    if info is not None:
        info.update(pd.Series(how).value_counts().to_dict())
    return _wrap(yhat, t_index, q)


def error_scale(r, span=28):
    """Exponentially weighted mean of past absolute residuals. scale[t] uses residuals up to day t-1 only:
    scale[t+1] = (1 - lam) * scale[t] + lam * |r[t]|, lam = 2 / (span + 1). The first `span` days are a warm-up (NaN)."""
    s = pd.Series(np.abs(r)).ewm(span=span, adjust=False).mean().shift(1).values.copy()
    s[:span] = np.nan
    return s


def scaled_rolling(r, yhat, t_index, W, alpha, span=28, scale=None):
    """Rolling window on scores divided by the recent error scale (locally weighted conformal, Lei et al. 2018).
    Another positive scale that is known before day t, such as the forecast itself, can be passed in `scale`."""
    sc = error_scale(r, span) if scale is None else np.asarray(scale, float)
    z = np.abs(r) / sc
    q = np.empty(len(t_index))
    for j, t in enumerate(t_index):
        c = z[max(0, t - W):t]
        q[j] = conf_q(c[np.isfinite(c)], 1 - alpha) * sc[t]
    return _wrap(yhat, t_index, q)


def scaled_stream(r, span=28):
    """Standardised residuals and scale, so that any constructor above can be applied to scaled scores."""
    sc = error_scale(r, span)
    first = int(np.argmax(np.isfinite(sc)))
    return r / sc, sc, first
