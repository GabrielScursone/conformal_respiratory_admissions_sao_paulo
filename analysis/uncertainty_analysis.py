"""Main re-analysis: online conformal calibration, coverage by exposure regime, proper scores and high-demand alerts.
Usage: python analysis/uncertainty_analysis.py <forecasts.csv> <results_dir> [regime_lag]
regime_lag = 0 defines the calibration regimes from same-day exposures (main analysis); 1 uses the exposures of the
previous day (ex-ante replication). Evaluation strata always use the exposures of the day being forecast."""
import sys, os, json
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from conformal import *

pred_csv, OUT = sys.argv[1:3]
LAG = int(sys.argv[3]) if len(sys.argv) > 3 else 0
os.makedirs(OUT, exist_ok=True)
W, GAMMA, SPAN = 365, 0.005, 28
df, raw = load(pred_csv)
y = df["y_true"].values
idx = np.where(df.index >= EVAL_START)[0]
dates, n = df.index[idx], len(idx)
yy = y[idx]
groups, X, TH = regimes(df, raw)                                   # regimes of the forecast day (evaluation)


def calibration_groups(lag=LAG, **kw):
    """Regime used for calibration: exposures observed `lag` days before the forecast day."""
    g = pd.Series(regimes(raw, raw, **kw)[0], index=raw.index)
    return g.shift(lag).reindex(df.index).astype(int).values


cal_groups = calibration_groups()
S = {"Cold days": X["cold"][idx], "PM2.5 episodes": X["pm"][idx], "Hot days": X["hot"][idx],
     "NO2 episodes": X["no2"][idx], "Other days": (groups == OTHER)[idx]}
Y = {str(k): np.asarray(dates.year == k) for k in YEARS}
CELLS = {**Y, **S}
ALL = np.ones(n, bool)
BOOT = block_index(n)
calib = np.asarray(df.index < EVAL_START)
summary = {"thresholds": {k: round(float(v), 3) for k, v in TH.items()}, "n_eval": n,
           "strata_n": {k: int(v.sum()) for k, v in S.items()},
           "regime_n": {str(g): int((groups[idx] == g).sum()) for g in (COLD, PMEP, HOT, OTHER)}}
prev = pd.Series(regimes(raw, raw)[0], index=raw.index).shift(1).reindex(df.index).values[idx]
summary["same_regime_on_previous_day"] = {str(g): float((prev[groups[idx] == g] == g).mean()) for g in (COLD, PMEP, HOT, OTHER)}
save = lambda o, f: json.dump(o, open(f"{OUT}/{f}", "w"), indent=1, default=float)

# ---------------------------------------------------------------- 1. point accuracy
rows = []
for k, c in MODELS.items():
    for per, m in [("2019-2022", ALL)] + list(Y.items()):
        e, o = df[f"r_{k}"].values[idx][m], yy[m]
        rows.append({"model": k, "period": per, "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                     "MAPE": 100 * np.mean(np.abs(e) / o), "R2": 1 - (e ** 2).sum() / ((o - o.mean()) ** 2).sum(), "bias": e.mean()})
pd.DataFrame(rows).to_csv(f"{OUT}/point_metrics.csv", index=False)

# ---------------------------------------------------------------- 2. eight calibration schemes
r, yh = df["r_hybrid"].values, df["y_pred"].values


def scheme(name, a, r=r, yh=yh, W=W, gamma=GAMMA, grp=cal_groups, span=SPAN, rate=0.1, info=None):
    if name == "Static split": return static_split(r, yh, idx, calib, a)
    if name == "Rolling window": return rolling(r, yh, idx, W, a)
    if name == "ACI": return aci(r, yh, idx, W, a, gamma, info)
    if name == "DtACI": return dtaci(r, yh, idx, W, a, info=info)
    if name == "Quantile tracking": return quantile_tracking(r, yh, idx, W, a, rate)
    if name == "Mondrian": return mondrian(r, yh, idx, grp, W, a, info)
    if name == "ES-ACI": return es_aci(r, yh, idx, grp, W, a, gamma, info)
    if name == "Scaled window": return scaled_rolling(r, yh, idx, W, a, span)
    if name in ("Scaled ACI", "Scaled ES-ACI"):
        z, sc, first = scaled_stream(r, span)
        z = np.where(np.isfinite(z), z, 0.0)          # warm-up days are outside every window used below
        zero, idx0 = np.zeros_like(yh), idx
        Ws = W if first == 0 else W
        q = np.empty(n)
        fn = aci if name == "Scaled ACI" else es_aci
        zz = z.copy(); zz[:first] = np.nan
        L, U = _on_valid(fn, zz, zero, idx0, Ws, a, gamma, grp, name)
        return yh[idx] + L * sc[idx], yh[idx] + U * sc[idx]
    raise ValueError(name)


def _on_valid(fn, z, zero, tix, W, a, gamma, grp, name):
    first = int(np.argmax(np.isfinite(z)))
    zc, gc, zr = z[first:], grp[first:], zero[first:]
    t2 = tix - first
    return fn(zc, zr, t2, W, a, gamma) if name == "Scaled ACI" else fn(zc, zr, t2, gc, W, a, gamma)


SCHEMES = ["Static split", "Rolling window", "ACI", "DtACI", "Quantile tracking", "Mondrian", "ES-ACI", "Scaled window"]
LEVELS = [0.20, 0.10, 0.05]


def evaluate(L, U, a, boot=False):
    cov = ((yy >= L) & (yy <= U)).astype(float)
    w = U - L
    d = {"coverage": cov.mean(), "width": w.mean(), "IS": interval_score(yy, L, U, a).mean()}
    for k, m in CELLS.items():
        d[f"cov_{k}"] = cov[m].mean()
        d[f"width_{k}"] = w[m].mean()
    d["max_abs_dev"] = max(abs(d[f"cov_{k}"] - (1 - a)) for k in CELLS)
    d["worst_cell"] = max(CELLS, key=lambda k: abs(d[f"cov_{k}"] - (1 - a)))
    d["min_trailing90"] = pd.Series(cov).rolling(90).mean().min()
    if boot:
        d["ci_All days"] = pct_ci([cov[b].mean() for b in BOOT])
        for k, m in CELLS.items():
            d[f"ci_{k}"] = pct_ci([cov[b][m[b]].mean() for b in BOOT if m[b].any()])
    return d


INT, rows, how = {}, [], {}
for a in LEVELS:
    for s in SCHEMES:
        info = {}
        INT[s, a] = scheme(s, a, info=info)
        rows.append({"level": round(1 - a, 2), "scheme": s, **evaluate(*INT[s, a], a, boot=True)})
        if info: how[f"{s} {round(1 - a, 2)}"] = info
summary["days_with_negative_lower_bound"] = {f"{s} {round(1 - a, 2)}": int((INT[s, a][0] < 0).sum()) for a in LEVELS for s in SCHEMES if (INT[s, a][0] < 0).any()}
save(rows, "schemes.json")
pd.DataFrame(rows).drop(columns=[c for c in rows[0] if c.startswith("ci_")]).to_csv(f"{OUT}/schemes.csv", index=False)
summary["threshold_rule_days"] = how
COV = {k: ((yy >= L) & (yy <= U)).astype(float) for k, (L, U) in INT.items()}
IS = {k: interval_score(yy, *v, k[1]) for k, v in INT.items()}
pd.DataFrame({s: pd.Series(COV[s, 0.10], index=dates).rolling(90).mean() for s in SCHEMES}).to_csv(f"{OUT}/trailing_coverage_90d.csv")

# finite-sample ACI bound (Gibbs and Candes 2021, Prop. 4.1): |mean err - alpha| <= (max(alpha, 1-alpha) + gamma) / (T*gamma)
bound = lambda T, a=0.10, g=GAMMA: (max(a, 1 - a) + g) / (T * g)
summary["aci_bound"] = {"all": bound(n), **{k: bound(v) for k, v in summary["regime_n"].items()}}

# ---------------------------------------------------------------- 3. are the differences larger than sampling noise?
pair = []
for a in LEVELS:
    for s in SCHEMES:
        for ref in ("Rolling window", "ACI", "DtACI", "ES-ACI"):
            if s == ref: continue
            row = {"level": round(1 - a, 2), "scheme": s, "reference": ref}
            d = COV[s, a] - COV[ref, a]
            for k in ("Cold days", "PM2.5 episodes", "Hot days"):
                m = S[k]
                row[k] = d[m].mean()
                row[f"ci_{k}"] = pct_ci([d[b][m[b]].mean() for b in BOOT if m[b].any()])
            row["IS"] = dm_test(IS[s, a] - IS[ref, a])
            row["IS_rel_%"] = 100 * (IS[s, a].mean() / IS[ref, a].mean() - 1)
            row["width_rel_%"] = 100 * ((INT[s, a][1] - INT[s, a][0]).mean() / (INT[ref, a][1] - INT[ref, a][0]).mean() - 1)
            pair.append(row)
save(pair, "paired.json")
rng = np.random.default_rng(2026)
ref_dev = {}
for a in LEVELS:
    sim = rng.random((20000, n)) < (1 - a)
    md = np.max(np.abs(np.stack([sim[:, m].mean(1) for m in CELLS.values()], 1) - (1 - a)), axis=1)
    ref_dev[str(round(1 - a, 2))] = {"median": np.median(md), "p95": np.percentile(md, 95),
        **{f"p_{s}": float((md >= next(x["max_abs_dev"] for x in rows if x["scheme"] == s and x["level"] == round(1 - a, 2)) - 1e-12).mean()) for s in SCHEMES}}
save(ref_dev, "maxdev_reference.json")

# ---------------------------------------------------------------- 4. where the cold-day shortfall comes from
sc = error_scale(r, SPAN)
ae, zz, gg = np.abs(r)[idx], (np.abs(r) / sc)[idx], groups[idx]
diag = {}
for g, nm in {COLD: "Cold days", PMEP: "PM2.5 episodes", HOT: "Hot days"}.items():
    f = lambda v, i=None: (v[gg == g].mean() / v[gg == OTHER].mean()) if i is None else (v[i][gg[i] == g].mean() / v[i][gg[i] == OTHER].mean())
    diag[nm] = {"mae": ae[gg == g].mean(), "ratio_abs": f(ae), "ci_abs": pct_ci([f(ae, i) for i in BOOT]),
                "ratio_scaled": f(zz), "ci_scaled": pct_ci([f(zz, i) for i in BOOT]),
                "q90_abs": np.quantile(ae[gg == g], .9), "q90_scaled": np.quantile(zz[gg == g], .9)}
diag["Other days"] = {"mae": ae[gg == OTHER].mean(), "q90_abs": np.quantile(ae[gg == OTHER], .9), "q90_scaled": np.quantile(zz[gg == OTHER], .9)}
a_s = pd.Series(np.abs(r))
diag["acf_abs_error"] = {str(l): a_s.autocorr(l) for l in (1, 7, 14, 28)}
from scipy.stats import spearmanr
for var in ("TEMPMED", "PM2_5"):
    v = df[var].values[idx]
    diag[f"spearman_{var}"] = {"abs_error": dict(zip(("rho", "p"), spearmanr(ae, v))), "scaled_error": dict(zip(("rho", "p"), spearmanr(zz, v)))}
NM = {COLD: "Cold days", PMEP: "PM2.5 episodes", HOT: "Hot days", OTHER: "Other days"}
diag["by_regime_90"] = {s_: {NM[g]: {"IS": IS[s_, 0.10][gg == g].mean(), "width": (INT[s_, 0.10][1] - INT[s_, 0.10][0])[gg == g].mean()} for g in NM} for s_ in SCHEMES}
diag["calibration_days_in_window"] = {NM[g]: dict(zip(("median", "min", "max"), (lambda c: (np.median(c), min(c), max(c)))([int((cal_groups[t - W:t] == g).sum()) for t in idx if cal_groups[t] == g]))) for g in NM}
diag["residual_sd"] = {"all": r[idx].std(ddof=1), "cold": r[idx][S["Cold days"]].std(ddof=1)}
diag["bias_cold"] = r[idx][S["Cold days"]].mean()
save(diag, "cold_day_diagnostic.json")
dec = []
for var in ("TEMPMED", "PM2_5"):
    v = df[var].values[idx]
    b = np.clip(np.digitize(v, np.quantile(v, np.linspace(0, 1, 11))[1:-1]), 0, 9)
    for k in range(10):
        m = b == k
        dec.append({"variable": var, "decile": k + 1, "x_mid": np.median(v[m]), "n": int(m.sum()),
                    "MAE": ae[m].mean(), "ci": pct_ci([ae[i][m[i]].mean() for i in BOOT]),
                    "scaled": zz[m].mean(), "ci_scaled": pct_ci([zz[i][m[i]].mean() for i in BOOT])})
save(dec, "error_deciles.json")

# ---------------------------------------------------------------- 5. weighted interval score of predictive distributions
ALPHAS = [0.02, 0.05] + [k / 10 for k in range(1, 10)]


def wis(res, fc, scaled=True, grp=None):
    s = error_scale(res, SPAN) if scaled else np.ones_like(res)
    z, out = res / s, np.empty(n)
    for j, t in enumerate(idx):
        c = z[max(0, t - W):t]
        ok = np.isfinite(c)
        if grp is not None and (ok & (grp[max(0, t - W):t] == grp[t])).sum() >= 60:
            ok &= grp[max(0, t - W):t] == grp[t]
        c = c[ok]
        tot = 0.5 * abs(y[t] - (fc[t] + s[t] * np.median(c)))
        for a in ALPHAS:
            l, u = lower_q(c, a / 2), conf_q(c, 1 - a / 2)
            l = c.min() if not np.isfinite(l) else l
            u = c.max() if not np.isfinite(u) else u
            tot += (a / 2) * interval_score(y[t], fc[t] + s[t] * l, fc[t] + s[t] * u, a)
        out[j] = tot / (len(ALPHAS) + 0.5)
    return out


WS = {k: wis(df[f"r_{k}"].values, df[c].values) for k, c in MODELS.items()}
WS["hybrid_unscaled"] = wis(r, yh, scaled=False)
WS["elasticnet_unscaled"] = wis(df["r_elasticnet"].values, df["baseline_improved"].values, scaled=False)
WS["hybrid_stratified"] = wis(r, yh, scaled=False, grp=cal_groups)
rows = []
for s, m in [("All days", ALL)] + [(k, S[k]) for k in ("Cold days", "Hot days", "PM2.5 episodes", "NO2 episodes", "Other days")] + list(Y.items()):
    rel = lambda i=None: 100 * (1 - (WS["hybrid"][m].mean() / WS["elasticnet"][m].mean() if i is None else WS["hybrid"][i][m[i]].mean() / WS["elasticnet"][i][m[i]].mean()))
    rows.append({"stratum": s, "n": int(m.sum()), **{k: WS[k][m].mean() for k in WS}, "gain_vs_EN": rel(), "gain_ci": pct_ci([rel(i) for i in BOOT if m[i].any()])})
save(rows, "wis.json")
summary["DM_WIS"] = {f"{a}-{b}": dm_test(WS[a] - WS[b]) for a, b in [("hybrid", "elasticnet"), ("hybrid", "weekly"), ("hybrid", "seasonal"), ("hybrid", "hybrid_unscaled"),
                     ("hybrid_unscaled", "elasticnet_unscaled"), ("hybrid_stratified", "hybrid_unscaled")]}
sel = df["selected_strategy"].values[idx] if "selected_strategy" in df else None
if sel is not None: summary["days_with_linear_forecast_only"] = int((sel == "base_only").sum())

# ---------------------------------------------------------------- 6. probabilities of a high-demand day
Yall = raw["HOSPCIDX"]
tau = Yall.shift(1).rolling(365, min_periods=300).quantile(0.90).reindex(df.index).values
event = pd.Series((y > tau).astype(float), index=df.index)
ev = event.values[idx].astype(int)
clim = event.shift(1).rolling(365, min_periods=300).mean().values[idx]
rec28 = event.shift(1).rolling(28).mean().values[idx]


def p_exceed(res, fc, scaled=True, grp=None):
    s = error_scale(res, SPAN) if scaled else np.ones_like(res)
    z, p = res / s, np.empty(n)
    for j, t in enumerate(idx):
        c = z[max(0, t - W):t]
        ok = np.isfinite(c)
        if grp is not None and (ok & (grp[max(0, t - W):t] == grp[t])).sum() >= 60:
            ok &= grp[max(0, t - W):t] == grp[t]
        c = c[ok]
        p[j] = (np.sum(c > (tau[t] - fc[t]) / s[t]) + 0.5) / (len(c) + 1)
    return p


P = {k: p_exceed(df[f"r_{k}"].values, df[c].values) for k, c in MODELS.items()}
P["hybrid_unscaled"] = p_exceed(r, yh, scaled=False)
P["hybrid_stratified"] = p_exceed(r, yh, scaled=False, grp=cal_groups)
P["climatology"], P["recent28"] = clim, rec28
bs = lambda p, i=slice(None): np.mean((p[i] - ev[i]) ** 2)


def corp(p):
    """CORP decomposition of the Brier score (Dimitriadis et al. 2021): miscalibration, discrimination, uncertainty."""
    c = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, ev).predict(p)
    b, bc, bu = bs(p), np.mean((c - ev) ** 2), np.mean((ev.mean() - ev) ** 2)
    return {"MCB": b - bc, "DSC": bu - bc, "UNC": bu}


rows = []
for k, p in P.items():
    row = {"forecast": k, "Brier": bs(p), "BSS": 1 - bs(p) / bs(clim), "BSS_CI": pct_ci([1 - bs(p, i) / bs(clim, i) for i in BOOT]),
           "BSS28": 1 - bs(p) / bs(rec28), "BSS28_CI": pct_ci([1 - bs(p, i) / bs(rec28, i) for i in BOOT]), "AUC": roc_auc_score(ev, p), **corp(p)}
    for thr in (0.3, 0.5):
        al = p >= thr
        h, f, ms = int((al & (ev == 1)).sum()), int((al & (ev == 0)).sum()), int((~al & (ev == 1)).sum())
        row |= {f"POD@{thr}": h / (h + ms), f"FAR@{thr}": f / max(1, h + f), f"CSI@{thr}": h / (h + f + ms), f"alerts@{thr}": int(al.sum())}
    rows.append(row)
    if k in MODELS:
        a_, b_, _ = roc_curve(ev, p)
        pd.DataFrame({"fpr": a_, "tpr": b_}).to_csv(f"{OUT}/roc_{k}.csv", index=False)
save(rows, "alerts.json")
summary["brier_hybrid_minus_EN"] = [bs(P["hybrid"]) - bs(P["elasticnet"])] + pct_ci([bs(P["hybrid"], i) - bs(P["elasticnet"], i) for i in BOOT])
# CORP reliability curves with 90% consistency bands (events redrawn from the forecast probabilities)
rel, rng = [], np.random.default_rng(7)
grid = np.linspace(0, 1, 101)
for k in ("hybrid", "elasticnet", "weekly"):
    p = P[k]
    f = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, ev)
    ok = (grid >= p.min()) & (grid <= p.max())
    sims = np.array([IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, rng.random(n) < p).predict(grid[ok]) for _ in range(500)])
    for g_, v, lo, hi in zip(grid[ok], f.predict(grid[ok]), np.percentile(sims, 5, 0), np.percentile(sims, 95, 0)):
        rel.append({"forecast": k, "p": g_, "recalibrated": v, "band_lo": lo, "band_hi": hi})
pd.DataFrame(rel).to_csv(f"{OUT}/reliability_corp.csv", index=False)
by = lambda v, key: {str(k): float(x) for k, x in pd.Series(v, index=dates).groupby(key).sum().items()}
summary |= {"events": int(ev.sum()), "event_rate": ev.mean(), "events_by_month": by(ev, dates.month), "tau_range": [float(np.min(tau[idx])), float(np.max(tau[idx]))],
            "coverage_on_high_demand_days_90": {s: COV[s, 0.10][ev == 1].mean() for s in SCHEMES}}

# ---------------------------------------------------------------- 7. surveillance signals (above the 95% upper bound)
daily = pd.DataFrame({"date": dates, "y": yy, "yhat": yh[idx], "group": gg, "cal_group": cal_groups[idx], "TEMPMED": df["TEMPMED"].values[idx], "PM2_5": df["PM2_5"].values[idx], "scale": sc[idx], "tau": tau[idx], "event": ev})
for a in (0.5, 0.2, 0.1, 0.05):
    for tag, s in (("", "Scaled window"), ("_ES", "ES-ACI"), ("_RW", "Rolling window")):
        L, U = scheme(s, a)
        daily[f"L{round(100 * (1 - a))}{tag}"], daily[f"U{round(100 * (1 - a))}{tag}"] = L, U
for k in P: daily[f"p_{k}"] = P[k]
for k in MODELS: daily[f"WIS_{k}"] = WS[k]
sat = pd.Series(yy - yh[idx], index=dates)
summary["signals"] = {}
for tag, nm in (("", "Scaled window"), ("_ES", "ES-ACI")):
    up, lo = (daily.y > daily[f"U95{tag}"]).values, (daily.y < daily[f"L95{tag}"]).values
    t = np.where(up)[0]
    ep = int(1 + np.sum(np.diff(t) > 2)) if len(t) else 0
    sg = dates[up]
    summary["signals"][nm] = {"upper": int(up.sum()), "lower": int(lo.sum()), "by_year": by(up, dates.year), "episodes": ep, "on_high_demand_days": int((up & (ev == 1)).sum()),
                              "saturdays_2022": int(((sg.year == 2022) & (sg.dayofweek == 5)).sum()), "n_2022": int((sg.year == 2022).sum()),
                              "dates_2020": [str(x.date()) for x in sg[sg.year == 2020]], "dates_2022": [str(x.date()) for x in sg[sg.year == 2022]]}
    daily[f"signal{tag}"] = up.astype(int)
summary["saturday_bias"] = {str(k): float(v) for k, v in sat[sat.index.dayofweek == 5].groupby(sat[sat.index.dayofweek == 5].index.year).mean().items()}
wk = Yall.groupby([Yall.index.year, Yall.index.dayofweek]).mean().unstack()
summary["saturday_share_of_weekly_mean"] = {str(k): float(v) for k, v in (wk[5] / wk.mean(axis=1)).items()}
daily.to_csv(f"{OUT}/daily_outputs.csv", index=False)

# ---------------------------------------------------------------- 8. sensitivity (nominal 90%)
sens, a = [], 0.10


def add(block, setting, name, LU):
    sens.append({"analysis": block, "setting": setting, "scheme": name, **evaluate(*LU, a)})


for w_ in (180, 365, 730):
    for s in ("Rolling window", "ACI", "DtACI", "ES-ACI", "Scaled window"): add("Window length", f"W = {w_} days", s, scheme(s, a, W=w_))
for g_ in (0.001, 0.005, 0.01, 0.02, 0.05):
    for s in ("ACI", "ES-ACI"): add("ACI step size", f"γ = {g_}", s, scheme(s, a, gamma=g_))
for q_ in (0.05, 0.1, 0.2): add("Tracking rate", f"{q_}", "Quantile tracking", scheme("Quantile tracking", a, rate=q_))
for sp in (7, 14, 28, 56, 90): add("Error-scale span", f"{sp} days", "Scaled window", scheme("Scaled window", a, span=sp))
for nm, k in {"forecast": np.clip(yh, 1, None), "square root of forecast": np.sqrt(np.clip(yh, 1, None))}.items():
    add("Alternative scale", nm, "Scaled window", scaled_rolling(r, yh, idx, W, a, scale=k))
for nm, kw in {"P5/P95": dict(lo=.05, hi=.95), "P20/P80": dict(lo=.20, hi=.80), "temperature only": dict(use_pm=False), "PM2.5 only": dict(use_temp=False)}.items():
    add("Regime definition", nm, "ES-ACI", scheme("ES-ACI", a, grp=calibration_groups(**kw)))
add("Regime definition", "season only (Apr-Sep)", "ES-ACI", scheme("ES-ACI", a, grp=np.isin(df.index.month, range(4, 10)).astype(int)))
for s in ("Mondrian", "ES-ACI"): add("Regime definition", "previous-day exposure", s, scheme(s, a, grp=calibration_groups(1)))
for s in ("Scaled ACI", "Scaled ES-ACI"): add("Combined schemes", "scaled scores", s, scheme(s, a))
for k, nm in (("elasticnet", "ElasticNet core"), ("weekly", "Weekly persistence")):
    for s in ("Rolling window", "ACI", "DtACI", "Quantile tracking", "ES-ACI", "Scaled window"): add("Other forecaster", nm, s, scheme(s, a, r=df[f"r_{k}"].values, yh=df[MODELS[k]].values))
pd.DataFrame(sens).to_csv(f"{OUT}/sensitivity.csv", index=False)
blocks = {}
for b in (7, 14, 28):
    B = block_index(n, b=b)
    for s in ("ES-ACI", "Scaled window", "ACI"):
        d = COV[s, a] - COV["Rolling window", a]
        m = S["Cold days"]
        blocks[f"{s} b={b}"] = pct_ci([d[i][m[i]].mean() for i in B])
summary["cold_gap_ci_by_block_length"] = blocks
save(summary, "summary.json")
print("ok", OUT)
