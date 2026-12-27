"""Figure 7: decision-support dashboard prototype, built from the ex-ante replication, so its forecasts use only what is known on
the eve of the forecast day. Panel D is the exception: it comes from the auxiliary model of the thesis, fitted to the whole series. An interactive version is in dashboard/app.py. Usage: python analysis/fig7_dashboard.py [results_dir] [YYYY-MM-DD]"""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
setup()
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "exante")
ASOF = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2022-05-17")
d = pd.read_csv(f"{R}/daily_outputs.csv", parse_dates=["date"]).set_index("date")
TH = json.load(open(f"{R}/summary.json"))["thresholds"]
shap = pd.read_csv(os.path.join(ROOT, "forecasts", "shap_environmental_layer.csv"))
EVE, H0 = ASOF - pd.Timedelta(days=1), ASOF - pd.Timedelta(days=120)
hist, today, eve = d.loc[H0:EVE], d.loc[ASOF], d.loc[EVE]
w90, w365 = d.loc[ASOF - pd.Timedelta(days=90):EVE], d.loc[ASOF - pd.Timedelta(days=365):EVE]
inside = lambda q: (q.y >= q.L90) & (q.y <= q.U90)
k = {"date": str(ASOF.date()), "yhat": today.yhat, "L90": today.L90, "U90": today.U90, "L50": today.L50, "U50": today.U50, "p": today.p_hybrid, "tau": today.tau,
     "T_eve": eve.TEMPMED, "PM_eve": eve.PM2_5, "regime_eve": int(today.cal_group), "T_day": today.TEMPMED, "PM_day": today.PM2_5, "regime_day": int(today.group),
     "cov90": inside(w90).mean(), "skill": 1 - w90.WIS_hybrid.mean() / w90.WIS_weekly.mean(), "observed": today.y, "event": int(today.event),
     "cov_regime": {str(g): inside(w365)[w365.group == g].mean() for g in (1, 2, 3, 0)}, "n_regime": {str(g): int((w365.group == g).sum()) for g in (1, 2, 3, 0)}}
json.dump(k, open(f"{R}/dashboard_kpis.json", "w"), indent=1, default=float)
NAME = {0: "No extreme", 1: "Cold day", 2: f"{PM25} episode", 3: "Hot day"}; COL = {1: NAVY, 2: ORANGE, 3: CLAY, 0: NEUT}

fig = plt.figure(figsize=(6.9, 5.3))
gs = fig.add_gridspec(3, 4, height_ratios=[0.62, 2.0, 1.5], hspace=0.34, wspace=0.55, left=0.07, right=0.985, top=0.945, bottom=0.075)
fig.text(0.07, 0.982, "Respiratory admissions, São Paulo (SIH/SUS, ICD-10 J00–J99)", fontsize=8.0, fontweight="bold", va="center", color=TXT)
fig.text(0.985, 0.982, f"Forecast for {ASOF:%a %d %b %Y}, data to {EVE:%d %b %Y}", fontsize=7.0, va="center", ha="right", color=TXT2)


def tile(ax, label, value, sub, accent=BLUE, status=None):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.0, 0.02), 1.0, 0.96, boxstyle="round,pad=0,rounding_size=0.06", fc="#F3F6F9", ec="none"))
    ax.add_patch(FancyBboxPatch((0.0, 0.02), 0.035, 0.96, boxstyle="square,pad=0", fc=accent, ec="none"))
    ax.text(0.10, 0.80, label, fontsize=6.4, color=TXT2, va="center")
    ax.text(0.10, 0.47, value, fontsize=11.5, fontweight="bold", color=TXT, va="center")
    ax.text(0.10, 0.16, sub, fontsize=6.0, color=TXT2, va="center")
    if status: ax.text(0.95, 0.47, status, fontsize=6.6, color=TXT, va="center", ha="right", fontweight="bold")


g5 = gs[0, :].subgridspec(1, 5, wspace=0.12)
tile(fig.add_subplot(g5[0]), "Expected admissions", f"{k['yhat']:.0f}", f"90% interval {k['L90']:.0f}–{k['U90']:.0f}")
tile(fig.add_subplot(g5[1]), "P(high-demand day)", f"{100 * k['p']:.0f}%", f"threshold {k['tau']:.0f} admissions", accent=CLAY, status="▲ Alert" if k["p"] >= 0.5 else ("Watch" if k["p"] >= 0.3 else "No alert"))
tile(fig.add_subplot(g5[2]), f"Exposure on {EVE:%d %b}", NAME[k["regime_eve"]], f"{k['T_eve']:.1f} °C, {PM25} {k['PM_eve']:.1f} {UG}", accent=COL[k["regime_eve"]])
tile(fig.add_subplot(g5[3]), "Coverage, last 90 days", f"{100 * k['cov90']:.0f}%", "of 90% intervals", accent=GREEN)
tile(fig.add_subplot(g5[4]), "Gain vs persistence", f"{100 * k['skill']:.0f}%", "lower WIS, last 90 days", accent=GREEN)
# A, history and forecast
a = fig.add_subplot(gs[1, :3])
a.fill_between(hist.index, hist.L90, hist.U90, color=BLUE, alpha=0.15, lw=0); a.fill_between(hist.index, hist.L50, hist.U50, color=BLUE, alpha=0.32, lw=0)
a.plot(hist.index, hist.yhat, color=BLUE, lw=0.9); a.scatter(hist.index, hist.y, s=5, color=TXT, lw=0, zorder=3)
a.plot(hist.index, hist.tau, color=TXT2, lw=0.9, ls=(0, (5, 3)), drawstyle="steps-mid")
a.text(hist.index[3], hist.tau.iloc[3] + 4, "high-demand threshold (trailing 90th percentile)", fontsize=6.2, color=TXT2, va="bottom")
s = hist[hist.signal == 1]; a.scatter(s.index, s.y + 8, marker="v", s=14, color=CLAY, lw=0)
a.errorbar([ASOF], [k["yhat"]], yerr=[[k["yhat"] - k["L90"]], [k["U90"] - k["yhat"]]], fmt="none", ecolor=BLUE, elinewidth=1.2, alpha=0.6)
a.errorbar([ASOF], [k["yhat"]], yerr=[[k["yhat"] - k["L50"]], [k["U50"] - k["yhat"]]], fmt="o", ms=5, color=BLUE, elinewidth=3.2, mec="white", mew=0.8, zorder=5)
top = max(300, hist.U90.max() + 45)
a.annotate(f"forecast {k['yhat']:.0f}\n[{k['L90']:.0f}–{k['U90']:.0f}]", xy=(ASOF, k["U90"]), xytext=(ASOF - pd.Timedelta(days=21), top - 34), fontsize=6.3, color=TXT, ha="center", arrowprops=dict(arrowstyle="-", color=TXT2, lw=0.6))
a.set_xlim(H0 - pd.Timedelta(days=1), ASOF + pd.Timedelta(days=4)); a.set_ylim(20, top); a.set_ylabel("Admissions/day")
a.xaxis.set_major_locator(mdates.MonthLocator()); a.xaxis.set_major_formatter(mdates.DateFormatter("%b")); panel_label(a, "A", x=-0.075, y=1.0)
a.text(0.01, 0.98, "Observed (dots), forecast with 50% and 90% intervals, signals (▼)", transform=a.transAxes, fontsize=6.2, color=TXT2, va="top")
# D, drivers
b = fig.add_subplot(gs[1, 3]); nm = {"TEMPMED": "Temperature", "PM2_5": PM25, "NO2": NO2, "CO": "CO", "PRECIPIT": "Precipitation", "O3": O3, "PM10": PM10}
t = shap.sort_values("mean_abs_shap", ascending=False).head(6).iloc[::-1]
b.barh([nm.get(v, v) for v in t.Variavel], t.mean_abs_shap, height=0.55, color=BLUE)
for i, v in enumerate(t.mean_abs_shap): b.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=6.0, color=TXT2)
b.set_xlim(0, 1.95); b.set_xlabel("Mean |SHAP|, residual layer", fontsize=6.6); b.grid(axis="y", visible=False); b.tick_params(axis="y", labelsize=6.6, length=0); panel_label(b, "D", x=-0.55, y=1.0)
# B, probabilities
c = fig.add_subplot(gs[2, :2])
c.bar(hist.index, hist.p_hybrid, width=0.85, color=BLUE, alpha=0.85, lw=0); c.bar([ASOF], [k["p"]], width=0.85, color=CLAY, lw=0)
e = hist[hist.event == 1]; c.scatter(e.index, np.full(len(e), 1.04), marker="|", s=16, color=TXT, lw=0.8)
for lv in (0.3, 0.5): c.axhline(lv, color=TXT2, lw=0.8, ls=(0, (5, 3)))
c.text(H0, 0.52, "alert level 0.5", fontsize=6.0, color=TXT2, va="bottom"); c.text(H0, 0.32, "watch level 0.3", fontsize=6.0, color=TXT2, va="bottom")
c.set_ylim(0, 1.1); c.set_yticks([0, 0.5, 1]); c.set_ylabel("P(high demand)"); c.set_xlim(H0 - pd.Timedelta(days=1), ASOF + pd.Timedelta(days=4))
c.xaxis.set_major_locator(mdates.MonthLocator()); c.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
c.text(1.0, 1.06, "| observed high-demand day", transform=c.transAxes, fontsize=6.0, color=TXT2, ha="right", va="bottom"); panel_label(c, "B", x=-0.13, y=1.0)
# C, exposures up to the eve
sg = gs[2, 2].subgridspec(2, 1, hspace=0.42); c1 = fig.add_subplot(sg[0]); c2 = fig.add_subplot(sg[1], sharex=c1)
for ax, col, cl, th, yl, tt, yt in [(c1, "TEMPMED", NAVY, TH["T_lo"], "°C", f"Temperature, cold ≤ {TH['T_lo']:.1f} °C", [15, 20, 25]), (c2, "PM2_5", ORANGE, TH["PM_hi"], UG, f"{PM25}, episode ≥ {TH['PM_hi']:.1f} {UG}", [10, 20, 30])]:
    ax.plot(hist.index, hist[col], color=cl, lw=0.9); ax.axhline(th, color=TXT2, lw=0.8, ls=(0, (5, 3))); ax.scatter([EVE], [eve[col]], s=12, color=cl, zorder=4, edgecolor="white", linewidth=0.6)
    ax.set_ylabel(yl, fontsize=6.4); ax.tick_params(labelsize=6.0); ax.text(0.0, 1.03, tt, transform=ax.transAxes, fontsize=5.9, color=TXT2, va="bottom"); ax.set_yticks(yt)
plt.setp(c1.get_xticklabels(), visible=False); c2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 4])); c2.xaxis.set_major_formatter(mdates.DateFormatter("%b")); panel_label(c1, "C", x=-0.33, y=1.18)
# E, coverage audit by exposure
f = fig.add_subplot(gs[2, 3]); od = [1, 2, 3, 0]
f.axvline(0.90, color=TXT2, lw=0.9, ls=(0, (5, 3)), zorder=1)
f.scatter([k["cov_regime"][str(g)] for g in od], range(4)[::-1], s=22, color=[COL[g] for g in od], edgecolor="white", linewidth=0.7, zorder=3)
for i, g in enumerate(od): f.text(1.01, 3 - i, f"n={k['n_regime'][str(g)]}", fontsize=5.8, color=TXT2, va="center")
f.set_yticks(range(4)[::-1]); f.set_yticklabels(["Cold", PM25, "Hot", "Other"], fontsize=6.4); f.set_xlim(0.6, 1.0); f.set_ylim(-0.5, 3.5); f.set_xticks([0.6, 0.8, 1.0])
f.set_xlabel("90% coverage, last 365 d", fontsize=6.6); f.grid(axis="y", visible=False); f.tick_params(axis="x", labelsize=6.0); f.tick_params(axis="y", length=0); panel_label(f, "E", x=-0.45, y=1.0)
save(fig, "fig7_dashboard"); print(json.dumps(k, default=float))
