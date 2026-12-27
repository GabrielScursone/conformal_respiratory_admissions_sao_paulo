"""Figures 2 to 6, from results/archived. Run after uncertainty_analysis.py."""
import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
setup()
R = os.path.join(ROOT, "results", "archived")
d = pd.read_csv(f"{R}/daily_outputs.csv", parse_dates=["date"])
S = json.load(open(f"{R}/summary.json"))
sch = pd.DataFrame(json.load(open(f"{R}/schemes.json")))
REG = {1: ("Cold day", NAVY), 2: (f"{PM25} episode", ORANGE), 3: ("Hot day", CLAY)}

# ---------------------------------------------------------------- Figure 2: errors before and after scaling
dec = pd.DataFrame(json.load(open(f"{R}/error_deciles.json")))
fig, ax = plt.subplots(2, 2, figsize=(6.9, 4.3), sharex="col", sharey="row")
for c, (var, thr, lab, xl) in enumerate([("TEMPMED", S["thresholds"]["T_lo"], "cold", "Daily mean temperature, decile median (°C)"),
                                         ("PM2_5", S["thresholds"]["PM_hi"], "episode", f"Daily {PM25}, decile median ({UG})")]):
    s = dec[dec.variable == var]
    for r_, (v, ci, yl, ref) in enumerate([("MAE", "ci", "Mean absolute error\n(admissions/day)", d.eval("abs(y - yhat)").mean()),
                                           ("scaled", "ci_scaled", "Error divided by\nrecent error level", (d.eval("abs(y - yhat)") / d.scale).mean())]):
        a = ax[r_, c]
        lo, hi = s[v] - s[ci].str[0], s[ci].str[1] - s[v]
        a.errorbar(s.x_mid, s[v], yerr=[lo, hi], fmt="o-", ms=4.2, lw=0.8, color=BLUE, elinewidth=0.9, mec="white", mew=0.7, zorder=3)
        a.axhline(ref, color=TXT2, lw=0.9, ls=(0, (5, 3)), zorder=1)
        a.axvline(thr, color=NEUT, lw=0.8, ls=(0, (2, 2)))
        if c == 0: a.set_ylabel(yl)
        panel_label(a, "(" + "abcd"[2 * r_ + c] + ")", x=-0.17 if c == 0 else -0.05, y=1.02)
    ax[0, c].set_ylim(10, 29); ax[1, c].set_ylim(0.6, 1.6)
    ax[0, c].text(thr, 28.7, f" {lab} threshold " if var == "TEMPMED" else f" {lab} threshold ", fontsize=6.4, color=TXT2, va="top", ha="left" if var == "TEMPMED" else "right")
    ax[1, c].set_xlabel(xl)
ax[0, 0].text(ax[0, 0].get_xlim()[1], d.eval("abs(y - yhat)").mean() + 0.25, "all days", fontsize=6.4, color=TXT2, ha="right", va="bottom")
fig.tight_layout(w_pad=1.2, h_pad=0.8); save(fig, "fig2_error_by_exposure")

# ---------------------------------------------------------------- Figure 3: forecasts, intervals and signals by year
fig = plt.figure(figsize=(6.9, 5.7))
gs = fig.add_gridspec(8, 1, height_ratios=[5, 0.45] * 4, hspace=0.32)
for k, yr in enumerate(range(2019, 2023)):
    a = fig.add_subplot(gs[2 * k]); b = fig.add_subplot(gs[2 * k + 1], sharex=a)
    s = d[d.date.dt.year == yr]
    a.fill_between(s.date, s.L90, s.U90, color=BLUE, alpha=0.15, lw=0)
    a.fill_between(s.date, s.L50, s.U50, color=BLUE, alpha=0.32, lw=0)
    a.plot(s.date, s.yhat, color=BLUE, lw=0.9)
    a.scatter(s.date, s.y, s=3.2, color=TXT, lw=0, zorder=3)
    g = s[s.signal == 1]
    a.scatter(g.date, g.y + 9, marker="v", s=16, color=CLAY, lw=0, zorder=4)
    a.set_ylim(0, 330); a.set_yticks([0, 100, 200, 300]); a.set_ylabel("Admissions/day")
    a.text(0.005, 0.97, str(yr), transform=a.transAxes, fontsize=8, fontweight="bold", va="top")
    a.set_xlim(pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31"))
    plt.setp(a.get_xticklabels(), visible=False); a.tick_params(axis="x", length=0)
    for q, (lab, col) in REG.items():
        sx = s[s.group == q]
        b.bar(sx.date, np.ones(len(sx)), width=1.0, color=col, lw=0)
    b.set_ylim(0, 1); b.set_yticks([]); b.grid(False); b.spines["left"].set_visible(False)
    b.xaxis.set_major_locator(mdates.MonthLocator()); b.xaxis.set_major_formatter(mdates.DateFormatter("%b")); b.tick_params(axis="x", labelsize=6.5, pad=1.5)
h = [Line2D([], [], marker="o", ls="", ms=2.6, color=TXT, label="Observed"), Line2D([], [], color=BLUE, lw=1.0, label="Hybrid forecast"),
     Patch(color=BLUE, alpha=0.32, lw=0, label="50% interval"), Patch(color=BLUE, alpha=0.15, lw=0, label="90% interval"),
     Line2D([], [], marker="v", ls="", ms=4, color=CLAY, label="Signal (above 95% bound)")] + [Patch(color=c, lw=0, label=l) for l, c in REG.values()]
fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.945), columnspacing=1.2, handlelength=1.6)
save(fig, "fig3_timeseries_intervals")

# ---------------------------------------------------------------- Figure 4: trailing 90-day coverage
rc = pd.read_csv(f"{R}/trailing_coverage_90d.csv", parse_dates=[0], index_col=0)
fig, a = plt.subplots(figsize=(6.9, 2.7))
for m, c, lw in [("Static split", NEUT, 0.9), ("Rolling window", ORANGE, 1.1), ("ES-ACI", GREEN, 1.1), ("Scaled window", BLUE, 1.6)]:
    a.plot(rc.index, rc[m], color=c, lw=lw, label=m)
a.axhline(0.90, color=TXT2, lw=0.9, ls=(0, (5, 3)))
a.text(1.005, 0.90, "nominal\n0.90", transform=a.get_yaxis_transform(), fontsize=6.5, color=TXT2, va="center", ha="left", clip_on=False)
a.axvline(pd.Timestamp("2020-03-01"), color=NEUT, lw=0.8, ls=(0, (2, 2)))
a.text(pd.Timestamp("2020-02-22"), 0.43, "COVID-19 onset\n(March 2020)", fontsize=6.5, color=TXT2, va="bottom", ha="right")
a.set_ylim(0.40, 1.02); a.set_ylabel("Coverage of 90% intervals\n(trailing 90 days)")
a.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); a.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
a.set_xlim(pd.Timestamp("2019-03-15"), pd.Timestamp("2023-01-10"))
a.legend(loc="lower center", ncol=4, handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(); save(fig, "fig4_trailing_coverage")

# ---------------------------------------------------------------- Figure 5: coverage by exposure stratum, one panel per scheme
u = sch[sch.level == 0.9].set_index("scheme")
strata = ["All days", "Cold days", "PM2.5 episodes", "NO2 episodes", "Hot days", "Other days"]
lab = {"PM2.5 episodes": f"{PM25} episodes", "NO2 episodes": f"{NO2} episodes"}
order = ["Static split", "Rolling window", "ACI", "DtACI", "Quantile tracking", "Mondrian", "ES-ACI", "Scaled window"]
fig, axs = plt.subplots(2, 4, figsize=(6.9, 4.5), sharey=True)
yp = np.arange(len(strata))[::-1]
for a, m in zip(axs.flat, order):
    cv = np.array([u.loc[m, "coverage"] if s == "All days" else u.loc[m, f"cov_{s}"] for s in strata])
    ci = np.array([u.loc[m, f"ci_{s}"] for s in strata])
    off = np.abs(cv - 0.9) > 0.05
    a.axvline(0.90, color=TXT2, lw=0.9, ls=(0, (5, 3)), zorder=1)
    a.axvspan(0.85, 0.95, color="#EEF2F6", lw=0, zorder=0)
    for y_, c_, i_, o_ in zip(yp, cv, ci, off):
        col = CLAY if o_ else BLUE
        a.plot(i_, [y_, y_], color=col, lw=1.0, zorder=2)
        a.plot(c_, y_, "o" if not o_ else "D", ms=4.4, color=col, mec="white", mew=0.7, zorder=3)
    a.set_xlim(0.63, 1.0); a.set_xticks([0.7, 0.8, 0.9, 1.0]); a.grid(False)
    a.set_title(m, fontsize=8, fontweight="bold", loc="left", pad=11)
    a.text(0, 1.015, f"width {u.loc[m, 'width']:.1f}, IS {u.loc[m, 'IS']:.1f}", transform=a.transAxes, fontsize=6.6, color=TXT2, va="bottom")
    a.set_yticks(yp); a.set_yticklabels([lab.get(s, s) for s in strata]); a.tick_params(axis="y", length=0)
fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, lw=1, ms=4.4, mec="white", label="within 5 points of 0.90"),
                  Line2D([], [], marker="D", color=CLAY, lw=1, ms=4.4, mec="white", label="more than 5 points away"),
                  Line2D([], [], color=TXT2, lw=0.9, ls=(0, (5, 3)), label="nominal level")], loc="upper center", ncol=3, bbox_to_anchor=(0.55, 1.0), handlelength=1.8, columnspacing=1.8)
fig.supxlabel("Empirical coverage of nominal 90% intervals (bars, 95% block-bootstrap interval)", fontsize=8, y=0.015, color=TXT)
fig.tight_layout(w_pad=0.6, h_pad=1.0, rect=(0, 0, 1, 0.955)); save(fig, "fig5_conditional_coverage")

# ---------------------------------------------------------------- Figure 6: reliability (CORP) and ROC
rel = pd.read_csv(f"{R}/reliability_corp.csv"); al = pd.DataFrame(json.load(open(f"{R}/alerts.json"))).set_index("forecast")
fig, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.1))
s = rel[rel.forecast == "hybrid"]
a.fill_between(s.p, s.band_lo, s.band_hi, color=BLUE, alpha=0.14, lw=0, label="90% band if calibrated (hybrid)")
a.plot([0, 1], [0, 1], color=TXT2, lw=0.9, ls=(0, (5, 3)))
for k, c, l, lw in [("weekly", NEUT, "Weekly persistence", 1.0), ("elasticnet", ORANGE, "ElasticNet core", 1.1), ("hybrid", BLUE, "Hybrid", 1.5)]:
    s = rel[rel.forecast == k]; a.plot(s.p, s.recalibrated, color=c, lw=lw, label=f"{l} (MCB {al.loc[k, 'MCB']:.3f})")
a.set_xlim(0, 1); a.set_ylim(0, 1.01); a.set_xlabel("Forecast probability of a high-demand day"); a.set_ylabel("Observed frequency\n(isotonic recalibration)")
a.legend(loc="upper left", handlelength=1.6)
for k, c, l, lw in [("seasonal", NEUT_L, "Seasonal reference", 1.0), ("weekly", NEUT, "Weekly persistence", 1.0), ("elasticnet", ORANGE, "ElasticNet core", 1.1), ("hybrid", BLUE, "Hybrid", 1.5)]:
    q = pd.read_csv(f"{R}/roc_{k}.csv"); b.plot(q.fpr, q.tpr, color=c, lw=lw, label=f"{l} (AUC {al.loc[k, 'AUC']:.2f})")
b.plot([0, 1], [0, 1], color=TXT2, lw=0.9, ls=(0, (5, 3)))
b.set_xlim(0, 1); b.set_ylim(0, 1.01); b.set_xlabel("False positive rate"); b.set_ylabel("True positive rate")
hh, ll = b.get_legend_handles_labels(); b.legend(hh[::-1], ll[::-1], loc="lower right", handlelength=1.6)
panel_label(a, "(a)", x=-0.2, y=1.0); panel_label(b, "(b)", x=-0.17, y=1.0)
fig.tight_layout(w_pad=2.0); save(fig, "fig6_alert_verification")
print("figures 2 to 6 ok")
