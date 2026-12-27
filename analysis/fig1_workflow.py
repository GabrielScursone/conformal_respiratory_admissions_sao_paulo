"""Figure 1: study workflow."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
setup()
fig = plt.figure(figsize=(6.9, 3.15)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis("off")


def box(x, y, title, lines, ec=BLUE, fc="#F3F7FB", w=30.4, h=20.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + 1.0, y + h - 1.0, title, fontsize=7.6, fontweight="bold", color=TXT, va="top")
    for k, t in enumerate(lines):
        ax.text(x + 1.0, y + h - 4.7 - 2.62 * k, t, fontsize=6.6, color=TXT, va="top")


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color=TXT2, shrinkA=0, shrinkB=0))


T, B = 25.6, 0.7
box(0.6, T, "1  Daily data, São Paulo, 2017–2022", ["Respiratory admissions (SIH/SUS,", "ICD-10 Chapter X, J00–J99)", f"Six pollutants (CETESB), {PM10},", f"{PM25}, {O3}, {NO2}, {SO2} and CO", "Six meteorological variables (INMET)"])
box(34.8, T, "2  Hybrid point forecaster", ["ElasticNet on lags, rolling statistics and", "calendar terms", "CatBoost on environmental features", "Walk-forward, 30 bimonthly folds,", "one day ahead, 2018–2022", "Ex-ante replication, exposures of day t − 1"])
box(69, T, "3  Out-of-sample residuals", ["r(t) = y(t) − ŷ(t), known after day t", "2018, burn-in for calibration", "2019–2022, evaluation (1,461 days)", f"Exposure regimes from temperature", f"and {PM25}, thresholds fixed from", "2017–2018 percentiles"])
box(0.6, B, "4  Online calibration at day t", ["Uses only days before t", "Pooled schemes (static split, rolling", "window, ACI, DtACI, quantile tracking)", "Exposure-stratified schemes (Mondrian", "and ES-ACI)", "Error-scaled scheme (scaled window)"], ec=ORANGE, fc="#FDF6EE")
box(34.8, B, "5  Decision-oriented outputs", ["Prediction intervals, 50% to 95%", "Predictive distribution", "Probability of a high-demand day, above", "the trailing 365-day 90th percentile", "Surveillance signals, above the upper", "95% bound"], ec=GREEN, fc="#F0F8F5")
box(69, B, "6  Evaluation, 2019–2022", ["Coverage by year and by exposure", f"(cold, hot, {PM25} and {NO2} episodes)", "Paired comparisons between schemes", "Width, interval score and WIS", "Brier score, AUC and reliability", "Moving-block bootstrap, 14-day blocks"], ec=NEUT, fc="#F7F7F7")
arrow(31.4, 36, 34.4, 36); arrow(65.6, 36, 68.6, 36); arrow(31.4, 11, 34.4, 11); arrow(65.6, 11, 68.6, 11)
ax.plot([84, 84, 16], [25.3, 23.35, 23.35], color=TXT2, lw=0.9, solid_capstyle="butt"); arrow(16, 23.35, 16, 21.4)
save(fig, "fig1_workflow")
print("figure 1 ok")
