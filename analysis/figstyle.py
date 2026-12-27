"""House style of the figures. Colours pass the colour-vision checks (blue, orange, green on white)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, GREEN, CLAY, NAVY = "#2b6cb0", "#d97a1e", "#17a07a", "#B64444", "#1f4e79"
NEUT, NEUT_L, GRID = "#8C8C8C", "#C8C8C8", "#E6E6E6"
TXT, TXT2 = "#191919", "#5a5a5a"
PM25, PM10, NO2, O3, SO2 = r"PM$_{2.5}$", r"PM$_{10}$", r"NO$_{2}$", r"O$_{3}$", r"SO$_{2}$"
UG = "µg/m³"


def setup():
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": NEUT_L,
        "axes.linewidth": 0.6, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round"})


def save(fig, name, out=os.path.join(ROOT, "figures")):
    fig.savefig(f"{out}/{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    fig.savefig(f"{out}/{name}.pdf", bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)


def panel_label(ax, s, x=-0.08, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", color=TXT, va="bottom", ha="left")
