"""One look for all figures: ours green, the paper orange, a third series blue."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OURS, PAPER, THIRD, INK, MUTED, GRID, BACK = "#0f8a66", "#cb4a04", "#1b6fb3", "#10211d", "#4d5f59", "#e4e0d2", "#fffdf7"
plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 10.5, "figure.facecolor": BACK, "axes.facecolor": BACK, "savefig.facecolor": BACK,
                     "axes.edgecolor": "#b9b6a6", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "lines.linewidth": 2, "lines.solid_capstyle": "round", "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0})


def head(fig, title, sub, y=.975, dy=.055, x=.03):
    fig.text(x, y, title, fontsize=16, fontweight="bold", va="top")
    fig.text(x, y - dy, sub, fontsize=10.5, color=MUTED, va="top")


def dot(ax, x, y, c=PAPER, s=52, **k):
    return ax.scatter(x, y, s=s, c=c, edgecolors=BACK, linewidths=1.6, zorder=5, clip_on=False, **k)
