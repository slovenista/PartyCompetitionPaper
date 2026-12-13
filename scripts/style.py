import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory, offset_copy

from common import FIGURES

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#a7a39a"
GREY_LIGHT, GREY_DARK = "#c9c6bd", "#7f7b72"
BAND = "#f1f0ec"
ZERO, GRID = "#9a9a9a", "#e6e6e6"
INK, INK2 = "#000000", "#333333"

MARKER = {"pres": "o", "euro": "s"}
MS, MS_SQ, LW = 4.6, 4.3, 1.1
DOTTED = (0, (1, 2.2))
MINUS = "−"

WIDTH = 494.5 / 72.27
K = WIDTH / 7.2
FS_TICK, FS_LEGEND, FS_SUB, FS_LABEL, FS_TITLE = 8, 8, 8, 8.5, 9

OUTCOMES = [("radical_left_exp", "Radical left"), ("left_exp", "Left"), ("rn_exp", "FN/RN"), ("far_right_exp", "Far right"), ("abst", "Abstention")]
TYPES = [("pres", "Presidential"), ("euro", "European")]


def setup():
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": FS_TICK,
        "text.color": INK, "axes.labelcolor": INK2, "axes.unicode_minus": True,
        "axes.linewidth": 0.6, "axes.edgecolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out", "ytick.direction": "out",
        "legend.frameon": False, "legend.fontsize": FS_LEGEND,
        "savefig.dpi": 300,
    })


def signe(v, _=None):
    if abs(v) < 1e-9:
        return "0"
    return ("+" if v > 0 else MINUS) + f"{abs(v):g}"


def clean(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for nom, s in ax.spines.items():
        s.set_visible(nom == "bottom")
        s.set_linewidth(0.6)
        s.set_color(INK2)
    ax.tick_params(axis="x", length=2.5, width=0.6, color=INK2, labelsize=FS_TICK, labelcolor=INK, pad=3)
    ax.tick_params(axis="y", length=0, labelsize=FS_TICK, labelcolor=INK, pad=4)


def title(ax, text, sub=None, x0=None, y=1.0):
    if x0 is None:
        tr, x, ha = ax.transAxes, 0, "left"
    else:
        tr, x, ha = blended_transform_factory(ax.transData, ax.transAxes), x0, "center"
    up = lambda pts: offset_copy(tr, fig=ax.figure, y=pts, units="points")
    if sub:
        ax.text(x, y, text, transform=up(13.5), ha=ha, va="bottom", fontsize=FS_TITLE, fontweight="bold", color=INK)
        ax.text(x, y, sub, transform=up(3.5), ha=ha, va="bottom", fontsize=FS_SUB, color=INK2)
    else:
        ax.text(x, y, text, transform=up(3.5), ha=ha, va="bottom", fontsize=FS_TITLE, fontweight="bold", color=INK)


def ci_h(ax, y, est, lo, hi, color, marker="o", hollow=False, ms=None):
    ax.plot([lo, hi], [y, y], color=color, lw=LW, solid_capstyle="butt", zorder=2)
    ax.plot(est, y, marker=marker, ms=ms or (MS_SQ if marker == "s" else MS), color=color, mec=color,
            mfc="white" if hollow else color, mew=LW, ls="none", zorder=3)


def save(fig, nom):
    fig.savefig(FIGURES / nom, dpi=300, facecolor="white")
    plt.close(fig)
