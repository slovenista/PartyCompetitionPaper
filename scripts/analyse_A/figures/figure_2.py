import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

LIGNES = [("left_exp", "Left"), ("rn_exp", "FN/RN")]
COLONNES = [("pres", "presidential elections"), ("euro", "European elections")]
TIRETS = (0, (3.2, 2))


def decimales(v):
    if abs(v) < 0.005:
        return "0.00"
    return ("+" if v > 0 else S.MINUS) + f"{abs(v):.2f}"


S.setup()
ev = lire_table("analyse_A_evenement.csv")
panneaux = {}
for typ, _ in COLONNES:
    for o, _ in LIGNES:
        x = ev[(ev.type == typ) & (ev.resultat == o)].set_index("e").sort_index()
        pente, constante = np.polyfit([-3.0, -2.0, -1.0], [x.att[-3], x.att[-2], 0.0], 1)
        panneaux[(typ, o)] = (x, pente, constante)
lo = min(x.ic_bas.min() for x, _, _ in panneaux.values())
hi = max(x.ic_haut.max() for x, _, _ in panneaux.values())

fig, axes = plt.subplots(2, 2, figsize=(S.WIDTH, 6.1 * S.K))
fig.subplots_adjust(left=0.09, right=0.985, top=0.9, bottom=0.19, hspace=0.55, wspace=0.14)
for i, (o, nom) in enumerate(LIGNES):
    for j, (typ, election) in enumerate(COLONNES):
        ax = axes[i, j]
        x, pente, constante = panneaux[(typ, o)]
        ax.vlines(x.index, x.ic_bas, x.ic_haut, color=S.BLUE, lw=S.LW, zorder=2)
        ax.plot(x.index, x.att, "o", ms=S.MS, color=S.BLUE, zorder=4)
        ax.plot(np.array([-3, 0]), constante + pente * np.array([-3, 0]), color=S.ORANGE, lw=1.5, ls=TIRETS, zorder=3)
        ax.plot(-1, 0, "o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW, zorder=5)
        ax.axhline(0, color=S.ZERO, lw=0.8, zorder=1)
        ax.axvline(-0.5, color=S.ZERO, lw=0.8, ls=S.DOTTED, zorder=1)
        ax.text(0, 1.145, f"{nom}, {election}", transform=ax.transAxes, ha="left", va="bottom", fontsize=S.FS_TITLE, fontweight="bold", color=S.INK)
        ax.text(0, 1.045, f"Pre-closure slope extended to t = 0: {decimales(constante)} (observed: {decimales(x.att[0])})",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=S.FS_SUB, color=S.INK2)
        S.clean(ax)
        ax.set_xlim(-3.55, 2.55)
        ax.set_xticks(range(-3, 3), [S.signe(e) for e in range(-3, 3)])
        ax.set_ylim(lo - 0.12, hi + 0.12)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
        if j == 0:
            ax.set_ylabel("Effect (percentage points)", fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)
        else:
            ax.tick_params(labelleft=False)

xc = (axes[0, 0].get_position().x0 + axes[0, 1].get_position().x1) / 2
fig.text(xc, 0.118, f"Elections since the closure ({S.MINUS}1 = reference)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], ls="none", marker="o", ms=S.MS, color=S.BLUE), Line2D([], [], color=S.BLUE, lw=S.LW),
            Line2D([], [], ls="none", marker="o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW), Line2D([], [], color=S.ORANGE, lw=1.5, ls=TIRETS)]
fig.legend(poignees, ["Estimate: effect relative to the reference election", "Line: 95% confidence interval",
                      "Reference: last election before the closure", "Pre-closure slope, extended to t = 0"],
           loc="upper center", bbox_to_anchor=(xc, 0.083), ncols=2, frameon=False, fontsize=S.FS_LEGEND,
           handlelength=2.4, columnspacing=2.6, labelspacing=0.55, borderaxespad=0)
S.save(fig, "figure_2.png")
