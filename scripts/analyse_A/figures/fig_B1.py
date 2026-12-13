import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

ANNEES, REFERENCE = [2002, 2007, 2012, 2017, 2022], 2017

S.setup()
m = lire_table("analyse_A_cellules.csv")
m = m[(m.comparaison == "A") & (m.type == "pres") & (m.cohorte == 2022)]
pretendances = lire_table("analyse_A_cohortes.csv")
pretendances = pretendances[(pretendances.type == "pres") & (pretendances.cohorte == 2022)].set_index("resultat").pretendances
lo, hi = min(m.ic_bas.min(), 0) - 0.12, max(m.ic_haut.max(), 0) + 0.12

fig, axes = plt.subplots(2, 3, figsize=(S.WIDTH, 4.9 * S.K))
fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.07, hspace=0.62, wspace=0.12)
for k, (ax, (o, nom)) in enumerate(zip(axes.flat, S.OUTCOMES)):
    for a, r in m[m.resultat == o].set_index("election").iterrows():
        ax.plot([ANNEES.index(a)] * 2, [r.ic_bas, r.ic_haut], color=S.BLUE, lw=S.LW, solid_capstyle="butt", zorder=2)
        ax.plot(ANNEES.index(a), r.att, "o", ms=S.MS, color=S.BLUE, mew=S.LW, zorder=3)
    ax.plot(ANNEES.index(REFERENCE), 0, "o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW, zorder=4)
    ax.axhline(0, color=S.ZERO, lw=0.8, zorder=1)
    ax.axvline(ANNEES.index(REFERENCE) + 0.5, color=S.ZERO, lw=0.8, ls=S.DOTTED, zorder=1)
    S.title(ax, nom, "Pre-trend p < 0.001" if pretendances[o] < 0.001 else f"Pre-trend p = {pretendances[o]:.3f}")
    S.clean(ax)
    ax.set_xticks(range(len(ANNEES)), [str(a) for a in ANNEES])
    ax.set_xlim(-0.55, len(ANNEES) - 0.45)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    if k % 3 == 0:
        ax.set_ylabel("Effect (percentage points)", fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)
    else:
        ax.tick_params(labelleft=False)

legende = axes.flat[-1]
legende.axis("off")
poignees = [Patch(facecolor=S.BLUE, edgecolor="none"), Line2D([], [], ls="none", marker="o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW),
            Line2D([], [], color=S.INK2, lw=S.LW), Line2D([], [], color=S.ZERO, lw=0.8, ls=S.DOTTED)]
legende.legend(poignees, [f"2022 cohort ({int(m.traitees.iloc[0])} communes)\nvs. comparison A controls", "Reference: 2017, last election\nbefore the closures",
                          "Line: 95% confidence interval", "Dotted line: closures occur\nbetween 2017 and 2022"],
               loc="center left", frameon=False, fontsize=S.FS_LEGEND, handlelength=2.0, handleheight=0.9, labelspacing=1.1, borderaxespad=0)
S.save(fig, "Figure_B1.png")
