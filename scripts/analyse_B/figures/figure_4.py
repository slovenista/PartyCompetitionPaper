import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

S.setup()
b = lire_table("analyse_B.csv")
b = b[b.spec.isin(["proximité", "proximité : pré-tendance"])]
lim_bas = -b.ic_haut.max() - 0.06
lim_haut = -b.ic_bas.min() + 0.06

fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 4.3 * S.K))
fig.subplots_adjust(left=0.115, right=0.985, top=0.94, bottom=0.30, wspace=0.08)
for ax, (typ, titre) in zip(axes, S.TYPES):
    for i, (o, _) in enumerate(S.OUTCOMES):
        a = b[(b.type == typ) & (b.resultat == o) & (b.spec == "proximité")].iloc[0]
        p = b[(b.type == typ) & (b.resultat == o) & (b.spec == "proximité : pré-tendance")].iloc[0]
        S.ci_h(ax, -i + 0.17, -a.att, -a.ic_haut, -a.ic_bas, S.BLUE, "o")
        S.ci_h(ax, -i - 0.17, -p.att, -p.ic_haut, -p.ic_bas, S.GREY, "s", hollow=True)
    ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
    S.title(ax, titre, x0=0, y=0.98)
    S.clean(ax, grid="x")
    ax.set_xlim(lim_bas, lim_haut)
    ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    ax.set_yticks([-i for i in range(len(S.OUTCOMES))], [lab for _, lab in S.OUTCOMES] if ax is axes[0] else [])
axes[0].tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)

xc = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
fig.text(xc, 0.205, "Effect of losing one unit of proximity (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], color=S.BLUE, lw=1.3, marker="o", ms=5.6, mfc=S.BLUE, mec=S.BLUE, mew=1.3),
            Line2D([], [], color=S.GREY, lw=1.3, marker="s", ms=5.2, mfc="white", mec=S.GREY, mew=1.3),
            Line2D([], [], color=S.INK2, lw=1.3)]
fig.legend(poignees, ["Association: change in the outcome over the same period as the change in access",
                      "Pre-trend: change in the outcome over the previous period",
                      "Line: 95% confidence interval"],
           loc="upper center", bbox_to_anchor=(xc, 0.165), ncols=1, frameon=False, fontsize=S.FS_LEGEND,
           handlelength=2.2, labelspacing=0.55, borderaxespad=0)
S.save(fig, "figure_4.png")
