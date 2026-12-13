import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

SPEC = "voisines, nombre de généralistes inchangé"

S.setup()
b = lire_table("analyse_B.csv")
b = b[b.spec.isin([SPEC, SPEC + " : pré-tendance"])]
b["est"] = -b.att
b["bas"] = -b.att - 1.96 * b.se
b["haut"] = -b.att + 1.96 * b.se
lim = max(abs(b.bas.min()), abs(b.haut.max())) + 0.06

fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 4.3 * S.K))
fig.subplots_adjust(left=0.115, right=0.985, top=0.86, bottom=0.30, wspace=0.08)
for ax, (typ, titre) in zip(axes, S.TYPES):
    for k, (o, _) in enumerate(S.OUTCOMES):
        a = b[(b.type == typ) & (b.resultat == o) & (b.spec == SPEC)].iloc[0]
        p = b[(b.type == typ) & (b.resultat == o) & (b.spec == SPEC + " : pré-tendance")].iloc[0]
        S.ci_h(ax, -k + 0.17, a.est, a.bas, a.haut, S.BLUE, "o")
        S.ci_h(ax, -k - 0.17, p.est, p.bas, p.haut, S.GREY, "s", hollow=True)
    ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
    S.clean(ax, grid="x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    ax.set_yticks([-k for k in range(len(S.OUTCOMES))], [lab for _, lab in S.OUTCOMES] if ax is axes[0] else [])
    n = int(b[(b.type == typ) & (b.spec == SPEC)].observations.iloc[0])
    S.title(ax, titre, f"{n:,} changes between two elections", x0=0)
axes[0].tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)

xc = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
fig.text(xc, 0.205, "Effect of losing one unit of proximity in neighbouring communes (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], color=S.BLUE, lw=S.LW, marker="o", ms=S.MS),
            Line2D([], [], color=S.GREY, lw=S.LW, marker="s", ms=S.MS_SQ, mfc="white", mec=S.GREY, mew=S.LW),
            Line2D([], [], color=S.INK2, lw=S.LW)]
fig.legend(poignees, ["Association: change in the outcome over the same period as the change in access",
                      "Pre-trend: change in the outcome over the previous period", "Line: 95% confidence interval"],
           loc="upper center", bbox_to_anchor=(xc, 0.15), ncols=1, frameon=False, fontsize=S.FS_LEGEND, handlelength=2.2, labelspacing=0.55, borderaxespad=0)
S.save(fig, "Figure_E3.png")
