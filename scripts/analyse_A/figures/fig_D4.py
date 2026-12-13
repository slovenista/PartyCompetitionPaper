import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

VOTES = S.OUTCOMES[:4]

S.setup()
principal = lire_table("analyse_A_principal.csv")
inscrits = lire_table("complements_A_estimations.csv")
inscrits = inscrits[(inscrits.variante == "parts des inscrits") & (inscrits.estimation == "effet moyen")]
lim = max(abs(principal.ic_bas.min()), principal.ic_haut.max(), abs(inscrits.ic_bas.min()), inscrits.ic_haut.max()) + 0.08

fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 3.9 * S.K))
fig.subplots_adjust(left=0.115, right=0.985, top=0.935, bottom=0.33, wspace=0.08)
for ax, (typ, titre) in zip(axes, S.TYPES):
    for i, (o, _) in enumerate(VOTES):
        a = principal[(principal.type == typ) & (principal.resultat == o)].iloc[0]
        b = inscrits[(inscrits.type == typ) & (inscrits.resultat == o.replace("_exp", "_ins"))].iloc[0]
        S.ci_h(ax, -i + 0.17, a.att, a.ic_bas, a.ic_haut, S.BLUE, "o")
        S.ci_h(ax, -i - 0.17, b.att, b.ic_bas, b.ic_haut, S.GREY, "s", hollow=True)
    ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
    S.title(ax, titre, x0=0, y=0.98)
    S.clean(ax, grid="x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-len(VOTES) + 0.5, 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    ax.set_yticks([-i for i in range(len(VOTES))], [lab for _, lab in VOTES] if ax is axes[0] else [])
axes[0].tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)

xc = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
fig.text(xc, 0.225, "Effect at the first election after the closure (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], color=S.BLUE, lw=1.3, marker="o", ms=5.6, mfc=S.BLUE, mec=S.BLUE, mew=1.3),
            Line2D([], [], color=S.GREY, lw=1.3, marker="s", ms=5.2, mfc="white", mec=S.GREY, mew=1.3),
            Line2D([], [], color=S.INK2, lw=1.3)]
fig.legend(poignees, ["Share of valid votes (main estimate)", "Share of registered voters", "Line: 95% confidence interval"],
           loc="upper center", bbox_to_anchor=(xc, 0.175), ncols=1, frameon=False, fontsize=S.FS_LEGEND,
           handlelength=2.2, labelspacing=0.55, borderaxespad=0)
S.save(fig, "Figure_D4.png")
