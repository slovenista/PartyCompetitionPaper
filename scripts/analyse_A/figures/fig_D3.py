import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

SOUS_TITRES = {"pres": "2012 and 2017 cohorts ({n} communes)", "euro": "2014 and 2019 cohorts ({n} communes); not possible for 2009"}
COHORTES = {"pres": [2012, 2017], "euro": [2014, 2019]}

S.setup()
r = lire_table("analyse_A_robustesse.csv")
r = r[r.verification == "Placebo"]
c = lire_table("analyse_A_cohortes.csv")
c = c[c.resultat == "far_right_exp"]
lim = max(abs(r.ic_bas.min()), abs(r.ic_haut.max())) + 0.08

fig, axes = plt.subplots(1, 2, figsize=(S.WIDTH, 3.9 * S.K))
fig.subplots_adjust(left=0.115, right=0.985, top=0.86, bottom=0.27, wspace=0.08)
for ax, (typ, titre) in zip(axes, S.TYPES):
    for i, (o, _) in enumerate(S.OUTCOMES):
        z = r[(r.type == typ) & (r.resultat == o)].iloc[0]
        S.ci_h(ax, -i, z.att, z.ic_bas, z.ic_haut, S.BLUE, S.MARKER[typ])
    ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
    S.clean(ax, grid="x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    ax.set_yticks([-i for i in range(len(S.OUTCOMES))], [nom for _, nom in S.OUTCOMES] if ax is axes[0] else [])
    n = int(c[(c.type == typ) & c.cohorte.isin(COHORTES[typ])].traitees.sum())
    S.title(ax, titre, SOUS_TITRES[typ].format(n=f"{n:,}"), x0=0)
axes[0].tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)
xc = (axes[0].get_position().x0 + axes[1].get_position().x1) / 2
fig.text(xc, 0.15, "Placebo effect at the election before the closure (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], ls="none", marker="o", ms=S.MS, color=S.BLUE), Line2D([], [], ls="none", marker="s", ms=S.MS_SQ, color=S.BLUE),
            Line2D([], [], color=S.INK2, lw=S.LW)]
fig.legend(poignees, ["Placebo, presidential (comparison A)", "Placebo, European (comparison A)", "Line: 95% confidence interval"],
           loc="center", bbox_to_anchor=(xc, 0.055), ncols=3, frameon=False, fontsize=S.FS_LEGEND, handlelength=1.6, columnspacing=1.2)
S.save(fig, "Figure_D3.png")
