import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

PANNEAUX = [("pres", 2017, 2012, ("A", "B"), "Presidential, 2017 cohort", "GP lost 2012–2017"),
            ("pres", 2022, 2017, ("A",), "Presidential, 2022 cohort", "GP lost 2017–2022"),
            ("euro", 2019, 2014, ("A", "B"), "European, 2019 cohort", "GP lost 2014–2019")]
ANNEES = {"pres": [2002, 2007, 2012, 2017, 2022], "euro": [2004, 2009, 2014, 2019]}
COULEUR = {"A": S.BLUE, "B": S.ORANGE}
DECALAGE = 0.12

S.setup()
cellules = lire_table("analyse_A_cellules.csv")
cellules = cellules[cellules.resultat == "rn_exp"]
series = {}
for typ, cohorte, _, comparaisons, _, _ in PANNEAUX:
    for c in comparaisons:
        series[(cohorte, c)] = cellules[(cellules.comparaison == c) & (cellules.type == typ) & (cellules.cohorte == cohorte)].set_index("election").sort_index()
lo = min(min(s.ic_bas.min() for s in series.values()), 0) - 0.12
hi = max(max(s.ic_haut.max() for s in series.values()), 0) + 0.12

fig, axes = plt.subplots(1, 3, figsize=(S.WIDTH, 3.75 * S.K), gridspec_kw={"width_ratios": [len(ANNEES[p[0]]) for p in PANNEAUX]})
fig.subplots_adjust(left=0.085, right=0.99, top=0.84, bottom=0.30, wspace=0.12)
for ax, (typ, cohorte, reference, comparaisons, titre, periode) in zip(axes, PANNEAUX):
    annees = ANNEES[typ]
    position = {a: i for i, a in enumerate(annees)}
    for c in comparaisons:
        for a, r in series[(cohorte, c)].iterrows():
            x = position[a] + ((-DECALAGE if c == "A" else DECALAGE) if len(comparaisons) == 2 and a in series[(cohorte, "B")].index else 0)
            ax.plot([x, x], [r.ic_bas, r.ic_haut], color=COULEUR[c], lw=S.LW, solid_capstyle="butt", zorder=2)
            ax.plot(x, r.att, marker=S.MARKER[typ], ms=S.MS, color=COULEUR[c], ls="none", zorder=3)
    ax.plot(position[reference], 0, "o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW, zorder=4)
    ax.axhline(0, color=S.ZERO, lw=0.8, zorder=1)
    ax.axvline(position[reference] + 0.5, color=S.ZERO, lw=0.8, ls=S.DOTTED, zorder=1)
    S.title(ax, titre, f"{periode} ({int(series[(cohorte, 'A')].traitees.iloc[0])} communes)")
    S.clean(ax)
    ax.set_xticks(range(len(annees)), [str(a) for a in annees])
    ax.set_xlim(-0.55, len(annees) - 0.45)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    if ax is not axes[0]:
        ax.tick_params(labelleft=False)
axes[0].set_ylabel("FN/RN gap with controls (percentage points)", fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)

xc = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
poignees = [Patch(facecolor=S.BLUE, edgecolor="none"), Patch(facecolor=S.ORANGE, edgecolor="none"),
            Line2D([], [], ls="none", marker="o", ms=S.MS, mfc="white", mec=S.GREY, mew=S.LW),
            Line2D([], [], color=S.INK2, lw=S.LW), Line2D([], [], color=S.ZERO, lw=0.8, ls=S.DOTTED)]
fig.legend(poignees, ["A: communes that have not yet lost their last GP", "B: communes that lose their last GP at a later date",
                      "Reference: last election before the closures", "Line: 95% confidence interval", "Dotted line: closures occur in between"],
           loc="upper center", bbox_to_anchor=(xc, 0.155), ncols=2, frameon=False, fontsize=S.FS_LEGEND,
           handlelength=2.0, handleheight=0.9, columnspacing=2.4, labelspacing=0.55, borderaxespad=0)
S.save(fig, "figure_3.png")
