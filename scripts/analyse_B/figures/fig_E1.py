import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

INDICES = [("Proximity", "proximité, intervalles du 2SFCA"), ("Proximity weighted by log2(1 + GPs)", "log2"),
           ("Availability (2SFCA)", "2SFCA"), ("APL", "APL")]
SOUS_TITRES = {"pres": "Presidential: 2012–2017 and 2017–2022", "euro": "European: 2014–2019"}
SOUS_TITRES_APL = {"pres": "Presidential: 2017–2022 only (APL 2017–2021)", "euro": "European: not available (APL published from 2015)"}

S.setup()
b = lire_table("analyse_B.csv")
b = b[b.spec.str.replace(" : pré-tendance", "").isin([spec for _, spec in INDICES])]
b["est"] = -b.att * b.sd_dx
b["bas"] = b.est - 1.96 * b.se * b.sd_dx
b["haut"] = b.est + 1.96 * b.se * b.sd_dx
lim = max(b.bas.abs().max(), b.haut.abs().max()) + 0.03

fig, axes = plt.subplots(4, 2, figsize=(S.WIDTH, 7.4))
fig.subplots_adjust(left=0.13, right=0.985, top=0.955, bottom=0.115, hspace=0.78, wspace=0.08)
for i, (titre, spec) in enumerate(INDICES):
    for j, (typ, _) in enumerate(S.TYPES):
        ax = axes[i, j]
        sous_titre = SOUS_TITRES_APL[typ] if spec == "APL" else SOUS_TITRES[typ]
        if spec == "APL" and typ == "euro":
            ax.axis("off")
            S.title(ax, titre, sous_titre)
            continue
        for k, (o, _) in enumerate(S.OUTCOMES):
            a = b[(b.type == typ) & (b.resultat == o) & (b.spec == spec)].iloc[0]
            p = b[(b.type == typ) & (b.resultat == o) & (b.spec == spec + " : pré-tendance")].iloc[0]
            S.ci_h(ax, -k + 0.17, a.est, a.bas, a.haut, S.BLUE, "o")
            S.ci_h(ax, -k - 0.17, p.est, p.bas, p.haut, S.GREY, "s", hollow=True)
        ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
        S.clean(ax, grid="x")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
        ax.set_yticks([-k for k in range(len(S.OUTCOMES))], [lab for _, lab in S.OUTCOMES] if j == 0 else [])
        ax.tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)
        S.title(ax, titre, sous_titre)

xc = (axes[0, 0].get_position().x0 + axes[0, 1].get_position().x1) / 2
fig.text(xc, 0.058, "Effect of losing one standard deviation of access (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
poignees = [Line2D([], [], color=S.BLUE, lw=S.LW, marker="o", ms=S.MS),
            Line2D([], [], color=S.GREY, lw=S.LW, marker="s", ms=S.MS_SQ, mfc="white", mec=S.GREY, mew=S.LW),
            Line2D([], [], color=S.INK2, lw=S.LW)]
fig.legend(poignees, ["Association (same period)", "Pre-trend (previous period)", "Line: 95% confidence interval"],
           loc="center", bbox_to_anchor=(xc, 0.022), ncols=3, frameon=False, fontsize=S.FS_LEGEND, handlelength=2.0, columnspacing=1.8)
S.save(fig, "Figure_E1.png")
