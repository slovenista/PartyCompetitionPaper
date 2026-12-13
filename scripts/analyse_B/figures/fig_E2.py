import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

PANNEAUX = [("pres", 2012), ("pres", 2017), ("pres", 2022), ("euro", 2014), ("euro", 2019)]

S.setup()
b = lire_table("analyse_B.csv")
b = b[b.spec.isin(["par intervalle", "par intervalle : pré-tendance"])]
b["fin"] = b.variable.str[3:].astype(int)
b["est"] = -b.att
b["bas"] = -b.att - 1.96 * b.se
b["haut"] = -b.att + 1.96 * b.se
lim = max(abs(b.bas.min()), abs(b.haut.max())) + 0.06

fig, axes = plt.subplots(2, 3, figsize=(S.WIDTH, 5.9 * S.K))
fig.subplots_adjust(left=0.115, right=0.985, top=0.92, bottom=0.115, hspace=0.42, wspace=0.08)
for n, (ax, (typ, fin)) in enumerate(zip(axes.flat, PANNEAUX)):
    for k, (o, _) in enumerate(S.OUTCOMES):
        a = b[(b.type == typ) & (b.fin == fin) & (b.resultat == o) & (b.spec == "par intervalle")].iloc[0]
        p = b[(b.type == typ) & (b.fin == fin) & (b.resultat == o) & (b.spec == "par intervalle : pré-tendance")].iloc[0]
        S.ci_h(ax, -k + 0.17, a.est, a.bas, a.haut, S.BLUE, "o")
        S.ci_h(ax, -k - 0.17, p.est, p.bas, p.haut, S.GREY, "s", hollow=True)
    ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
    S.clean(ax, grid="x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
    ax.set_yticks([-k for k in range(len(S.OUTCOMES))], [lab for _, lab in S.OUTCOMES] if n % 3 == 0 else [])
    ax.tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)
    S.title(ax, f"{dict(S.TYPES)[typ]}, {fin - 5}–{fin}", x0=0)

axes.flat[-1].axis("off")
poignees = [Line2D([], [], color=S.BLUE, lw=S.LW, marker="o", ms=S.MS),
            Line2D([], [], color=S.GREY, lw=S.LW, marker="s", ms=S.MS_SQ, mfc="white", mec=S.GREY, mew=S.LW),
            Line2D([], [], color=S.INK2, lw=S.LW)]
axes.flat[-1].legend(poignees, ["Association:\nsame interval", "Pre-trend:\nprevious interval", "Line: 95% CI"],
                     loc="center left", frameon=False, fontsize=S.FS_LEGEND, handlelength=2.0, labelspacing=1.1, borderaxespad=0)
xc = (axes[0, 0].get_position().x0 + axes[0, 2].get_position().x1) / 2
fig.text(xc, 0.045, "Effect of losing one unit of proximity (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
S.save(fig, "Figure_E2.png")
