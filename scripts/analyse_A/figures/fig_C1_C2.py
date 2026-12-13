import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table


def figure(series, nom, titre_axe):
    fig, axes = plt.subplots(2, 1, figsize=(S.WIDTH, 4.6 * S.K), sharex=True)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.92, bottom=0.2, hspace=0.42)
    for ax, (typ, election) in zip(axes, S.TYPES):
        for i, (o, _) in enumerate(S.OUTCOMES):
            r = p[(p.type == typ) & (p.resultat == o)].iloc[0]
            for k, (colonne, _, couleur) in enumerate(series):
                ax.plot(r[colonne], -i + (0.24 - 0.24 * k), marker=S.MARKER[typ], ms=S.MS_SQ if typ == "euro" else S.MS, color=couleur, ls="none", zorder=3)
        ax.axvline(0.05, color=S.INK2, lw=0.8, ls=S.DOTTED, zorder=2)
        S.clean(ax, grid="x")
        ax.set_yticks([-i for i in range(len(S.OUTCOMES))], [nom_ for _, nom_ in S.OUTCOMES])
        ax.tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)
        ax.set_ylim(-len(S.OUTCOMES) + 0.5, 0.5)
        ax.set_xlim(-0.02, 1.02)
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0, 0.05, 0.25, 0.5, 0.75, 1]))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        S.title(ax, election)
    axes[-1].set_xlabel(titre_axe, fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)
    poignees = [Patch(facecolor=series[0][2], edgecolor="none"), Line2D([], [], ls="none", marker="o", ms=S.MS, color=S.INK2),
                Patch(facecolor=series[1][2], edgecolor="none"), Line2D([], [], ls="none", marker="s", ms=S.MS_SQ, color=S.INK2),
                Patch(facecolor=series[2][2], edgecolor="none"), Line2D([], [], color=S.INK2, lw=0.8, ls=S.DOTTED)]
    etiquettes = [series[0][1], "Presidential", series[1][1], "European", series[2][1], "Dotted line: 0.05"]
    fig.legend(poignees, etiquettes, loc="lower center", bbox_to_anchor=(0.565, 0.0), ncols=3, frameon=False, fontsize=S.FS_LEGEND,
               handlelength=1.8, handleheight=0.9, columnspacing=2.0, labelspacing=0.55)
    S.save(fig, nom)


S.setup()
p = lire_table("analyse_A_principal.csv")
figure([("p", "Unadjusted p", S.GREY), ("p_holm", "Holm-adjusted p", S.BLUE), ("p_bh", "Benjamini–Hochberg-adjusted p", S.ORANGE)],
       "Figure_C1.png", "p-value (test of a zero effect)")
figure([("p_equivalence_030_holm", "Margin ±0.3 point", S.GREY_LIGHT), ("p_equivalence_050_holm", "Margin ±0.5 point (main)", S.BLUE),
        ("p_equivalence_075_holm", "Margin ±0.75 point", S.GREY_DARK)],
       "Figure_C2.png", "Holm-adjusted equivalence p-value (below 0.05: effect negligible within the margin)")
