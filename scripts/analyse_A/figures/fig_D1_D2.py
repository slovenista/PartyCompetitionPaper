import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

GROUPES = [("", ["Main estimate"]),
           ("Main checks", ["Entropy balancing", "Imputation (Borusyak, Jaravel and Spiess)", "Treated only while no GP", "de Chaisemartin–D'Haultfœuille"]),
           ("Further checks", ["Clustering by bassin de vie", "No common-support trimming", "Never-treated controls only", "No covariates",
                               "Excluding communes where a GP returns", "One election of anticipation", "Excluding adjacent controls",
                               "Simultaneous closures: communes excluded", "Simultaneous closures: indicators",
                               "1999–2006 demographic changes"]),
           ("Other", ["Excluding 2012-vintage closures", "Comparison B (future closures as controls)"])]


def figure(typ, nom):
    p = principal[principal.type == typ]
    d = pd.concat([p.assign(verification="Main estimate"),
                   p.assign(verification="Comparison B (future closures as controls)", att=p.att_B, ic_bas=p.att_B - 1.96 * p.se_B, ic_haut=p.att_B + 1.96 * p.se_B),
                   robustesse[robustesse.type == typ],
                   demographie[demographie.type == typ].assign(verification="1999–2006 demographic changes")])
    position, etiquettes, entetes, separations, y = {}, [], [], [], 0.0
    for groupe, verifications in GROUPES:
        if groupe:
            y -= 0.55
            separations.append(y + 0.5)
            entetes.append((y, groupe))
            y -= 0.85
        for v in verifications:
            position[v] = y
            etiquettes.append((y, v))
            y -= 1.0
    d = d[d.verification.isin(position)]
    lim = max(abs(d.ic_bas.min()), abs(d.ic_haut.max())) + 0.08
    fig, axes = plt.subplots(1, 5, figsize=(S.WIDTH, 6.5 * S.K), sharey=True)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.933, bottom=0.11, wspace=0.12)
    for ax, (o, titre) in zip(axes, S.OUTCOMES):
        ax.axvspan(-0.5, 0.5, color=S.BAND, zorder=0, lw=0)
        ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
        for s in separations:
            ax.axhline(s, color=S.GRID, lw=0.8, zorder=1)
        for r in d[d.resultat == o].itertuples():
            couleur = S.ORANGE if r.verification.startswith("Comparison B") else S.BLUE
            S.ci_h(ax, position[r.verification], r.att, r.ic_bas, r.ic_haut, couleur, S.MARKER[typ], ms=6.6 if r.verification == "Main estimate" else None)
        S.clean(ax, grid=None)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(y + 0.5, 0.6)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(1.0 if lim > 1.1 else 0.5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
        S.title(ax, titre, x0=0, y=1.0)
    axes[0].set_yticks([y_ for y_, _ in etiquettes], [v for _, v in etiquettes])
    for t, (_, v) in zip(axes[0].get_yticklabels(), etiquettes):
        t.set_color(S.INK)
        t.set_fontsize(S.FS_TICK)
        if v == "Main estimate":
            t.set_fontweight("bold")
    transformation = matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for y_, groupe in entetes:
        fig.text(0.012, y_, groupe, transform=transformation, ha="left", va="center", fontsize=S.FS_LABEL, fontweight="bold", color=S.INK)
    xc = (axes[0].get_position().x0 + axes[-1].get_position().x1) / 2
    fig.text(xc, 0.059, "Effect at the first election after the closure (percentage points)", ha="center", va="center", fontsize=S.FS_LABEL, color=S.INK2)
    poignees = [Line2D([], [], color=S.BLUE, lw=S.LW, marker=S.MARKER[typ], ms=S.MS), Line2D([], [], color=S.ORANGE, lw=S.LW, marker=S.MARKER[typ], ms=S.MS),
                Patch(facecolor=S.BAND, edgecolor="none")]
    fig.legend(poignees, ["Comparison A (95% CI)", "Comparison B (95% CI)", "Shaded band: ±0.5 point"],
               loc="center right", bbox_to_anchor=(0.985, 0.021), ncols=3, frameon=False, fontsize=S.FS_LEGEND, handlelength=1.8, columnspacing=2.2)
    S.save(fig, nom)


S.setup()
principal = lire_table("analyse_A_principal.csv")
robustesse = lire_table("analyse_A_robustesse.csv")
complements = lire_table("complements_A_estimations.csv")
demographie = complements[(complements.variante == "covariables 1999-2006") & (complements.estimation == "effet moyen")]
figure("pres", "Figure_D1.png")
figure("euro", "Figure_D2.png")
