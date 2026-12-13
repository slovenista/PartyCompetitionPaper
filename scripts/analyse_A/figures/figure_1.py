import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

PANNEAUX = [("radical_left_exp", "Radical left"), ("left_exp", "Left"), ("abst", "Abstention"), ("rn_exp", "FN/RN"), ("far_right_exp", "Far right")]
ELECTIONS = [(2009, "euro"), (2012, "pres"), (2014, "euro"), (2017, "pres"), (2019, "euro"), (2022, "pres")]
COULEUR = {"A": S.BLUE, "B": S.ORANGE}
DECALAGE = 0.15

S.setup()
points = []
for r in lire_table("analyse_A_cohortes.csv").itertuples():
    points.append({"resultat": r.resultat, "annee": r.cohorte, "comp": "A", "att": r.att, "bas": r.ic_bas, "haut": r.ic_haut, "rejet": r.cohorte == 2022 and r.pretendances < 0.05})
    if pd.notna(r.att_B):
        points.append({"resultat": r.resultat, "annee": r.cohorte, "comp": "B", "att": r.att_B, "bas": r.att_B - 1.96 * r.se_B, "haut": r.att_B + 1.96 * r.se_B, "rejet": False})
points = pd.DataFrame(points)
ymin = min(points.bas.min(), -0.5) - 0.1
ymax = max(points.haut.max(), 0.5) + 0.1

fig, axes = plt.subplots(2, 3, figsize=(S.WIDTH, 4.9 * S.K))
position = {a: i for i, (a, _) in enumerate(ELECTIONS)}
type_election = dict(ELECTIONS)
for ax, (resultat, titre) in zip(axes.flat, PANNEAUX):
    for annee, g in points[points.resultat == resultat].groupby("annee"):
        decalage = {"A": -DECALAGE, "B": DECALAGE} if len(g) == 2 else {c: 0.0 for c in g.comp}
        for r in g.itertuples():
            x = position[annee] + decalage[r.comp]
            ax.plot([x, x], [r.bas, r.haut], color=COULEUR[r.comp], lw=S.LW, solid_capstyle="butt", ls=(0, (2.2, 1.6)) if r.rejet else "-", zorder=2)
            ax.plot(x, r.att, marker=S.MARKER[type_election[annee]], ms=S.MS, color=COULEUR[r.comp], mec=COULEUR[r.comp],
                    mfc="white" if r.rejet else COULEUR[r.comp], mew=S.LW, ls="none", zorder=3)
    ax.axhline(0, color=S.ZERO, lw=0.8, zorder=1)
    ax.set_title(titre, loc="left", fontsize=S.FS_TITLE, fontweight="bold", color=S.INK, pad=6)
    S.clean(ax)
    ax.set_xticks(range(len(ELECTIONS)), [str(a) for a, _ in ELECTIONS])
    ax.set_xlim(-0.6, len(ELECTIONS) - 0.4)
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
for ax in axes[:, 0]:
    ax.set_ylabel("Effect (percentage points)", fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)
for ax in axes[:, 1:].flat:
    ax.tick_params(labelleft=False)

legende = axes.flat[-1]
legende.axis("off")
legende.set_xlim(0, 1)
legende.set_ylim(0, 1)


def entete(y, texte):
    legende.text(0.0, y, texte, fontsize=S.FS_LABEL, fontweight="bold", color=S.INK, va="center")


def element(y, texte, couleur=S.INK2, marqueur=None, plein=True, tirets=False, pastille=False, ligne_ic=True):
    if pastille:
        legende.add_patch(FancyBboxPatch((0.07 - 0.032, y - 0.022), 0.064, 0.044, boxstyle="square,pad=0", fc=couleur, ec="none"))
    else:
        if ligne_ic:
            legende.add_line(Line2D([0.07, 0.07], [y - 0.065, y + 0.065], color=couleur, lw=S.LW, ls=(0, (2.2, 1.6)) if tirets else "-"))
        if marqueur:
            legende.plot(0.07, y, marker=marqueur, ms=S.MS, color=couleur, mec=couleur, mfc=couleur if plein else "white", mew=S.LW, ls="none")
    legende.text(0.17, y, texte, fontsize=S.FS_LEGEND, color=S.INK, va="center", linespacing=1.25)


entete(0.99, "Comparison group")
element(0.885, "A: communes that have not\nyet lost their last GP", COULEUR["A"], pastille=True)
element(0.715, "B: communes that lose their\nlast GP at a later date", COULEUR["B"], pastille=True)
entete(0.585, "Election")
element(0.515, "Presidential", marqueur="o", ligne_ic=False)
element(0.455, "European", marqueur="s", ligne_ic=False)
entete(0.345, "Estimate")
element(0.235, "Effect at the first election\nafter closure (95% CI)", marqueur="o")
element(0.065, "2022: parallel pre-trends\nrejected (p < 0.05)", marqueur="o", plein=False, tirets=True)

fig.tight_layout(h_pad=1.6, w_pad=1.0)
S.save(fig, "figure_1.png")
