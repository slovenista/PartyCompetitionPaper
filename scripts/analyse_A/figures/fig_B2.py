import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import style as S
from common import lire_table

COVARIABLES = [("log_pop_2006", "Population (log)"), ("part_65p_2006", "Share aged 65+"), ("part_immigres_2006", "Share of immigrants"), ("dens7", "Density level"),
               ("rural", "Rural"), ("log_n_gp_2007", "GPs in 2007 (log 1+n)"), ("abst_2002", "Abstention 2002"), ("fn_exp_2002", "Le Pen vote 2002")]
COHORTES = [(2012, S.GREY_LIGHT), (2017, S.GREY_DARK), (2022, S.BLUE)]

S.setup()
e = lire_table("analyse_A_equilibre.csv")
fig, ax = plt.subplots(figsize=(S.WIDTH, 3.7 * S.K))
fig.subplots_adjust(left=0.22, right=0.97, top=0.84, bottom=0.25)
for i, (v, _) in enumerate(COVARIABLES):
    for k, (cohorte, couleur) in enumerate(COHORTES):
        r = e[(e.cohorte == cohorte) & (e.variable == v)].iloc[0]
        ax.plot(r.ecart_standardise, -i + (0.22 - 0.22 * k), "o", ms=S.MS, color=couleur, zorder=3)
ax.axvline(0, color=S.ZERO, lw=0.8, zorder=1)
S.clean(ax, grid="x")
ax.set_yticks([-i for i in range(len(COVARIABLES))], [nom for _, nom in COVARIABLES])
ax.tick_params(axis="y", labelsize=S.FS_LABEL, labelcolor=S.INK)
ax.set_ylim(-len(COVARIABLES) + 0.5, 0.5)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.25))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(S.signe))
ax.set_xlabel("Standardized difference, treated − comparison A controls", fontsize=S.FS_LABEL, color=S.INK2, labelpad=6)
part = e.drop_duplicates("cohorte").set_index("cohorte").part_jamais_fermes
S.title(ax, "Presidential cohorts", "Share of controls that never lose their GP: " + ", ".join(f"{100 * part[c]:.0f}% ({c})" for c, _ in COHORTES))
poignees = [Line2D([], [], ls="none", marker="o", ms=S.MS, color=couleur) for _, couleur in COHORTES]
fig.legend(poignees, ["2012 cohort", "2017 cohort", "2022 cohort (Appendix C)"], loc="lower center", bbox_to_anchor=(0.595, 0.015), ncols=3,
           frameon=False, fontsize=S.FS_LEGEND, handlelength=1.6, columnspacing=2.4)
S.save(fig, "Figure_B2.png")
