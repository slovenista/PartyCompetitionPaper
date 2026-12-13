import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PROC, lire_table

b = lire_table("analyse_B.csv")


def ligne(typ, resultat, spec, variable):
    return b[(b.type == typ) & (b.resultat == resultat) & (b.spec == spec) & (b.variable == variable)].iloc[0]


controles = []

millesimes = pd.read_parquet(PROC / "com2021_millesimes.parquet")
distance = [m.A_pres.corr(m.dist_gp_km, method="spearman") for _, m in millesimes[millesimes.millesime <= 2021].groupby("millesime")]
controles.append(("3.4.1 : corrélation de Spearman entre la proximité et la distance au généraliste le plus proche, de −0,69 à −0,71",
                  [round(max(distance), 2), round(min(distance), 2)] == [-0.69, -0.71]))
S = millesimes.pivot(index="COM", columns="millesime", values="S_2sfca")
apl = millesimes.pivot(index="COM", columns="millesime", values="apl")
niveaux = [S[a].corr(apl[a], method="spearman") for a in (2015, 2016, 2017, 2018, 2019, 2021)]
variations = [(S[b] - S[a]).corr(apl[b] - apl[a], method="spearman") for a, b in ((2015, 2019), (2015, 2021))]
controles.append(("3.4.1 : corrélation 2SFCA / APL de 0,58 à 0,59 en niveaux et de 0,45 à 0,50 en variations",
                  [round(min(niveaux), 2), round(max(niveaux), 2), round(min(variations), 2), round(max(variations), 2)] == [0.58, 0.59, 0.45, 0.50]))

disponibilite = ligne("pres", "far_right_exp", "2SFCA", "d_S_2sfca")
proximite = ligne("pres", "far_right_exp", "proximité, intervalles du 2SFCA", "d_A_pres")
controles.append(("E1 : extrême droite prés. par écart-type : +0,135 (Availability), +0,137 (Proximity)",
                  round(-disponibilite.att * disponibilite.sd_dx, 3) == 0.135 and round(-proximite.att * proximite.sd_dx, 3) == 0.137))

extreme_droite = [round(-ligne("pres", "far_right_exp", "par intervalle", f"dA_{fin}").att, 2) for fin in (2012, 2017)]
gauche = [round(-ligne("pres", "left_exp", "par intervalle", f"dA_{fin}").att, 2) for fin in (2012, 2017, 2022)]
controles.append(("E2 : extrême droite −0,35 (2007-2012) et +0,45 (2012-2017)", extreme_droite == [-0.35, 0.45]))
controles.append(("E2 : gauche +0,17, −0,32, −0,50", gauche == [0.17, -0.32, -0.50]))

voisines = [round(-ligne(typ, o, "voisines, nombre de généralistes inchangé", "d_V_pres").att, 2)
            for typ, o in (("pres", "left_exp"), ("pres", "radical_left_exp"), ("euro", "abst"))]
controles.append(("E3 : prés. gauche −0,23, gauche radicale −0,18 ; euro. abstention −0,26", voisines == [-0.23, -0.18, -0.26]))

for nom, ok in controles:
    print(("OK     " if ok else "ÉCART  ") + nom)
ecarts = [nom for nom, ok in controles if not ok]
print(f"\n{len(controles)} contrôles, {len(ecarts)} écart(s)")
sys.exit(1 if ecarts else 0)
