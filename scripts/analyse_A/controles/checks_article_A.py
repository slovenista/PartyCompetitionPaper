import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import PROC, lire_table
import core as C

principal = lire_table("analyse_A_principal.csv").set_index(["type", "resultat"])
cohortes = lire_table("analyse_A_cohortes.csv").set_index(["type", "resultat", "cohorte"])
evenement = lire_table("analyse_A_evenement.csv").set_index(["type", "resultat", "e"])
cellules = lire_table("analyse_A_cellules.csv").set_index(["comparaison", "type", "resultat", "cohorte", "election"])
robustesse = lire_table("analyse_A_robustesse.csv")
communes = pd.read_parquet(PROC / "analyse_A_communes.parquet").set_index("COM")
controles = []


def controle(nom, ok):
    controles.append((nom, bool(ok)))


fermees = communes[communes.G.notna()]
controle("3.3.1 : 1,548 fermetures sur 9,995 communes (15.5 %), dont 131 au millésime 2021",
         [len(fermees), len(communes), round(100 * len(fermees) / len(communes), 1), (fermees.G == 2021).sum()] == [1548, 9995, 15.5, 131])
controle("3.3.1 : 274 communes avec seulement des absences non confirmées", (communes.episode_non_confirme & communes.G.isna()).sum() == 274)
avant_2021 = fermees[fermees.G <= 2020]
controle("3.3.1 : 20.9 % des fermetures 2008-2020 ont de nouveau un généraliste en 2021", round(100 * avant_2021.retour_medecin.mean(), 1) == 20.9)
controle("3.3.2 : 96.1 % des fermetures (1,488 sur 1,548) dans des communes à au plus deux généralistes",
         [(fermees.n_gp_2007 <= 2).sum(), round(100 * (fermees.n_gp_2007 <= 2).mean(), 1)] == [1488, 96.1])
controle("3.3.2 : 663 communes au statut 2022 incertain (608 et 55)", communes[communes.incertain_2022].incertain_2022_motif.value_counts().tolist() == [608, 55])
hors_support = {}
for typ in ("pres", "euro"):
    p = pd.read_parquet(PROC / "analyse_A_panels.parquet", filters=[("type", "==", typ)]).drop_duplicates("COM")
    p = p[p.a_risque]
    hors_support[typ] = [(~p.soutien_commun.fillna(False).astype(bool)).sum(), len(p)]
controle("3.3.2 : le support commun retire 15 des 5,309 communes présidentielles et 21 des 5,312 européennes", hors_support == {"pres": [15, 5309], "euro": [21, 5312]})
retours = {}
for typ in ("pres", "euro"):
    d, _, annees = C.panel(typ, "far_right_exp")
    u = d.drop_duplicates("COM")
    traitees = u[u.cohorte.isin(C.COHORTES_PRINCIPALES[typ])]
    retours[typ] = round(100 * np.mean([C.gp.at[c, int(a)] >= 1 for c, a in zip(traitees.COM, traitees.cohorte)]), 1)
    composition = [len(u), len(traitees)] + [(u.cohorte == a).sum() for a in C.COHORTES_PRINCIPALES[typ]] + [(u.cohorte == 2022).sum(), (u.g == 0).sum()]
    if typ == "pres":
        incertaines = communes.incertain_2022_motif.reindex(u[u.incertain_2022].COM).value_counts().tolist()
        controle("3.3.2 : 576 communes incertaines dans le panel présidentiel principal (527 et 49)", incertaines == [527, 49])
        controle("Tableau 2, présidentielles : 5,294 ; 951 (393, 558) ; 535 ; 3,808", composition == [5294, 951, 393, 558, 535, 3808])
    else:
        controle("Tableau 2, européennes : 5,291 ; 1,224 (135, 451, 638) ; 4,067", composition == [5291, 1224, 135, 451, 638, 0, 4067])
controle("3.3.1 : un généraliste est revenu avant la première élection dans 9.1 % (prés.) et 6.9 % (euro.) des communes traitées", retours == {"pres": 9.1, "euro": 6.9})
ecarts = []
elections = pd.read_parquet(PROC / "com2021_elections.parquet")
for typ in ("pres", "euro"):
    d, _, _ = C.panel(typ, "far_right_exp")
    for o in C.RESULTATS:
        v = elections[(elections.type == typ) & elections.COM.isin(d.COM.unique())].pivot(index="COM", columns="annee", values=o).sort_index(axis=1).diff(axis=1).iloc[:, 1:]
        ecarts.append(float((v - v.mean()).stack().std()))
controle("3.3.4 : ±0.5 point = entre un douzième et un sixième de l'écart-type des variations", [round(2 * min(ecarts)), round(2 * max(ecarts))] == [6, 12])
controle("3.3.2 : 89 futures fermetures seulement pour la cohorte présidentielle 2022", cohortes.loc[("pres", "far_right_exp", 2022)].temoins_B == 89)

TABLEAU_3 = [("pres", "far_right_exp", 0.02, 0.13, -0.20, 0.24, 0.895, 1.000, 0.001, 0.235),
             ("pres", "rn_exp", 0.15, 0.12, -0.05, 0.35, 0.214, 1.000, 0.008, 0.259),
             ("pres", "left_exp", -0.01, 0.15, -0.25, 0.24, 0.971, 1.000, 0.003, 0.485),
             ("pres", "radical_left_exp", -0.04, 0.11, -0.23, 0.15, 0.718, 1.000, 0.000, 0.255),
             ("pres", "abst", -0.13, 0.10, -0.30, 0.04, 0.200, 1.000, 0.001, 0.387),
             ("euro", "far_right_exp", 0.25, 0.18, -0.04, 0.54, 0.155, 1.000, 0.237, 0.872),
             ("euro", "rn_exp", 0.39, 0.15, 0.14, 0.63, 0.009, 0.092, 0.310, 0.158),
             ("euro", "left_exp", -0.31, 0.19, -0.62, 0.01, 0.106, 0.951, 0.310, 0.074),
             ("euro", "radical_left_exp", -0.08, 0.10, -0.25, 0.09, 0.465, 1.000, 0.000, 0.127),
             ("euro", "abst", -0.09, 0.13, -0.31, 0.13, 0.492, 1.000, 0.006, 0.097)]
for typ, o, *article in TABLEAU_3:
    r = principal.loc[(typ, o)]
    code = [round(x, 2) for x in (r.att, r.se, r.ic90_bas, r.ic90_haut)] + [round(x, 3) for x in (r.p, r.p_holm, r.p_equivalence_050_holm, r.pretendances)]
    controle(f"Tableau 3 : {typ} {o}", code == article)
controle("4.1 : effet négligeable pour 7 des 10 estimations", (principal.p_equivalence_050_holm < 0.05).sum() == 7)
rejets = [k for k, r in cohortes.iterrows() if k[2] in C.COHORTES_PRINCIPALES[k[0]] and r.pretendances < 0.05]
controle("4.1 : une seule pré-tendance rejetée parmi les cohortes principales (abstention, européennes 2019, p = 0.043), non significative dès M = 0",
         rejets == [("euro", "abst", 2019)] and round(cohortes.loc[rejets[0]].pretendances, 3) == 0.043 and cohortes.loc[rejets[0]].rupture_M == 0)

TREIZE = ["Entropy balancing", "Imputation (Borusyak, Jaravel and Spiess)", "Treated only while no GP", "de Chaisemartin–D'Haultfœuille",
          "Clustering by bassin de vie", "No common-support trimming", "Never-treated controls only", "No covariates", "Excluding communes where a GP returns",
          "One election of anticipation", "Excluding adjacent controls", "Simultaneous closures: communes excluded", "Simultaneous closures: indicators"]
for typ in ("pres", "euro"):
    r = robustesse[(robustesse.type == typ) & robustesse.verification.isin(TREIZE)].copy()
    r["ecart"] = r.att - [principal.loc[(typ, o)].att for o in r.resultat]
    significatifs = r[r.p < 0.05]
    if typ == "pres":
        controle("4.1 : présidentielles, écart maximal de 0.22 point sur les 13 vérifications", round(r.ecart.abs().max(), 2) == 0.22)
        controle("4.1 : présidentielles, seule l'abstention devient significative, dans 2 vérifications", significatifs.resultat.tolist() == ["abst", "abst"])
    else:
        gauche = significatifs[significatifs.resultat == "left_exp"].att.round(2)
        controle("4.1 : européennes, gauche significative dans 5 vérifications, de −0.42 à −0.76", [len(gauche), gauche.max(), gauche.min()] == [5, -0.42, -0.76])
        controle("4.1 : européennes, gauche radicale significative dans 1 vérification", (significatifs.resultat == "radical_left_exp").sum() == 1)
        fn = r[r.resultat == "rn_exp"].set_index("verification").att.round(2)
        sans_anticipation = fn.drop("One election of anticipation")
        controle("4.1 : européennes, FN/RN entre +0.34 et +0.61, +0.82 avec anticipation, +0.16 en comparaison B",
                 [sans_anticipation.min(), sans_anticipation.max(), fn["One election of anticipation"], round(principal.loc[("euro", "rn_exp")].att_B, 2)] == [0.34, 0.61, 0.82, 0.16])

TYPE = {2009: "euro", 2012: "pres", 2014: "euro", 2017: "pres", 2019: "euro"}


def par_election(o, annees, colonne="att"):
    return [round(cohortes.loc[(TYPE[a], o, a)][colonne], 2) for a in annees]


controle("Figure 1 : FN/RN −0.54 (2009), −0.06 (2012), +0.20 (2014), +0.30 (2017), +0.72 (2019)", par_election("rn_exp", TYPE) == [-0.54, -0.06, 0.20, 0.30, 0.72])
controle("Figure 1 : 2019 est la seule estimation significative pour le FN/RN", [a for (_, o, a), r in cohortes.iterrows() if o == "rn_exp" and r.p < 0.05] == [2019])
extreme_droite = {a: cohortes.loc[(TYPE[a], "far_right_exp", a)] for a in TYPE}
controle("Figure 1 : extrême droite négative jusqu'en 2014, positive ensuite, significative en 2019",
         all(extreme_droite[a].att < 0 for a in (2009, 2012, 2014)) and all(extreme_droite[a].att > 0 for a in (2017, 2019)) and extreme_droite[2019].p < 0.05)
controle("Figure 1 : gauche −0.50 (2009), +0.35 (2012), −0.26 (2017), −0.41 (2019)", par_election("left_exp", (2009, 2012, 2017, 2019)) == [-0.50, 0.35, -0.26, -0.41])
controle("Figure 1 : comparaison B, FN/RN +0.06 (2017) et +0.54 (2019)", par_election("rn_exp", (2017, 2019), "att_B") == [0.06, 0.54])
significatifs = lambda test: sorted((t, o) for (t, o), r in principal.iterrows() if r[f"p_egalite_{test}_holm"] < 0.05)
controle("4.1 : égalité des cohortes rejetée après Holm pour le seul FN/RN européen (p ajustée = 0.011)",
         significatifs("cohortes") == [("euro", "rn_exp")] and round(principal.loc[("euro", "rn_exp")].p_egalite_cohortes_holm, 3) == 0.011)
controle("4.1 : présidentielles, cohortes 2012 et 2017 différentes avant correction pour l'extrême droite (p = 0.043) et la gauche (p = 0.039)",
         [round(principal.loc[("pres", o)].p_egalite_cohortes, 3) for o in ("far_right_exp", "left_exp")] == [0.043, 0.039])
controle("4.1 : par élection, égalité rejetée après Holm pour la gauche présidentielle (0.049) et le FN/RN européen (0.018)",
         significatifs("elections") == [("euro", "rn_exp"), ("pres", "left_exp")]
         and [round(principal.loc[(t, o)].p_egalite_elections_holm, 3) for t, o in (("pres", "left_exp"), ("euro", "rn_exp"))] == [0.049, 0.018])

etude = lambda typ, o, t: evenement.loc[(typ, o, t)]
controle("4.2 : présidentielles, +0.15 (FN/RN) et −0.01 (gauche) non significatifs à la première élection",
         [round(etude("pres", o, 0).att, 2) for o in ("rn_exp", "left_exp")] == [0.15, -0.01] and etude("pres", "rn_exp", 0).p >= 0.05 and etude("pres", "left_exp", 0).p >= 0.05)
controle("4.2 : présidentielles, +0.44 (FN/RN) et −0.56 (gauche) significatifs à l'élection suivante",
         [round(etude("pres", o, 1).att, 2) for o in ("rn_exp", "left_exp")] == [0.44, -0.56] and etude("pres", "rn_exp", 1).p < 0.05 and etude("pres", "left_exp", 1).p < 0.05)
fn = etude("pres", "rn_exp", 1)
controle("4.2 : tendance prolongée, seul l'écart FN/RN reste significatif : +0.53 [+0.09 ; +0.98]",
         [round(fn.tendance_att, 2), round(fn.tendance_ic_bas, 2), round(fn.tendance_ic_haut, 2)] == [0.53, 0.09, 0.98] and etude("pres", "left_exp", 1).tendance_ic_bas < 0 < etude("pres", "left_exp", 1).tendance_ic_haut)
cellule = lambda comparaison, o, cohorte, election: round(cellules.loc[(comparaison, "pres", o, cohorte, election)].att, 2)
controle("4.2 : cohorte 2017 en 2022, +0.65 (FN/RN) et −0.74 (gauche)", [cellule("A", "rn_exp", 2017, 2022), cellule("A", "left_exp", 2017, 2022)] == [0.65, -0.74])
controle("4.2 : cohorte 2022, FN/RN +1.1 point et gauche −0.7 point de plus entre 2002 et 2017",
         [round(-cellules.loc[("A", "pres", o, 2022, 2002)].att, 1) for o in ("rn_exp", "left_exp")] == [1.1, -0.7])
controle("4.2 : cohorte 2017 en 2017, comparaison B : +0.06 au lieu de +0.30 (FN/RN), +0.02 au lieu de −0.26 (gauche)",
         [cellule("B", "rn_exp", 2017, 2017), cellule("A", "rn_exp", 2017, 2017), cellule("B", "left_exp", 2017, 2017), cellule("A", "left_exp", 2017, 2017)] == [0.06, 0.30, 0.02, -0.26])
controle("4.2 : comparaison B, pré-tendance FN/RN de la cohorte 2017 rejetée (p = 0.007)", round(cohortes.loc[("pres", "rn_exp", 2017)].pretendances_B, 3) == 0.007)
droite = {}
for o in ("left_exp", "rn_exp"):
    pente, constante = np.polyfit([-3.0, -2.0, -1.0], [etude("euro", o, -3).att, etude("euro", o, -2).att, 0.0], 1)
    droite[o] = [round(etude("euro", o, 0).att, 2), round(constante, 2)]
controle("4.2 : européennes, gauche −0.31 sur la droite (−0.33), FN/RN +0.39 au-dessus de la droite (+0.21)", droite == {"left_exp": [-0.31, -0.33], "rn_exp": [0.39, 0.21]})
fn = etude("euro", "rn_exp", 0)
controle("4.2 : européennes, FN/RN avec tendance prolongée +0.16 [−0.24 ; +0.56]", [round(fn.tendance_att, 2), round(fn.tendance_ic_bas, 2), round(fn.tendance_ic_haut, 2)] == [0.16, -0.24, 0.56])
fn = cohortes.loc[("euro", "rn_exp", 2019)]
controle("4.2 : européennes 2019, comparaison B : FN/RN +0.54, pré-tendance p = 0.83", [round(fn.att_B, 2), round(fn.pretendances_B, 2)] == [0.54, 0.83])
rejets = cohortes.xs(2022, level="cohorte").xs("pres", level="type").pretendances < 0.05
controle("Annexe B : cohorte 2022, pré-tendances rejetées pour 4 résultats sur 5 (pas l'abstention)", rejets.sum() == 4 and not rejets["abst"])

for nom, ok in controles:
    print(("OK     " if ok else "ÉCART  ") + nom)
ecarts_article = [nom for nom, ok in controles if not ok]
print(f"\n{len(controles)} contrôles, {len(ecarts_article)} écart(s)")
sys.exit(1 if ecarts_article else 0)
