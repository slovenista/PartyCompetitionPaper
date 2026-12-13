import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROC, communes_exclues, ecrire_table

RESULTATS = ["far_right_exp", "rn_exp", "left_exp", "radical_left_exp", "abst"]
ELECTIONS = {"pres": [2002, 2007, 2012, 2017, 2022], "euro": [2004, 2009, 2014, 2019]}
MILLESIME = {2007: 2007, 2009: 2009, 2012: 2012, 2014: 2014, 2017: 2017, 2019: 2019, 2022: 2021}
INDICES = ["A_pres", "O_pres", "V_pres", "A_log2", "S_2sfca", "S_propre", "S_voisins", "apl", "gp"]

millesimes = pd.read_parquet(PROC / "com2021_millesimes.parquet")
communes = pd.read_parquet(PROC / "com2021.parquet").set_index("COM")
elections = pd.read_parquet(PROC / "com2021_elections.parquet")
elections = elections[~elections.COM.isin(communes_exclues("B"))]
indices = {c: millesimes.pivot(index="COM", columns="millesime", values=c) for c in INDICES}

lignes = []


def estimer(typ, resultat, nom, d, x, lag):
    for y, suffixe in (("dy_" + resultat, ""), ("dylag_" + resultat, " : pré-tendance")):
        echantillon = d.dropna(subset=[y, lag] + x).copy()
        echantillon["decile"] = pd.qcut(echantillon[lag].rank(method="first"), 10, labels=False)
        modele = pf.feols(f"{y} ~ {' + '.join(x)} + C(decile) | dep:annee", echantillon, vcov={"CRV1": "BV2012"})
        p_egalite = np.nan
        if len(x) > 1:
            i = [list(modele._coefnames).index(v) for v in x]
            b = modele._beta_hat[i]
            V = modele._vcov[np.ix_(i, i)]
            R = np.hstack([-np.ones((len(x) - 1, 1)), np.eye(len(x) - 1)])
            p_egalite = stats.chi2.sf((R @ b) @ np.linalg.solve(R @ V @ R.T, R @ b), len(x) - 1)
        for v in x:
            coef, se = modele.coef()[v], modele.se()[v]
            lignes.append({"type": typ, "resultat": resultat, "spec": nom + suffixe, "variable": v,
                           "att": coef, "se": se, "ic_bas": coef - 1.96 * se, "ic_haut": coef + 1.96 * se,
                           "p": 2 * stats.norm.sf(abs(coef / se)), "p_egalite": p_egalite,
                           "observations": modele._N, "sd_dx": echantillon[v].std()})


for typ, annees in ELECTIONS.items():
    votes = {o: elections[elections.type == typ].pivot(index="COM", columns="annee", values=o) for o in RESULTATS}
    tableaux = []
    for k in range(2, len(annees)):
        avant, apres = annees[k - 1], annees[k]
        d = pd.DataFrame(index=indices["A_pres"].index)
        d["annee"] = apres
        d["traverse_2012"] = MILLESIME[avant] < 2012 <= MILLESIME[apres]
        for c in INDICES:
            d["d_" + c] = indices[c][MILLESIME[apres]] - indices[c][MILLESIME[avant]]
            d["lag_" + c] = indices[c][MILLESIME[avant]]
        for o in RESULTATS:
            vote = votes[o].reindex(d.index)
            d["dy_" + o] = vote[apres] - vote[avant]
            d["dylag_" + o] = vote[avant] - vote[annees[k - 2]]
        tableaux.append(d.reset_index())
    d = pd.concat(tableaux, ignore_index=True)
    d = d.join(communes[["dep", "BV2012"]], on="COM").dropna(subset=["dep", "BV2012"])

    intervalles = []
    for annee in annees[2:]:
        d[f"dA_{annee}"] = d.d_A_pres * (d.annee == annee)
        intervalles.append(f"dA_{annee}")
    sans_2012 = d[~d.traverse_2012]

    for o in RESULTATS:
        estimer(typ, o, "proximité", d, ["d_A_pres"], "lag_A_pres")
        estimer(typ, o, "par intervalle", d, intervalles, "lag_A_pres")
        estimer(typ, o, "décomposition", d, ["d_O_pres", "d_V_pres"], "lag_A_pres")
        estimer(typ, o, "voisines, nombre de généralistes inchangé", d[d.d_gp == 0], ["d_V_pres"], "lag_A_pres")
        estimer(typ, o, "proximité, intervalles du 2SFCA", sans_2012, ["d_A_pres"], "lag_A_pres")
        estimer(typ, o, "2SFCA", sans_2012, ["d_S_2sfca"], "lag_S_2sfca")
        estimer(typ, o, "2SFCA, décomposition", sans_2012, ["d_S_propre", "d_S_voisins"], "lag_S_2sfca")
        estimer(typ, o, "log2", sans_2012, ["d_A_log2"], "lag_A_log2")
        if typ == "pres":
            estimer(typ, o, "APL", d, ["d_apl"], "lag_apl")

b = pd.DataFrame(lignes)
ecrire_table(b, "analyse_B.csv")

b = b.set_index(["spec", "type", "resultat", "variable"])
tableau = []
for bloc, suffixe in (("Association", ""), ("Pre-trend", " : pré-tendance")):
    for o, nom in zip(RESULTATS, ["Far right", "FN/RN", "Left", "Radical left", "Abstention"]):
        ligne = {"Estimate": bloc, "Outcome": nom}
        for typ, election in (("pres", "Presidential"), ("euro", "European")):
            for v, composante in (("d_S_propre", "own"), ("d_S_voisins", "neighbours")):
                r = b.loc[("2SFCA, décomposition" + suffixe, typ, o, v)]
                ligne[f"{election}: {composante}"] = f"{-r.att:+.3f}{'*' if r.p < 0.05 else ''} ({r.se:.3f})"
            ligne[f"{election}: p (equality)"] = f"{r.p_egalite:.3f}"
        tableau.append(ligne)
ecrire_table(pd.DataFrame(tableau), "tableau_E_decomposition_S.csv")
