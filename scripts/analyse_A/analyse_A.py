import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ecrire_table
import core as C

COHORTES = {"pres": (2012, 2017, 2022), "euro": (2009, 2014, 2019)}
MARGES = {"030": 0.3, "050": 0.5, "075": 0.75}
GRILLE_M = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


def test_egalite(effets, psis):
    P = np.column_stack(psis)
    k = len(effets)
    R = np.hstack([-np.ones((k - 1, 1)), np.eye(k - 1)])
    r = R @ np.asarray(effets)
    return float(stats.chi2.sf(float(r @ np.linalg.solve(R @ (P.T @ P) @ R.T, r)), k - 1))


def matrice(temps):
    es = [e for e in temps if e <= -2 or e >= 0]
    P = np.column_stack([temps[e][1] for e in es])
    return es, np.array([temps[e][0] for e in es]), P.T @ P


def point_de_rupture(c, cohortes):
    es, beta, Sigma = matrice(c.par_temps(cohortes))
    p = len([e for e in es if e <= -2])
    l = np.r_[1.0, np.zeros(len(es) - p - 1)]
    for M in GRILLE_M:
        if C.contient_zero(beta, Sigma, p, len(es) - p, l, M):
            return M
    return np.nan


def tendance_prolongee(temps, cible):
    es, beta, Sigma = matrice(temps)
    x = np.array([e + 1.0 for e in es if e <= -2])
    p = len(x)
    a = np.r_[-(cible + 1) * x / (x @ x), [1.0 if e == cible else 0.0 for e in es[p:]]]
    N = np.r_[np.linalg.svd(x[None, :])[2][1:].T, np.zeros((len(es) - p, p - 1))]
    v = a - N @ np.linalg.solve(N.T @ Sigma @ N, N.T @ Sigma @ a)
    att, demi = float(v @ beta), stats.norm.ppf(0.975) * float(np.sqrt(v @ Sigma @ v))
    return att, att - demi, att + demi


principal, cohortes, evenement, cellules = [], [], [], []
for typ in ("pres", "euro"):
    principales = C.COHORTES_PRINCIPALES[typ]
    for o in C.RESULTATS:
        d, cv, annees = C.panel(typ, o)
        c = C.Cellules(d, cv, annees, base="universal")
        n = {a: C.traitees(d, (a,), annees) for a in COHORTES[typ]}
        for x in c.cellules:
            cellules.append(C.ligne(x["att"], c.erreur_type(x["psi"]), comparaison="A", type=typ, resultat=o, cohorte=x["cohorte"], election=x["election"], e=x["e"], traitees=n[x["cohorte"]]))
        temps = c.par_temps(principales)
        for e, (att, psi) in temps.items():
            evenement.append(C.ligne(att, c.erreur_type(psi), type=typ, resultat=o, e=e))
            if e >= 0:
                evenement[-1]["tendance_att"], evenement[-1]["tendance_ic_bas"], evenement[-1]["tendance_ic_haut"] = tendance_prolongee(temps, e)
        b = []
        for a in COHORTES[typ]:
            ligne = C.ligne(*c.effet(c.choisir((a,), e=0)), type=typ, resultat=o, cohorte=a, traitees=n[a], pretendances=c.pretendances((a,)))
            if a in principales and ligne["pretendances"] < 0.05:
                ligne["rupture_M"] = point_de_rupture(c, (a,))
            cB, ligne["temoins_B"] = C.comparaison_B(d, cv, annees, a)
            if cB is not None:
                att, psi = cB.combiner(cB.choisir((a,), e=0))
                ligne.update({"att_B": att, "se_B": cB.erreur_type(psi), "pretendances_B": cB.pretendances((a,))})
                if a in principales:
                    b.append((n[a], att, pd.Series(psi, index=cB.com)))
                for x in cB.cellules:
                    if x["e"] <= 0:
                        cellules.append(C.ligne(x["att"], cB.erreur_type(x["psi"]), comparaison="B", type=typ, resultat=o, cohorte=a, election=x["election"], e=x["e"], traitees=n[a]))
            cohortes.append(ligne)
        ligne = C.ligne(*c.effet(c.choisir(principales, e=0)), type=typ, resultat=o, pretendances=c.pretendances(principales))
        if ligne["pretendances"] < 0.05:
            ligne["rupture_M"] = point_de_rupture(c, principales)
        total = sum(x[0] for x in b)
        communes_B = pd.Index(sorted(set().union(*[set(x[2].index) for x in b])))
        psi_B = sum(x[0] / total * x[2].reindex(communes_B).fillna(0) for x in b)
        ligne.update({"att_B": sum(x[0] / total * x[1] for x in b), "se_B": float(np.sqrt((psi_B ** 2).sum()))})
        t0 = [c.combiner(c.choisir((a,), e=0)) for a in principales]
        elections = list(c.par_election(principales).values())
        ligne["p_egalite_cohortes"] = test_egalite([x[0] for x in t0], [x[1] for x in t0])
        ligne["p_egalite_elections"] = test_egalite([x[0] for x in elections], [x[1] for x in elections])
        principal.append(ligne)
        print(typ, o, flush=True)

principal = pd.DataFrame(principal)
principal["p_holm"] = multipletests(principal.p, method="holm")[1]
principal["p_bh"] = multipletests(principal.p, method="fdr_bh")[1]
principal["ic90_bas"] = principal.att - stats.norm.ppf(0.95) * principal.se
principal["ic90_haut"] = principal.att + stats.norm.ppf(0.95) * principal.se
for nom, marge in MARGES.items():
    principal[f"p_equivalence_{nom}"] = np.maximum(stats.norm.sf((principal.att + marge) / principal.se), stats.norm.cdf((principal.att - marge) / principal.se))
    principal[f"p_equivalence_{nom}_holm"] = multipletests(principal[f"p_equivalence_{nom}"], method="holm")[1]
for test in ("cohortes", "elections"):
    principal[f"p_egalite_{test}_holm"] = multipletests(principal[f"p_egalite_{test}"], method="holm")[1]

d, cv, annees = C.panel("pres", "far_right_exp")
u = d.drop_duplicates("COM").set_index("COM")
equilibre = []
for a in COHORTES["pres"]:
    g = annees.index(a) + 1
    vus = d[d.t.isin([g - 1, g])].groupby("COM").t.nunique()
    temoins = u[((u.g == 0) | (u.g > g)) & u.index.isin(vus[vus == 2].index)]
    jamais = C.fermetures.reindex(temoins.index).isna() & (C.gp[2024].reindex(temoins.index) >= 1) & (C.gp[2025].reindex(temoins.index) >= 1)
    for v in cv:
        x, y = u[u.g == g][v], temoins[v]
        equilibre.append({"cohorte": a, "variable": v, "ecart_standardise": (x.mean() - y.mean()) / np.sqrt((x.var() + y.var()) / 2), "part_jamais_fermes": jamais.mean()})

ecrire_table(principal, "analyse_A_principal.csv")
ecrire_table(pd.DataFrame(cohortes), "analyse_A_cohortes.csv")
ecrire_table(pd.DataFrame(evenement), "analyse_A_evenement.csv")
ecrire_table(pd.DataFrame(cellules), "analyse_A_cellules.csv")
ecrire_table(pd.DataFrame(equilibre), "analyse_A_equilibre.csv")
