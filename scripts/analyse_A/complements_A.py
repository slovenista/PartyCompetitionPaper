import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROC, RAW, ecrire_table, lire_table
import core as C

ELECTIONS = {"pres": [2002, 2007, 2012, 2017, 2022], "euro": [2004, 2009, 2014, 2019]}
VOTES = ["far_right_exp", "rn_exp", "left_exp", "radical_left_exp"]
DEMOGRAPHIE = ["dlog_pop_1999_2006", "dpart_65p_1999_2006"]
COVARIABLES = C.COVARIABLES + DEMOGRAPHIE

communes = pd.read_parquet(PROC / "com2021.parquet").set_index("COM")
panels = pd.read_parquet(PROC / "analyse_A_panels.parquet")
principal = lire_table("analyse_A_principal.csv").set_index(["type", "resultat"])
robustesse = lire_table("analyse_A_robustesse.csv")
mouvements = pd.read_csv(RAW / "cog/cog_mouvements_communes_2026.csv", dtype=str)
avant_2021 = mouvements[(mouvements.TYPECOM_AV == "COM") & (mouvements.COM_AV != mouvements.COM_AP) & (mouvements.DATE_EFF <= "2021-01-01")]
avant_2021 = avant_2021.sort_values("DATE_EFF", kind="stable")


def vers_2021(code):
    if code in communes.index:
        return code
    if code[:3] in C.ARRONDISSEMENTS:
        return C.ARRONDISSEMENTS[code[:3]]
    date = ""
    for _ in range(10):
        suite = avant_2021[(avant_2021.COM_AV == code) & ((avant_2021.DATE_EFF > date) | ((avant_2021.DATE_EFF == date) & (code not in communes.index)))]
        if suite.empty:
            break
        date, code = suite.DATE_EFF.iloc[0], suite.COM_AP.iloc[0]
    return code


traitees = {}
for typ in ELECTIONS:
    d, _, _ = C.panel(typ, "far_right_exp")
    traitees[typ] = d[d.cohorte.isin(C.COHORTES_PRINCIPALES[typ])].COM.unique()

resultats = pd.read_parquet(RAW / "elections/elections_agregees_resultats_generaux.parquet", columns=["id_election", "code_commune", "inscrits", "exprimes"])
resultats = resultats[resultats.id_election.isin([f"{a}_{typ}_t1" for typ, annees in ELECTIONS.items() for a in annees])]
resultats["type"] = resultats.id_election.str[5:9]
resultats["annee"] = resultats.id_election.str[:4].astype(int)
resultats["COM"] = resultats.code_commune.map({c: vers_2021(c) for c in resultats.code_commune.unique()})
resultats = resultats.groupby(["COM", "type", "annee"])[["inscrits", "exprimes"]].sum().reset_index()
panels = panels.merge(resultats, on=["COM", "type", "annee"], how="left")
for o in VOTES:
    panels[o.replace("_exp", "_ins")] = panels[o] * panels.exprimes / panels.inscrits

comptages = []

connues = communes.dropna(subset=["part_immigres_2006", "pop_2006"])
comptages.append({"section": "2.3", "mesure": "France métropolitaine : part d'immigrés pondérée par la population (%)",
                  "valeur": np.average(connues.part_immigres_2006, weights=connues.pop_2006)})
for typ in ELECTIONS:
    t = connues.loc[traitees[typ]]
    comptages.append({"section": "2.3", "type": typ, "mesure": "traitées : part d'immigrés pondérée par la population (%)",
                      "valeur": np.average(t.part_immigres_2006, weights=t.pop_2006)})

votes = pd.read_parquet(PROC / "com2021_elections.parquet")
votes = votes[(votes.type == "pres") & (votes.annee == 2017)].merge(resultats, on=["COM", "type", "annee"]).join(communes.rural, on="COM")
for rural, nom in ((1, "communes rurales (densité 5 à 7)"), (0, "autres communes")):
    v = votes[votes.rural == rural]
    for o in ("rn_exp", "radical_left_exp"):
        comptages.append({"section": "2.3", "type": "pres", "resultat": o, "mesure": f"2017, {nom} : part moyenne pondérée par les inscrits (%)",
                          "valeur": np.average(v[o], weights=v.inscrits)})

sans_2007 = C.gp[C.gp[2007] == 0]
comptages.append({"section": "3.3.1", "mesure": "communes sans généraliste en 2007 qui en ont un dans un millésime 2008-2021",
                  "valeur": (sans_2007.loc[:, 2008:2021] >= 1).any(axis=1).sum()})

for typ in ELECTIONS:
    u = panels[(panels.type == typ) & panels.a_risque].drop_duplicates("COM")
    hors = u[~u.soutien_commun.fillna(False).astype(bool)]
    sans_support = robustesse[(robustesse.type == typ) & (robustesse.verification == "No common-support trimming")].set_index("resultat").att
    comptages.append({"section": "3.3.2", "type": typ, "mesure": "communes retirées par le support commun", "valeur": len(hors)})
    comptages.append({"section": "3.3.2", "type": typ, "mesure": "dont traitées", "valeur": hors.cohorte.notna().sum()})
    comptages.append({"section": "3.3.2", "type": typ, "mesure": "sans support commun : écart absolu maximal avec l'estimation principale (points)",
                      "valeur": (sans_support - principal.loc[typ].att).abs().max()})

t = panels[(panels.type == "euro") & panels.COM.isin(traitees["euro"]) & (panels.annee == panels.cohorte)]
comptages.append({"section": "4.1", "type": "euro", "mesure": "traitées, première élection après la fermeture : ratio moyen exprimés/inscrits (%)",
                  "valeur": (100 * t.exprimes / t.inscrits).mean()})

distances = pd.read_parquet(PROC / "com2021_millesimes.parquet").pivot(index="COM", columns="millesime", values="dist_gp_km")
centres = {}
for annee in range(2008, 2020):
    b = pd.read_parquet(RAW / f"bpe/bpe_{annee}.parquet")
    b.columns = b.columns.str.upper()
    centres[annee] = {vers_2021(c) for c in b[b.TYPEQU == "D108"].DEPCOM}
for typ in ELECTIONS:
    G = C.fermetures[traitees[typ]].astype(int)
    distance = pd.Series([distances.at[c, g] for c, g in G.items()])
    comptages.append({"section": "5", "type": typ, "mesure": "traitées : distance médiane à la commune la plus proche avec un généraliste, millésime de la fermeture (km)",
                      "valeur": distance.median()})
    comptages.append({"section": "5", "type": typ, "mesure": "traitées : part à moins de 10 km (%)", "valeur": 100 * (distance < 10).mean()})
    comptages.append({"section": "5", "type": typ, "mesure": "traitées : part avec un centre de santé (BPE D108), millésime de la fermeture (%)",
                      "valeur": 100 * pd.Series([c in centres[g] for c, g in G.items()]).mean()})

estimations = []
for typ in ELECTIONS:
    principales = C.COHORTES_PRINCIPALES[typ]
    for o in C.RESULTATS:
        resultat = o.replace("_exp", "_ins")
        d, cv, annees = C.panel(typ, resultat, pan=panels[panels.type == typ])
        c = C.Cellules(d, cv, annees, base="universal")
        estimations.append(C.ligne(*c.effet(c.choisir(principales, e=0)), variante="parts des inscrits", type=typ, resultat=resultat, estimation="effet moyen",
                                   pretendances=c.pretendances(principales)))
        if typ == "euro" and o in ("rn_exp", "far_right_exp"):
            for a in principales:
                estimations.append(C.ligne(*c.effet(c.choisir((a,), e=0)), variante="parts des inscrits", type=typ, resultat=resultat, estimation="cohorte",
                                           comparaison="A", cohorte=a, pretendances=c.pretendances((a,))))
                cB, _ = C.comparaison_B(d, cv, annees, a)
                if cB is not None:
                    estimations.append(C.ligne(*cB.effet(cB.choisir((a,), e=0)), variante="parts des inscrits", type=typ, resultat=resultat, estimation="cohorte",
                                               comparaison="B", cohorte=a, pretendances=cB.pretendances((a,))))
        print(typ, resultat, flush=True)

recensement = pd.read_parquet(RAW / "population_1999/pop_sexe_age_quinquennal_1999.parquet")
ages = [c for c in recensement.columns if c.startswith("ageq_rec")]
recensement[ages] = recensement[ages].astype(float)
recensement["pop_1999"] = recensement[ages].sum(axis=1)
recensement["pop_65p_1999"] = recensement[[c for c in ages if int(c[8:10]) >= 14]].sum(axis=1)
recensement["COM"] = (recensement.DR + recensement.CR).map(vers_2021)
recensement = recensement.groupby("COM")[["pop_1999", "pop_65p_1999"]].sum().reindex(communes.index)
sans_1999 = recensement.index[~(recensement.pop_1999 > 0)]
retablissements = mouvements[(mouvements.MOD == "21") & (mouvements.DATE_EFF > "1999-03-08") & (mouvements.DATE_EFF <= "2021-01-01")
                             & mouvements.COM_AP.isin(sans_1999) & (mouvements.COM_AV != mouvements.COM_AP)]
recensement.loc[sorted(set(retablissements.COM_AV.map(vers_2021)) - set(sans_1999))] = np.nan
population_1999 = recensement.pop_1999.where(recensement.pop_1999 > 0)
communes["dlog_pop_1999_2006"] = communes.log_pop_2006 - np.log(population_1999)
communes["dpart_65p_1999_2006"] = communes.part_65p_2006 - 100 * recensement.pop_65p_1999 / population_1999

panels = panels.join(communes[DEMOGRAPHIE], on="COM")
for typ in ELECTIONS:
    principales = C.COHORTES_PRINCIPALES[typ]
    pan = panels[panels.type == typ].copy()
    u = pan[pan.a_risque].drop_duplicates("COM").set_index("COM")
    risque = u.dropna(subset=DEMOGRAPHIE)
    comptages.append({"section": "Annexe D", "type": typ, "mesure": "communes à risque sans données 1999 (exclues)", "valeur": len(u) - len(risque)})
    traitee = risque.cohorte.notna()
    X = StandardScaler().fit_transform(risque[COVARIABLES])
    score = pd.Series(LogisticRegression(C=1e4, max_iter=2000).fit(X, traitee.astype(int)).predict_proba(X)[:, 1], index=risque.index)
    bas = max(score[traitee].min(), score[~traitee].min())
    haut = min(score[traitee].max(), score[~traitee].max())
    pan["soutien_commun"] = pan.COM.map((score >= bas) & (score <= haut))
    for o in C.RESULTATS:
        d, cv, annees = C.panel(typ, o, covariables=COVARIABLES, pan=pan)
        c = C.Cellules(d, cv, annees, base="universal")
        estimations.append(C.ligne(*c.effet(c.choisir(principales, e=0)), variante="covariables 1999-2006", type=typ, resultat=o, estimation="effet moyen",
                                   pretendances=c.pretendances(principales)))
        print(typ, o, flush=True)

comptages = pd.DataFrame(comptages)[["section", "type", "resultat", "mesure", "valeur"]]
estimations = pd.DataFrame(estimations)
moyens = (estimations.variante == "parts des inscrits") & (estimations.estimation == "effet moyen")
estimations.loc[moyens, "p_holm"] = multipletests(estimations.loc[moyens, "p"], method="holm")[1]
estimations = estimations[["variante", "type", "resultat", "estimation", "comparaison", "cohorte", "att", "se", "ic_bas", "ic_haut", "p", "p_holm", "pretendances"]]
ecrire_table(comptages, "complements_A_comptages.csv")
ecrire_table(estimations, "complements_A_estimations.csv")

tableau = []
for o, nom in (("rn_ins", "FN/RN"), ("far_right_ins", "Far right")):
    for cohorte in (2009, 2014, 2019):
        ligne = {"Outcome": nom, "Cohort": cohorte}
        for comparaison in ("A", "B"):
            r = estimations[(estimations.estimation == "cohorte") & (estimations.resultat == o) & (estimations.cohorte == cohorte) & (estimations.comparaison == comparaison)].iloc[0]
            ligne[f"Comparison {comparaison}: estimate (SE)"] = f"{r.att:+.2f} ({r.se:.2f})"
            ligne[f"Comparison {comparaison}: p"] = "<0.001" if r.p < 0.0005 else f"{r.p:.3f}"
            ligne[f"Comparison {comparaison}: pre-trend p"] = "n.a." if pd.isna(r.pretendances) else f"{r.pretendances:.3f}"
        tableau.append(ligne)
ecrire_table(pd.DataFrame(tableau), "tableau_D1_cohortes_inscrits.csv")
