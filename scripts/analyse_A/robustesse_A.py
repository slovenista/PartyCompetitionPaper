import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyfixest as pf
from did_multiplegt_dyn import DidMultiplegtDyn
from scipy.optimize import minimize
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROC, RAW, ecrire_table
import core as C

FERMETURES_SIMULTANEES = ["pharmacie_derniere_perdue", "ecole_derniere_perdue", "poste_bureau_derniere_perdue"]

fermees_2012 = set(C.fermetures[C.fermetures == 2012].index)
fermees = set(C.fermetures.dropna().index)
elections = pd.read_parquet(PROC / "com2021_elections.parquet")
panels = {t: pd.read_parquet(PROC / "analyse_A_panels.parquet", filters=[("type", "==", t)]) for t in ("pres", "euro")}

contours = json.load(open(RAW / "contours_communes/communes-50m-2021.geojson", encoding="utf-8"))
sommets = {}


def parcourir(x, code):
    if isinstance(x[0], (int, float)):
        sommets.setdefault((round(x[0], 5), round(x[1], 5)), set()).add(code)
    else:
        for y in x:
            parcourir(y, code)


for commune in contours["features"]:
    parcourir(commune["geometry"]["coordinates"], commune["properties"]["code"])
voisines = set()
for codes in sommets.values():
    if len(codes) > 1 and codes & fermees:
        voisines |= codes
voisines -= fermees


def incertaine_v2(commune):
    return bool(C.gp.at[commune, 2021] == 0 and C.gp.at[commune, 2024] >= 1)


def traitee_sans_medecin(d):
    retour = {}
    for commune, cohorte in d.drop_duplicates("COM")[["COM", "cohorte"]].dropna().values:
        for a in sorted(d.annee.unique()):
            if a >= cohorte and a in C.MILLESIME and C.gp.at[commune, C.MILLESIME[a]] >= 1:
                retour[commune] = a
                break
    retour = d.COM.map(retour)
    d = d.assign(retour_precoce=(retour == d.cohorte).fillna(False).astype(bool))
    d = d[~(retour.notna() & (d.annee >= retour))]
    incertaine = d.cohorte.notna() & d.COM.map(incertaine_v2)
    d = d[~(incertaine & (d.annee == 2022))].copy()
    d.loc[d.retour_precoce | (incertaine & (d.cohorte == 2022)), "g"] = 0
    return C.renumeroter(d)


def poids_entropie(d, cv, annees, cohortes):
    tendances = {}
    for v in ("far_right_exp", "left_exp", "abst"):
        w = elections[elections.type == "pres"].pivot(index="COM", columns="annee", values=v)
        tendances["d_" + v] = w[2007] - w[2002]
    u = d.drop_duplicates("COM").set_index("COM")
    X = u[cv].join(pd.DataFrame(tendances), how="left")
    X = X.fillna(X.mean())
    T = u.g.isin([annees.index(a) + 1 for a in cohortes])
    Z = ((X - X[T].mean()) / X.std()).values[~T.values]
    r = minimize(lambda l: (logsumexp(Z @ l), np.exp(Z @ l - logsumexp(Z @ l)) @ Z), np.zeros(Z.shape[1]), jac=True, method="BFGS", options={"maxiter": 500, "gtol": 1e-9})
    poids = pd.Series(1.0, index=u.index)
    poids[~T] = np.exp(Z @ r.x - logsumexp(Z @ r.x)) * (~T).sum()
    return poids.to_dict()


def imputation(d, cv, annees, cohortes, indicateurs=()):
    garder = [annees.index(a) + 1 for a in cohortes]
    autres = (d.g > 0) & ~d.g.isin(garder)
    d = d[~(autres & (d.t >= d.g))].copy()
    d.loc[(d.g > 0) & ~d.g.isin(garder), "g"] = 0
    d["D"] = ((d.g > 0) & (d.t >= d.g)).astype(int)
    d = d[d.groupby("id").D.transform(lambda s: (s == 0).sum()) >= 2]
    d["rel"] = np.where(d.g > 0, d.t - d.g, -1).astype(float)
    premiere_etape = "~ " + " + ".join([f"i(t, {c}, ref=1)" for c in cv] + list(indicateurs)) + " | id + t"
    r = pf.did2s(d, yname="y", first_stage=premiere_etape, second_stage="~ i(rel, ref=-1.0)", treatment="D", cluster="id").tidy()
    r = r[[str(k).split("::")[-1] == "0.0" for k in r.index]].iloc[0]
    return float(r["Estimate"]), float(r["Std. Error"])


def chaisemartin(d, typ, annees):
    d = d.copy()
    d["D"] = [0 if a < 2007 else int(C.gp.at[c, C.MILLESIME[a]] == 0) for c, a in zip(d.COM, d.annee)]
    if typ == "pres":
        d = d[~((d.g == annees.index(2022) + 1) & (d.annee == 2022))]
        d = d[~(d.cohorte.notna() & d.COM.map(incertaine_v2) & (d.annee == 2022))]
    r = DidMultiplegtDyn(df=pl.from_pandas(d[["id", "t", "y", "D"]]), outcome="y", group="id", time="t", treatment="D", effects=2, placebo=1, cluster="id",
                         controls=None, trends_nonparam=None)
    r.fit()
    with contextlib.redirect_stdout(io.StringIO()):
        t = r.summary()
    t = t[t.Block == "Effect_1"].iloc[0]
    return t.Estimate, t.SE


lignes = []
for typ in ("pres", "euro"):
    cohortes = C.COHORTES_PRINCIPALES[typ]
    d, cv, annees = C.panel(typ, "far_right_exp")
    poids = poids_entropie(d, cv, annees, cohortes)
    p = panels[typ]
    exclues = set(p[(p[FERMETURES_SIMULTANEES] == 1).any(axis=1)].COM)
    cumul = p.sort_values("annee")[["COM", "annee"] + FERMETURES_SIMULTANEES].copy()
    indicateurs = ["pharmacie_cum", "ecole_cum", "poste_cum"]
    for v, i in zip(FERMETURES_SIMULTANEES, indicateurs):
        cumul[i] = cumul[v].fillna(0).groupby(cumul.COM).cummax()
    for o in C.RESULTATS:
        d, cv, annees = C.panel(typ, o)

        def ajouter(verification, att, se):
            lignes.append(C.ligne(att, se, type=typ, resultat=o, verification=verification))

        def estimer(verification, donnees, covariables=cv, an=annees, **options):
            c = C.Cellules(C.renumeroter(donnees), covariables, an, base="universal", **options)
            ajouter(verification, *c.effet(c.choisir(cohortes, e=0)))

        c = C.Cellules(d, cv, annees, base="universal")
        ajouter("Clustering by bassin de vie", *c.effet(c.choisir(cohortes, e=0), grappe="bassin de vie"))
        c = C.Cellules(d, cv, annees)
        ajouter("Placebo", *c.effet(c.choisir(cohortes, e=-1)))
        estimer("Entropy balancing", d, poids=poids)
        ajouter("Imputation (Borusyak, Jaravel and Spiess)", *imputation(d, cv, annees, cohortes))
        estimer("No common-support trimming", *C.panel(typ, o, "complet"))
        estimer("Never-treated controls only", d, temoins="never_treated")
        estimer("No covariates", d, [], methode="reg")
        estimer("Excluding communes where a GP returns", d[~d.retour_medecin.fillna(False)])
        estimer("One election of anticipation", d[(d.g == 0) | (d.g >= 3)], anticipation=1)
        estimer("Excluding adjacent controls", d[~(d.COM.isin(voisines) & (d.g == 0))])
        estimer("Simultaneous closures: communes excluded", d[~d.COM.isin(exclues)])
        avec = d.merge(cumul[["COM", "annee"] + indicateurs], on=["COM", "annee"], how="left").fillna({i: 0 for i in indicateurs})
        ajouter("Simultaneous closures: indicators", *imputation(avec, cv, annees, cohortes, indicateurs))
        estimer("Excluding 2012-vintage closures", d[~d.COM.isin(fermees_2012)])
        estimer("Treated only while no GP", traitee_sans_medecin(d))
        ajouter("de Chaisemartin–D'Haultfœuille", *chaisemartin(d, typ, annees))
        print(typ, o, flush=True)

ecrire_table(pd.DataFrame(lignes), "analyse_A_robustesse.csv")
