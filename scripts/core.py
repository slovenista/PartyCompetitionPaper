import numpy as np
import pandas as pd
from differences import ATTgt
from scipy import stats
from scipy.optimize import linprog

from common import PROC, RAW

RESULTATS = ["far_right_exp", "rn_exp", "left_exp", "radical_left_exp", "abst"]
COHORTES_PRINCIPALES = {"pres": (2012, 2017), "euro": (2009, 2014, 2019)}
COVARIABLES = ["log_pop_2006", "part_65p_2006", "part_immigres_2006", "dens7", "rural", "fn_exp_2002", "abst_2002", "log_n_gp_2007"]
MILLESIME = {2007: 2007, 2009: 2009, 2012: 2012, 2014: 2014, 2017: 2017, 2019: 2019, 2022: 2021}
ARRONDISSEMENTS = {"751": "75056", "693": "69123", "132": "13055"}

gp = pd.read_parquet(PROC / "com2021_millesimes.parquet").pivot(index="COM", columns="millesime", values="gp")
fermetures = pd.read_parquet(PROC / "analyse_A_communes.parquet").set_index("COM").G
mouvements = pd.read_csv(RAW / "cog/cog_mouvements_communes_2026.csv", dtype=str)
mouvements = mouvements[(mouvements.DATE_EFF > "2021-01-01") & (mouvements.COM_AV != mouvements.COM_AP)]
modifiees = set(mouvements.COM_AV) | set(mouvements.COM_AP)
changements_de_code = mouvements[mouvements.MOD == "50"]
bpe = pd.read_parquet(RAW / "bpe/bpe_2025.parquet", columns=["TYPEQU", "DEPCOM"])
bpe = bpe[(bpe.TYPEQU == "D265") & ~bpe.DEPCOM.str.startswith(("97", "98"))]
code = bpe.DEPCOM.replace(dict(zip(changements_de_code.COM_AP, changements_de_code.COM_AV)))
code = code.str[:3].map(ARRONDISSEMENTS).fillna(code)
gp[2025] = code.value_counts().reindex(gp.index).fillna(0)


def panel(typ, resultat, echantillon="principal", covariables=COVARIABLES, pan=None):
    if pan is None:
        pan = pd.read_parquet(PROC / "analyse_A_panels.parquet", filters=[("type", "==", typ)])
    if echantillon == "principal":
        pan = pan[pan.a_risque & pan.soutien_commun.fillna(False)]
    disponible = pan.groupby("annee")[resultat].apply(lambda v: v.notna().any())
    pan = pan[pan.annee.isin(disponible[disponible].index)]
    annees = sorted(pan.annee.unique())
    indice = {a: i + 1 for i, a in enumerate(annees)}
    d = pan[["COM", "annee", "cohorte", resultat] + covariables + ["BV2012", "retour_medecin", "incertain_2022"]].copy()
    d = d.dropna(subset=[resultat] + covariables)
    d["incertain_2022"] = d.incertain_2022.fillna(False).astype(bool)
    n = d.groupby("COM").annee.transform("nunique")
    if 2022 in annees:
        a_2022 = d.groupby("COM").annee.transform(lambda a: (a == 2022).any())
        complet = np.where(d.incertain_2022, (n == len(annees) - 1) & ~a_2022, n == len(annees))
    else:
        complet = n == len(annees)
    d = d[complet]
    d["t"] = d.annee.map(indice)
    d["g"] = d.cohorte.map(indice).fillna(0).astype(int)
    d["y"] = d[resultat]
    d = d[d.g != 1]
    return renumeroter(d), covariables, [int(a) for a in annees]


def renumeroter(d):
    d = d.sort_values(["COM", "t"]).copy()
    d["id"] = pd.factorize(d.COM, sort=True)[0]
    return d.reset_index(drop=True)


class Cellules:
    def __init__(self, d, covariables, annees, base="varying", temoins="not_yet_treated", anticipation=0, poids=None, methode="dr"):
        d = d.copy()
        colonnes = ["id", "t", "g", "y"] + list(covariables)
        if poids is not None:
            d["w_"] = d.COM.map(poids).astype(float)
            colonnes.append("w_")
        donnees = d[colonnes].assign(g=d.g.replace(0, np.nan)).set_index(["id", "t"])
        m = ATTgt(data=donnees, cohort_column="g", base_period=base, anticipation=anticipation)
        m.fit("y ~ " + (" + ".join(covariables) if covariables else "1"), est_method=methode, control_group=temoins, progress_bar=False,
              weights_column="w_" if poids is not None else None, as_repeated_cross_section=False)
        u = d.drop_duplicates("id").sort_values("id")
        self.G, self.com, self.bv = u.g.values, u.COM.values, u.BV2012.values
        self.w = u.w_.values if poids is not None else np.ones(len(u))
        self.cellules = []
        for c in m._result_dict["full_sample"]["ATTgt_ntl"]:
            if np.isnan(c.ATT) or c.influence_func is None or int(c.time) == int(c.base_period):
                continue
            g, t = int(c.cohort), int(c.time)
            psi = c.influence_func.toarray().ravel() / c.n_total
            self.cellules.append({"g": g, "t": t, "e": t - g, "att": float(c.ATT), "psi": psi, "cohorte": annees[g - 1], "election": annees[t - 1]})

    def choisir(self, cohortes, e=None, election=None):
        choix = [c for c in self.cellules if c["cohorte"] in cohortes]
        if e is not None:
            choix = [c for c in choix if c["e"] == e]
        if election is not None:
            choix = [c for c in choix if c["e"] >= 0 and c["election"] == election]
        return choix

    def combiner(self, cellules):
        p = {g: self.w[self.G == g].sum() / self.w.sum() for g in {c["g"] for c in cellules}}
        pk = np.array([p[c["g"]] for c in cellules])
        S = pk.sum()
        a = np.array([c["att"] for c in cellules])
        att = float(pk @ a / S)
        psi = sum(pk_ / S * c["psi"] for pk_, c in zip(pk, cellules))
        for c, a_ in zip(cellules, a):
            psi = psi + (a_ - att) / S * self.w * ((self.G == c["g"]) - p[c["g"]]) / self.w.sum()
        return att, psi

    def erreur_type(self, psi, grappe="commune"):
        if grappe == "bassin de vie":
            psi = pd.Series(psi).groupby(self.bv).sum()
        return float(np.sqrt((psi ** 2).sum()))

    def effet(self, cellules, grappe="commune"):
        att, psi = self.combiner(cellules)
        return att, self.erreur_type(psi, grappe)

    def par_temps(self, cohortes):
        return {e: self.combiner(self.choisir(cohortes, e=e)) for e in sorted({c["e"] for c in self.choisir(cohortes)})}

    def par_election(self, cohortes):
        return {a: self.combiner(self.choisir(cohortes, election=a)) for a in sorted({c["election"] for c in self.choisir(cohortes) if c["e"] >= 0})}

    def pretendances(self, cohortes):
        avant = [c for c in self.choisir(cohortes) if c["e"] <= -2 and np.abs(c["psi"]).sum() > 0]
        if not avant:
            return np.nan
        P = np.column_stack([c["psi"] for c in avant])
        a = np.array([c["att"] for c in avant])
        return float(stats.chi2.sf(a @ np.linalg.pinv(P.T @ P) @ a, len(avant)))


def ligne(att, se, **colonnes):
    return {**colonnes, "att": att, "se": se, "ic_bas": att - 1.96 * se, "ic_haut": att + 1.96 * se, "p": float(2 * stats.norm.sf(abs(att / se)))}


def traitees(d, cohortes, annees):
    g = [annees.index(a) + 1 for a in cohortes]
    return int(d[d.g.isin(g) & (d.t == d.g)].id.nunique())


def futures_fermetures(communes, election):
    liste = []
    for c in communes:
        fermeture = fermetures.get(c, np.nan)
        if gp.at[c, MILLESIME[election]] < 1:
            continue
        if pd.notna(fermeture):
            futur = election != 2022 and fermeture > election
        else:
            futur = c not in modifiees and gp.at[c, 2021] >= 1 and gp.at[c, 2025] == 0 and (gp.at[c, 2024] >= 1 or election != 2022)
        if futur:
            liste.append(c)
    return liste


def comparaison_B(d, covariables, annees, cohorte):
    g = annees.index(cohorte) + 1
    futures = futures_fermetures(d.COM.unique(), cohorte)
    sous = d[(d.g == g) | d.COM.isin(futures)].copy()
    sous = sous[~(sous.COM.isin(futures) & (sous.annee > cohorte))]
    sous.loc[sous.COM.isin(futures), "g"] = 0
    sous = renumeroter(sous)
    vus = sous[(sous.g == 0) & sous.t.isin([g - 1, g])].groupby("id").t.nunique()
    temoins = int((vus == 2).sum())
    if temoins < 100:
        return None, temoins
    return Cellules(sous, covariables, annees, base="universal", temoins="never_treated"), temoins


def polyedres(p, q, Mbar):
    n = p + q + 1
    S = np.zeros((n, p + q))
    for i in range(p):
        S[i, i] = 1
    for j in range(q):
        S[p + 1 + j, p + j] = 1
    T = np.diff(np.eye(n), axis=0) @ S
    avant, apres = T[:p], T[p:]
    liste = []
    for s in range(p):
        for signe in (1, -1):
            lignes = [-(signe * avant[s])]
            for j in range(p):
                if j != s:
                    lignes += [-(signe * avant[s] - avant[j]), -(signe * avant[s] + avant[j])]
            for t in range(q):
                lignes += [apres[t] - Mbar * signe * avant[s], -apres[t] - Mbar * signe * avant[s]]
            liste.append(np.array(lignes))
    return liste


def statistique(Y, X, sig, l, theta0):
    q = X.shape[1]
    r = linprog(np.r_[np.zeros(q), 1.0], A_ub=np.hstack([-X / sig[:, None], -np.ones((X.shape[0], 1))]), b_ub=-Y / sig,
                A_eq=np.r_[l, 0.0][None, :], b_eq=[theta0], bounds=[(None, None)] * (q + 1), method="highs")
    return r.fun if r.status == 0 else np.inf


def contient_zero(beta, Sigma, p, q, l, Mbar, nsim=300, ngrid=121, seed=5):
    rng = np.random.default_rng(seed)
    polys = polyedres(p, q, Mbar)
    seuils = []
    for A in polys:
        SY = A @ Sigma @ A.T
        sig = np.sqrt(np.clip(np.diag(SY), 1e-14, None))
        tirages = rng.multivariate_normal(np.zeros(len(sig)), SY, size=nsim, check_valid="ignore")
        seuils.append(float(np.quantile([statistique(x, A[:, p:], sig, l, 0.0) for x in tirages], 0.95)))
    theta = float(l @ beta[p:])
    se = float(np.sqrt(l @ Sigma[p:, p:] @ l))
    grille = np.linspace(theta - 8 * se - 3 * abs(Mbar) * np.abs(beta[:p]).max(), theta + 8 * se + 3 * abs(Mbar) * np.abs(beta[:p]).max(), ngrid)
    accepte = np.zeros(len(grille), bool)
    for A, seuil in zip(polys, seuils):
        sig = np.sqrt(np.clip(np.diag(A @ Sigma @ A.T), 1e-14, None))
        for i, th in enumerate(grille):
            if not accepte[i] and statistique(A @ beta, A[:, p:], sig, l, th) <= seuil:
                accepte[i] = True
    return bool(accepte[np.argmin(np.abs(grille))])
