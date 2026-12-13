import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROC, communes_exclues

ELECTIONS = {"pres": [2002, 2007, 2012, 2017, 2022], "euro": [2004, 2009, 2014, 2019]}
COVARIABLES = ["log_pop_2006", "part_65p_2006", "part_immigres_2006", "dens7", "rural", "fn_exp_2002", "abst_2002", "log_n_gp_2007"]
AUTRES_COLONNES = ["BV2012", "pop_2006", "far_right_exp_2002"]

covariables = pd.read_parquet(PROC / "com2021.parquet")
covariables["log_n_gp_2007"] = np.log1p(covariables.n_gp_2007)
millesimes = pd.read_parquet(PROC / "com2021_millesimes.parquet")
elections = pd.read_parquet(PROC / "com2021_elections.parquet")

# nombre de généralistes
gp = millesimes.pivot(index="COM", columns="millesime", values="gp")
gp = gp.drop(index=communes_exclues("A"), errors="ignore")
gp = gp[gp[2007] >= 1]

communes = pd.DataFrame(index=gp.index)
communes["n_gp_2007"] = gp[2007]

# fermeture (1er millésime sans généraliste après un millésime avec, confirmée par le millésime suivant)
communes["G"] = np.nan
communes["episode_non_confirme"] = False
for annee in range(2008, 2022):
    suivant = 2024 if annee == 2021 else annee + 1
    absence = (gp[annee] == 0) & (gp[annee - 1] >= 1)
    confirmee = absence & (gp[suivant] == 0)
    communes.loc[confirmee & communes.G.isna(), "G"] = annee
    communes.loc[absence & ~confirmee, "episode_non_confirme"] = True

communes["jamais_traitee"] = (gp.loc[:, 2007:2021] >= 1).all(axis=1)

communes["retour_medecin"] = False
for annee in range(2009, 2022):
    communes.loc[(communes.G < annee) & (gp[annee] >= 1), "retour_medecin"] = True

# statut incertain à la présidentielle 2022
non_traitee = communes.G.isna()
perte = non_traitee & (gp[2021] >= 1) & (gp[2024] == 0)
retour = non_traitee & (gp[2021] == 0) & (gp[2024] >= 1)
communes["incertain_2022"] = perte | retour
communes["incertain_2022_motif"] = ""
communes.loc[perte, "incertain_2022_motif"] = "généraliste en 2021, aucun en 2024"
communes.loc[retour, "incertain_2022_motif"] = "aucun en 2021, un généraliste en 2024"

# communes à risque
seuil = communes.loc[communes.G.notna(), "n_gp_2007"].quantile(0.95)
communes["a_risque"] = communes.n_gp_2007 <= seuil

# cohorte : 1e élection du type à partir de la fermeture
G = communes.G
communes["cohorte_pres"] = np.select([G <= 2012, G <= 2017, G <= 2022], [2012, 2017, 2022], np.nan)
communes["cohorte_euro"] = np.select([G <= 2009, G <= 2014, G <= 2019], [2009, 2014, 2019], np.nan)

panels = []
for typ, annees in ELECTIONS.items():
    el = elections[(elections.type == typ) & elections.annee.isin(annees)]
    nb_elections = el.groupby("COM").annee.nunique()
    s = communes[communes.index.isin(nb_elections[nb_elections == len(annees)].index)].copy()
    s["cohorte"] = s["cohorte_" + typ]

    # score de propension parmi les communes à risque
    risque = s[s.a_risque]
    traitee = risque.cohorte.notna()
    X = StandardScaler().fit_transform(covariables.set_index("COM").loc[risque.index, COVARIABLES])
    score = LogisticRegression(C=1e4, max_iter=2000).fit(X, traitee.astype(int)).predict_proba(X)[:, 1]
    score = pd.Series(score, index=risque.index)
    bas = max(score[traitee].min(), score[~traitee].min())
    haut = min(score[traitee].max(), score[~traitee].max())
    s["soutien_commun"] = ((score >= bas) & (score <= haut)).reindex(s.index)

    s = s.reset_index()[["COM", "cohorte", "a_risque", "soutien_commun", "jamais_traitee", "retour_medecin", "incertain_2022", "n_gp_2007"]]
    pan = el.merge(s, on="COM").merge(covariables[["COM"] + AUTRES_COLONNES + COVARIABLES], on="COM", how="left")
    if typ == "euro":
        pan["incertain_2022"] = False
    pan = pan[~(pan.incertain_2022 & (pan.annee == 2022))]
    panels.append(pan)

communes.reset_index().to_parquet(PROC / "analyse_A_communes.parquet", index=False)
pd.concat(panels, ignore_index=True).to_parquet(PROC / "analyse_A_panels.parquet", index=False)
