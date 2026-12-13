import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import PROC

ALPHA = 1.2
GAMMA = 20

communes = pd.read_parquet(PROC / "com2021.parquet")
millesimes = pd.read_parquet(PROC / "com2021_millesimes.parquet")[["COM", "millesime", "gp", "apl"]]
medecins = millesimes.pivot(index="COM", columns="millesime", values="gp").reindex(communes.COM)
xy = communes[["x", "y"]].to_numpy()
paires = cKDTree(xy).sparse_distance_matrix(cKDTree(xy), GAMMA * 1000.0 * (1 + 1e-9), output_type="ndarray")
poids = ALPHA ** (-paires["v"] / 1000.0)


def somme_ponderee(valeur):
    return np.bincount(paires["i"], weights=valeur[paires["j"]] * poids, minlength=len(communes))


demande = somme_ponderee(communes.pop_2006.fillna(0).to_numpy())

tableaux = []
for annee in range(2007, 2022):
    gp = medecins[annee].to_numpy()
    t = pd.DataFrame({"COM": communes.COM, "millesime": annee, "O_pres": (gp > 0).astype(float)})
    t["A_pres"] = somme_ponderee(t.O_pres.to_numpy())
    t["V_pres"] = t.A_pres - t.O_pres
    t["A_log2"] = somme_ponderee(np.log2(1 + gp))
    t["S_propre"] = gp * 10000 / demande
    t["S_2sfca"] = somme_ponderee(t.S_propre.to_numpy())
    t["S_voisins"] = t.S_2sfca - t.S_propre
    t["dist_gp_km"] = cKDTree(xy[gp > 0]).query(xy)[0] / 1000.0
    tableaux.append(t)

millesimes = millesimes.merge(pd.concat(tableaux, ignore_index=True), on=["COM", "millesime"], how="left")
millesimes.to_parquet(PROC / "com2021_millesimes.parquet", index=False)
