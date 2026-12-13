from pathlib import Path

import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
RAW = PROJ / "data" / "raw"
PROC = PROJ / "data" / "processed"
TABLES = PROJ / "output" / "tables"
FIGURES = PROJ / "output" / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def communes_exclues(analyse):
    e = pd.read_excel(PROJ / "config" / "communes_exclues.xlsx", dtype=str)
    return e[e.analyses.str.contains(analyse)].COM.tolist()


def lire_table(nom):
    return pd.read_csv(TABLES / nom, sep=";", decimal=",", encoding="utf-8-sig")


def ecrire_table(table, nom):
    table.to_csv(TABLES / nom, index=False, sep=";", decimal=",", encoding="utf-8-sig")
