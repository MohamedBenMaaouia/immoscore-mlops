"""Etape 1 : ne garder que les variables numeriques correlees au prix, sans valeur manquante."""
from pathlib import Path

import pandas as pd
import yaml

ENTREE = Path("data/raw/data.csv")
SORTIE = Path("data/processed/dataset.csv")
CIBLE = "SalePrice"


def charger_params():
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["process"]


def preparer(df, seuil):
    num = df.select_dtypes(include="number").drop(columns=["Id"])
    corr = num.corr()[CIBLE].drop(CIBLE).abs()
    retenues = corr[corr > seuil].index.tolist()
    return num[retenues + [CIBLE]].dropna()


def main():
    p = charger_params()
    df = preparer(pd.read_csv(ENTREE), p["corr_threshold"])
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SORTIE, index=False)
    print(f"{SORTIE} : {df.shape[0]} lignes, {df.shape[1] - 1} variables (seuil {p['corr_threshold']})")


if __name__ == "__main__":
    main()
