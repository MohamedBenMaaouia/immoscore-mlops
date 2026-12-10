"""Etape 3 : entrainer le modele sur le jeu d'entrainement."""
import pickle
from pathlib import Path

import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

DOSSIER = Path("data/split")
SORTIE = Path("models/model.pkl")


def charger_params():
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["train"]


def construire(p):
    if p["model"] == "foret_aleatoire":
        return RandomForestRegressor(random_state=p["seed"])
    return LinearRegression()


def entrainer(X, y, p):
    return construire(p).fit(X, y)


def main():
    X = pd.read_csv(DOSSIER / "X_train.csv")
    y = pd.read_csv(DOSSIER / "y_train.csv").squeeze("columns")
    p = charger_params()
    modele = entrainer(X, y, p)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(SORTIE, "wb") as f:
        pickle.dump(modele, f)
    print(f"Modele {p['model']} sauvegarde dans {SORTIE}")


if __name__ == "__main__":
    main()
