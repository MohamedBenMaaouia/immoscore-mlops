"""Etape 3 : entrainer le modele sur le jeu d'entrainement."""
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LinearRegression

DOSSIER = Path("data/split")
SORTIE = Path("models/model.pkl")


def entrainer(X, y):
    return LinearRegression().fit(X, y)


def main():
    X = pd.read_csv(DOSSIER / "X_train.csv")
    y = pd.read_csv(DOSSIER / "y_train.csv").squeeze("columns")
    modele = entrainer(X, y)
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    with open(SORTIE, "wb") as f:
        pickle.dump(modele, f)
    print(f"Modele sauvegarde dans {SORTIE}")


if __name__ == "__main__":
    main()
