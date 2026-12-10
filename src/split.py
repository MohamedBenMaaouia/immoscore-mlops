"""Etape 2 : decoupage train/test stratifie sur des tranches de la cible."""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ENTREE = Path("data/processed/dataset.csv")
DOSSIER = Path("data/split")
CIBLE = "SalePrice"


def charger_params():
    with open("params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["split"]


def decouper(df, test_size, n_bins, seed):
    X, y = df.drop(columns=[CIBLE]), df[CIBLE]
    tranches = pd.qcut(y, q=n_bins, labels=False)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=tranches)


def main():
    p = charger_params()
    X_train, X_test, y_train, y_test = decouper(pd.read_csv(ENTREE), p["test_size"], p["n_bins"], p["seed"])
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for nom, d in {"X_train": X_train, "X_test": X_test, "y_train": y_train, "y_test": y_test}.items():
        d.to_csv(DOSSIER / f"{nom}.csv", index=False)
    print(f"train : {len(X_train)} lignes | test : {len(X_test)} lignes "
          f"(test_size {p['test_size']}, n_bins {p['n_bins']}, seed {p['seed']})")


if __name__ == "__main__":
    main()
