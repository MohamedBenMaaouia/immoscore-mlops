"""Etape 4 : RMSE et R2 sur train et sur test ; l'ecart des RMSE signale le surapprentissage."""
import json
import pickle
import subprocess
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error, r2_score

DOSSIER = Path("data/split")
MODELE = Path("models/model.pkl")
SORTIE = Path("reports/metrics.json")


def lire(nom):
    return pd.read_csv(DOSSIER / f"{nom}.csv")


def mesurer(modele, X, y):
    pred = modele.predict(X)
    return float(np.sqrt(mean_squared_error(y, pred))), float(r2_score(y, pred))


def main():
    with open(MODELE, "rb") as f:
        modele = pickle.load(f)
    rmse_train, r2_train = mesurer(modele, lire("X_train"), lire("y_train").squeeze("columns"))
    rmse_test, r2_test = mesurer(modele, lire("X_test"), lire("y_test").squeeze("columns"))
    metriques = {
        "rmse_train": rmse_train,
        "rmse_test": rmse_test,
        "r2_train": r2_train,
        "r2_test": r2_test,
        "ecart_rmse": rmse_test - rmse_train,
    }
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    SORTIE.write_text(json.dumps(metriques, indent=2), encoding="utf-8")

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
    with mlflow.start_run():
        mlflow.log_params({**params["process"], **params["split"],
                           "model": params["train"]["model"], "train_seed": params["train"]["seed"]})
        mlflow.log_metrics(metriques)
        mlflow.sklearn.log_model(modele, name="model",
                                 registered_model_name="immoscore-price-estimator")
        mlflow.set_tag("git_commit", sha)  # la soudure avec le chapitre 2
        mlflow.log_artifact("dvc.lock")
    for nom, valeur in metriques.items():
        print(f"{nom:<11}: {valeur:,.4f}")


if __name__ == "__main__":
    main()
