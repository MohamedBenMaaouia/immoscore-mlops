import json

import yaml

m = json.load(open("reports/metrics.json", encoding="utf-8"))  # ce que le pipeline vient d'ecrire
p = yaml.safe_load(open("params.yaml", encoding="utf-8"))["promotion"]


def test_non_regression():
    assert m["rmse_test"] <= p["rmse_max"]


def test_pas_de_memorisation():
    assert m["ecart_rmse"] <= p["ecart_train_test_max"]
