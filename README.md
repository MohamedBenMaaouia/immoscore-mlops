# immoscore-mlops

ImmoScore — estimation instantanée du prix de vente d'une maison (jeu de données Ames House Prices), industrialisée pas à pas selon les pratiques MLOps.

## Démarrage

1. Cloner le dépôt et installer les dépendances : `pip install -r requirements.txt`
2. Télécharger `train.csv` depuis la compétition Kaggle *House Prices - Advanced Regression Techniques*
3. Le renommer et le placer dans `data/raw/data.csv` — ce fichier n'est jamais commité
4. Ouvrir `notebooks/house_prices_poc.ipynb`

## Structure

```
data/raw/      données brutes (ignorées par Git)
notebooks/     exploration uniquement
```

## Règle de promotion

Un modèle n'est promu (`@champion`) que s'il respecte les deux conditions inscrites dans `params.yaml` (bloc `promotion`), vérifiées par `pytest` :

1. **Non-régression** — RMSE de test ≤ `rmse_max` (44 000 $).
2. **Pas de mémorisation** — écart RMSE test − train ≤ `ecart_train_test_max` (7 000 $).

On regarde l'écart d'abord, le RMSE de test ensuite parmi les modèles qui passent. Si aucun ne passe, on ne promeut rien.

Le modèle en service se charge par son nom et son alias, jamais par un chemin de fichier : `models:/immoscore-price-estimator@champion`.
