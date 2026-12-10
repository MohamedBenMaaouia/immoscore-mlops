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
