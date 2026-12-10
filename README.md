# SmartDelivery ML

Prototype d'aide a la decision logistique pour la prediction du risque de retard des livraisons e-commerce avant expedition.

> **Cadre d'usage :** Le modele assiste le responsable logistique ; il ne decide pas a sa place. Les donnees `data/livraisons.csv` etant synthetiques (n = 2 000), elles ne permettent pas de conclure a la performance sur des livraisons reelles.

## Structure du depot

```text
.
├── app.py                     # Interface web Flask d'aide a la decision (9 entrees)
├── requirements.txt           # Dependances Python epinglees
├── CHANGELOG.md               # Journal des versions et evolutions
├── .gitignore                 # Exclusions Git
├── data/
│   └── livraisons.csv         # Jeu de donnees synthetique (2 000 lignes, 11 colonnes)
├── models/
│   ├── pipeline.joblib        # Pipeline scikit-learn entraine et serialise
│   └── evaluation_metrics.json# Resultats CV et test final mesures
├── notebooks/
│   ├── entrainement.ipynb     # Notebook d'audit, entrainement et evaluation
│   └── prediction.ipynb       # Notebook d'inference unitaire et test contrat
├── src/
│   ├── config.py              # Constantes, colonnes, bornes et seuil (0.5)
│   ├── validation.py          # Controle des types, plages, categories et champs interdits
│   ├── train.py               # Entrainement, CV 5-fold, evaluation test et figures
│   └── predictor.py           # Chargement Joblib et prediction unitaire
├── tests/
│   └── test_smartdelivery.py  # Tests automatises T01 a T05 + cas limites
└── docs/
    ├── 01_besoins.pdf         # Rendu 1 : Analyse des besoins et exigences
    ├── 02_specifications_V1.pdf# Rendu 2 : Specifications techniques V1
    ├── 02_specifications_V2.pdf# Rendu 7 : Specifications mises a jour V2
    ├── 03_modelisation.pdf    # Rendu 3 : BPMN AS-IS/TO-BE, UML et architecture
    ├── rapport_evaluation.pdf # Rendu 4 : Evaluation ML et recherche Kaggle
    ├── Guide_installation.md  # Rendu 5 : Guide d'installation et maintenance
    ├── Model_Card.md          # Rendu 5 : Fiche technique du modele
    ├── Manuel_utilisateur.pdf # Rendu 5 : Manuel metier avec captures reelles
    ├── rapport_validation.md  # Rendu 6 : Resultats des tests T01-T05 et preuves
    ├── journal_versions.md    # Rendu 6 : Journal des versions et gouvernance
    ├── presentation.pdf       # Rendu 7 : Support de presentation (6 diapositives)
    └── figures/               # Graphiques ML et captures d'ecran de l'interface
```

## Demarrage rapide

```bash
pip install -r requirements.txt
python -m src.train
python -m unittest discover -s tests -v
python app.py
```

Ouvrir ensuite `http://127.0.0.1:5000` dans un navigateur.

## Resultats mesures (jeu de test final, n = 400)

- **Modele retenu :** `LogisticRegression` (`solver="liblinear"`, pipeline `ColumnTransformer` + `StandardScaler` + `OneHotEncoder`)
- **Accuracy :** 69,50 % (`0.6950`)
- **Precision (retard) :** 68,21 % (`0.6821`)
- **Recall (retard) :** 63,78 % (`0.6378`)
- **F1 (retard) :** 65,92 % (`0.6592`)
- **AUC-ROC :** `0.7753`
- **Latence unitaire moyenne :** `9.79 ms` (cible < 2 000 ms)
