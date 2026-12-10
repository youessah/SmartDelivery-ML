# CHANGELOG - SmartDelivery ML

Toutes les evolutions notables du projet sont consignees dans ce fichier.

## [1.1.0] - 2026-12-10
### Ajoute
- Specifications techniques V2 (`docs/02_specifications_V2.pdf`) integrant les scores reels mesures sur le test final (`n=400`), l'analyse des ecarts par rapport aux cibles pedagogiques (Recall >= 75 %, F1 >= 70 %) et les pistes d'amelioration (ponderation `class_weight="balanced"`, calibration et ajustement de seuil).
- Support de presentation en 6 diapositives (`docs/presentation.pdf`).
- Mode demo par parametre URL (`?exemple=risque|nominal|invalide`) dans `app.py` pour faciliter les demonstrations et captures reproductibles.

### Modifie
- Mise a jour du contrat et de la matrice de tracabilite avec les preuves de tests automatises (`tests/test_smartdelivery.py`).

## [1.0.0] - 2026-12-10
### Ajoute
- Structure complete du projet (`data/`, `notebooks/`, `models/`, `src/`, `docs/`, `tests/`), `requirements.txt`, `.gitignore` et `README.md`.
- Analyse des besoins (`docs/01_besoins.pdf`), specifications techniques V1 (`docs/02_specifications_V1.pdf`) et modelisation BPMN/UML/architecture (`docs/03_modelisation.pdf`).
- Pipeline scikit-learn (`src/train.py`, `notebooks/entrainement.ipynb`) et modele serialise (`models/pipeline.joblib`).
- Service de validation et d'inference (`src/validation.py`, `src/predictor.py`), interface web Flask (`app.py`) et notebook de prediction (`notebooks/prediction.ipynb`).
- Suite de tests T01 a T05 (`tests/test_smartdelivery.py`) et rapport de validation (`docs/rapport_validation.md`).
- Rapport d'evaluation ML + veille Kaggle (`docs/rapport_evaluation.pdf`), guide d'installation (`docs/Guide_installation.md`), fiche modele (`docs/Model_Card.md`) et manuel utilisateur illustre (`docs/Manuel_utilisateur.pdf`).
