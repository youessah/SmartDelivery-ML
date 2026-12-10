# Rapport de validation — SmartDelivery ML

**Date :** 2026-12-10  
**Version evaluee :** 1.1.0  
**Suite automatisee :** `tests/test_smartdelivery.py` (`python -m unittest discover -s tests -v`)  
**Resultat global :** 6 tests executes, 6 reussis (`OK` en 2,601 s).

---

## 1. Matrice des tests de validation (T01 a T05)

| ID | Scenario teste | Resultat attendu | Resultat obtenu | Statut | Preuve disponible |
| --- | --- | --- | --- | --- | --- |
| **T01** | Entree valide (9 variables conformes) | Classe predite (`0`/`1`) et probabilite affichees | Classe `0` (`Livraison a l'heure probable`), probabilite et latence (`< 20 ms`) affichees dans `app.py` et `predict_order` | **Reussi** | `test_t01_valid_input_returns_class_and_probability`, `docs/figures/app_normal.png` |
| **T02** | Commande a risque (`probabilite >= 0,5`) | Alerte visuelle et decisionnelle affichee | Probabilite mesuree `0.9486` (`94,9 %`), classe `1` (`Retard probable`), badge `ALERTE RETARD (>= 0.5)` affiche | **Reussi** | `test_t02_high_risk_triggers_alert`, `docs/figures/app_risk.png` |
| **T03** | Distance negative (`-5.0`) ou champ vide (`poids_kg=""`) + champs interdits / categorie inconnue | Erreur explicite sans crash ni prediction | `ValidationError` explicite levee et affichee dans l'interface web (`Saisie invalide : Distance (km)...`) ; rejet `id_commande`, `retard`, `zone="Inconnue"` | **Reussi** | `test_t03_negative_distance_or_empty_field_explicit_error`, `test_t03_extra_forbids_id_target_and_unknown_category`, `docs/figures/app_error.png` |
| **T04** | Evaluation ML sur test final (`n=400`) | Scores mesures et ecarts expliques | Accuracy `0.6950`, Precision `0.6821`, Recall `0.6378`, F1 `0.6592`, AUC-ROC `0.7753`, latence moyenne `9.794 ms`. Ecarts vs 75%/70% documentes sans invention | **Reussi** | `test_t04_evaluation_metrics_recorded`, `models/evaluation_metrics.json`, `docs/rapport_evaluation.pdf` |
| **T05** | Rechargement du pipeline Joblib | Pipeline operationnel sans reentrainement | `joblib.load('models/pipeline.joblib')` charge sans erreur apres vidage du cache et produit des probabilites coherentes | **Reussi** | `test_t05_reload_saved_pipeline_without_retraining`, `notebooks/prediction.ipynb` |

---

## 2. Analyse des ecarts constates (T04)

- **Latence :** Objectif `< 2 000 ms` largement respecte (`9,79 ms` en moyenne sur 1 commande).
- **Recall (`63,78 %`) et F1 (`65,92 %`) :** Inferieurs aux cibles pedagogiques (`75 %` et `70 %`) sur le jeu synthetique. Cause principale : bruit stochastique de simulation et seuil fixe a `0,5` sans ponderation de classe (`class_weight="balanced"` porte le recall CV a `69,82 %`, piste documentee dans `02_specifications_V2.pdf`).
- **Correction envisagee en V2 :** Calibration des probabilites et ajustement du seuil d'alerte ou ponderation `class_weight="balanced"` apres validation metier du compromis faux positifs / faux negatifs.
