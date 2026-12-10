# Model Card — SmartDelivery ML

**Identifiant du modele :** `smartdelivery-delay-clf`  
**Version :** `1.0.0`  
**Date d'entrainement :** 2026-12-10  
**Artefact associe :** `models/pipeline.joblib`  

---

## 1. Objectif et cadre d'usage

### Usage prevu
- Assistance a la decision avant expedition pour le **responsable logistique** d'une entreprise e-commerce.
- Estimation indicative du risque de retard (`0` = livraison a l'heure probable, `1` = retard probable) et emission d'une alerte visuelle lorsque la probabilite estimee depasse le seuil de **0,50**.

### Usages exclus
- **Decision entierement automatisee sans validation humaine** (blocage ou annulation automatique de commande).
- **Exploitation sur des livraisons reelles sans reentrainement prealable** : le modele a ete entraine uniquement sur un jeu de donnees synthetique.
- **Interpretation de la probabilite comme une certitude statistique calibree** : aucune calibration (Platt/isotonic) n'est appliquee dans la V1.

---

## 2. Provenance des donnees

- **Source principale :** `data/livraisons.csv` fourni dans le cadre du projet.
- **Volumetrie :** 2 000 lignes, 11 colonnes, 0 doublon exact.
- **Valeurs manquantes :** 35 valeurs manquantes sur `poids_kg` (imputees par la mediane calculee sur le seul jeu d'entrainement).
- **Distribution de la cible `retard` :**
  - Classe `0` (a l'heure) : 1 076 commandes (53,8 %)
  - Classe `1` (retard) : 924 commandes (46,2 %)
- **Nature synthetique :** La cible `retard` resulte de facteurs simules. **Ces donnees synthetiques ne valident en aucun cas un usage operationnel reel.**
- **Piste documentaire externe (Kaggle) :** *E-Commerce Shipping Data* (`prachi13/customer-analytics`), consultee a titre documentaire uniquement (cible `Reached.on.Time_Y.N` ou `1` signifie *not reached on time*), non fusionnee ni telechargee en raison de colonnes metier differentes.

---

## 3. Architecture du modele et variables

### Variables d'entree (9 variables metier uniquement)
- **Numeriques (5) :** `distance_km`, `poids_kg`, `heure_expedition`, `nombre_colis`, `delai_prevu_min`
- **Categorielles (4) :** `zone` (`Residentielle`, `Peripherique`, `Urbaine`), `trafic` (`Faible`, `Moyen`, `Fort`), `meteo` (`Sec`, `Pluie`), `type_vehicule` (`Voiture`, `Utilitaire`, `Moto`)
- **Colonnes exclues :** `id_commande` (identifiant technique sans valeur predictive) et `retard` (cible).

### Pipeline retenu (`scikit-learn 1.6.1`)
1. `ColumnTransformer` ajuste uniquement sur les donnees d'entrainement (`n = 1 600`) :
   - Numeriques : `SimpleImputer(strategy="median")` + `StandardScaler()`
   - Categorielles : `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
2. Classifieur selectionne : `LogisticRegression(solver="liblinear", max_iter=1000, random_state=42)`, prefere a `RandomForestClassifier(n_estimators=200, random_state=42)` apres validation croisee stratifiee (5 folds).

### Sorties du contrat de service
- `classe_predite` (`0` ou `1`), `probabilite_retard` (flottant dans `[0, 1]`), `alerte` (booleen `True` si `probabilite_retard >= 0.5`), `latence_ms`.

---

## 4. Resultats mesures

### Validation croisee stratifiee (5 folds sur entrainement, `n = 1 600`)

| Metrique | LogisticRegression (moy. +/- ecart-type) | RandomForestClassifier (moy. +/- ecart-type) |
| --- | --- | --- |
| Accuracy | 0.6937 +/- 0.0106 | 0.6712 +/- 0.0179 |
| Precision (`retard`) | 0.6821 +/- 0.0220 | 0.6564 +/- 0.0252 |
| Recall (`retard`) | 0.6346 +/- 0.0321 | 0.6076 +/- 0.0229 |
| F1 (`retard`) | 0.6566 +/- 0.0130 | 0.6306 +/- 0.0177 |
| AUC-ROC | 0.7605 +/- 0.0113 | 0.7193 +/- 0.0154 |

### Evaluation unique sur le jeu de test final (`n = 400`)

- **Accuracy :** `0.6950` (69,50 %)
- **Precision (`retard`) :** `0.6821` (68,21 %)
- **Recall (`retard`) :** `0.6378` (63,78 %)
- **F1 (`retard`) :** `0.6592` (65,92 %)
- **AUC-ROC :** `0.7753`
- **Matrice de confusion :** `TN = 160`, `FP = 55`, `FN = 67`, `TP = 118`
- **Latence d'inference :** `9.794 ms` en moyenne sur 1 commande (max `10.908 ms` ; `11.044 ms` pour 400 commandes), largement sous la cible de 2 000 ms.

---

## 5. Limites, risques et interpretation des erreurs

- **Ecart aux cibles pedagogiques :** Le recall (`63,78 %`) et le F1 (`65,92 %`) restent inferieurs aux cibles pedagogiques (`75 %` et `70 %`). Cet ecart s'explique par le bruit aleatoire intrinsèque aux donnees synthetiques et par le seuil fixe a `0,50` sur un modele non pondere (`class_weight=None`).
- **Faux negatifs (`FN = 67`, 36,2 % des retards reels) :** Commandes en retard non signalees par l'alerte -> risque d'insatisfaction client faute d'action preventive.
- **Faux positifs (`FP = 55`, 25,6 % des livraisons a l'heure) :** Alertes declenchees a tort -> risque de sur-priorisation logistique inutile.
- **Derive de domaine (Domain Shift) :** Les plages observees a l'entrainement (`distance_km` 1 a 35 km, `heure_expedition` 7 a 20 h, etc.) ne couvrent pas des expeditions longue distance ou nocturnes.

---

## 6. Maintenance et conditions de mise a jour

- **Reentrainement recommande :**
  1. Des qu'un historique de livraisons reelles suffisant est collecte (avec audit de fuite de donnees pour exclure toute variable post-expedition).
  2. Si la distribution des entrees derive (nouvelles zones, nouveaux vehicules) ou si le recall observe chute sous le seuil accepte par le metier.
  3. En V2 : tester `class_weight="balanced"`, la calibration des probabilites (`CalibratedClassifierCV`) et l'ajustement du seuil metier selon le cout relatif FN vs FP.
