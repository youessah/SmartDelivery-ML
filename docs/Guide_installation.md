# Guide d'installation et de maintenance — SmartDelivery ML

**Version du document :** 1.0.0  
**Date :** 2026-12-10  
**Public cible :** Responsable technique / Developpeur / Mainteneur  

---

## 1. Prerequis et versions verifiees

- **Systeme d'exploitation :** Windows 10/11 (compatible Linux / macOS)
- **Python :** `3.12.10` (minimum recommande : Python 3.10+)
- **Navigateur web :** Google Chrome, Microsoft Edge ou Firefox (pour l'interface web)
- **Dependances Python (`requirements.txt`) :**
  - `pandas==2.2.3`
  - `scikit-learn==1.6.1`
  - `joblib==1.6.0`
  - `numpy==2.5.3`
  - `matplotlib==3.10.1`
  - `Flask==3.1.3`

> **Note sur l'interface :** Le cahier des charges propose Streamlit ou un notebook/application Python. Dans l'environnement local de realisation, `Flask 3.1.3` est installe nativement (contrairement a Streamlit) ; `app.py` expose donc une interface web Flask locale ainsi qu'un notebook de prediction (`notebooks/prediction.ipynb`).

---

## 2. Emplacement des fichiers critiques

- **Jeu de donnees :** `data/livraisons.csv` (copie de reference ; 2 000 lignes, 11 colonnes)
- **Pipeline ML sauvegarde :** `models/pipeline.joblib`
- **Metriques mesurees :** `models/evaluation_metrics.json`
- **Code source :** `src/config.py`, `src/validation.py`, `src/train.py`, `src/predictor.py`, `app.py`
- **Notebooks :** `notebooks/entrainement.ipynb`, `notebooks/prediction.ipynb`
- **Tests de validation :** `tests/test_smartdelivery.py`

---

## 3. Procedure d'installation

1. Se placer a la racine du projet :
   ```powershell
   cd c:\Users\j-store\Downloads\cc
   ```
2. Creer et activer un environnement virtuel (recommande) :
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Installer les dependances epinglees :
   ```powershell
   pip install -r requirements.txt
   ```
4. Verifier que les tests de validation passent :
   ```powershell
   python -m unittest discover -s tests -v
   ```

---

## 4. Commande de lancement de l'application

### Option A — Interface web (recommandee pour l'exploitation metier)
```powershell
python app.py
```
Ouvrir ensuite un navigateur a l'adresse : `http://127.0.0.1:5000`

Endpoints disponibles :
- `GET /` : formulaire de saisie des 9 variables et affichage du resultat
- `POST /api/predict` : API JSON acceptant les 9 variables metier
- `GET /health` : verification de disponibilite du modele charge

### Option B — Notebook de prediction
Ouvrir `notebooks/prediction.ipynb` dans Jupyter ou VS Code et executer les cellules avec les parametres de la commande a evaluer.

---

## 5. Procedure de reentrainement et de mise a jour

Lorsqu'un nouveau jeu de donnees valide est disponible dans `data/livraisons.csv` (ou apres mise a jour des dependances scikit-learn) :

1. Verifier le schema attendu (`id_commande`, 9 variables metier, `retard` binaire 0/1).
2. Lancer l'entrainement complet, la validation croisee et la sauvegarde du nouveau pipeline :
   ```powershell
   python -m src.train
   ```
   Cette commande :
   - realise le split stratifie 80 % / 20 % (`random_state=42`) ;
   - compare `LogisticRegression` et `RandomForestClassifier` en validation croisee stratifiee (5 folds) ;
   - ajuste le modele retenu sur l'ensemble d'entrainement, l'evalue une seule fois sur le test final ;
   - regenere `models/pipeline.joblib`, `models/evaluation_metrics.json` et les graphiques dans `docs/figures/`.
3. Executer la suite de validation apres reentrainement :
   ```powershell
   python -m unittest discover -s tests -v
   ```
4. Mettre a jour `CHANGELOG.md`, `docs/Model_Card.md` et `docs/rapport_evaluation.pdf` avec les nouveaux scores mesures.

---

## 6. Erreurs courantes et depannage

| Symptome | Cause probable | Resolution |
| --- | --- | --- |
| `FileNotFoundError: Pipeline introuvable...` | `models/pipeline.joblib` absent ou supprime | Executer `python -m src.train` pour regenerer le pipeline. |
| `ValidationError: Champ obligatoire manquant ou vide` | Un des 9 champs du formulaire est vide ou absent du JSON | Renseigner les 9 champs metier obligatoires avant soumission. |
| `ValidationError: doit etre strictement positif` | Distance ou poids `<= 0` | Saisir une distance (km) et un poids (kg) strictement positifs. |
| `ValidationError: Categorie invalide` | Valeur hors referentiel pour `zone`, `trafic`, `meteo` ou `type_vehicule` | Respecter la casse exacte (`Residentielle`, `Peripherique`, `Urbaine`, etc.). |
| `Address already in use` sur le port 5000 | Une autre instance ou un service occupe le port 5000 | Arreter le processus concurrent ou modifier le port dans `app.py`. |
| Avertissement ou erreur au chargement Joblib | Version de `scikit-learn` ou `joblib` differente de l'entrainement | Reinstaller `requirements.txt` (`scikit-learn==1.6.1`) ou relancer `python -m src.train`. |

---

## 7. Verification par un pair (statut)

- **Exigence projet :** « Faire verifier le guide par un autre membre du groupe. »
- **Statut actuel :** *Non realise automatiquement* — ce guide a ete verifie par execution des commandes d'entrainement, des tests unitaires et du serveur applicatif en environnement local, mais la relecture humaine croisee par un second membre du groupe reste a effectuer avant soutenance.
