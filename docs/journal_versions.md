# Journal des versions et gouvernance du depot — SmartDelivery ML

## 1. Journal des versions

| Version | Date | Auteur / Role | Modifications principales | Statut de validation |
| --- | --- | --- | --- | --- |
| **0.1.0** | 2026-12-10 | Analyste metier & Responsable documentation | Creation de l'arborescence (`data/`, `notebooks/`, `models/`, `src/`, `docs/`, `tests/`), analyse des besoins (`01_besoins.pdf`), specifications V1 (`02_specifications_V1.pdf`) et modelisation (`03_modelisation.pdf`). | Valide (coherence documentaire) |
| **1.0.0** | 2026-12-10 | Responsable ML & Developpeur | Implementation `src/config.py`, `src/validation.py`, `src/train.py`, `src/predictor.py`, `app.py`, notebooks `entrainement.ipynb` / `prediction.ipynb`, entrainement du pipeline `models/pipeline.joblib`, rapport d'evaluation, guides (`Guide_installation.md`, `Model_Card.md`, `Manuel_utilisateur.pdf`) et tests `tests/test_smartdelivery.py`. | Valide (6/6 tests T01-T05 OK) |
| **1.1.0** | 2026-12-10 | Equipe projet (Responsable documentation & ML) | Mise a jour `02_specifications_V2.pdf` avec les metriques reelles et pistes V2, creation du support de presentation (`presentation.pdf`), mise a jour `CHANGELOG.md` et `rapport_validation.md`. | Valide (livrables complets ; revue externe a planifier) |

---

## 2. Regles de securite, acces et revue Git

### Hygiène et confidentialite
- **Aucun secret ni donnee personnelle :** `.gitignore` exclut les environnements virtuels, caches et journaux. `livraisons.csv` ne contient ni nom, ni adresse, ni identifiant personnel client.
- **Messages de commit conventionnels recommandes :**
  - `docs: add requirements analysis and V1 specifications`
  - `docs: add BPMN, UML and architecture diagrams`
  - `feat: implement preprocessing pipeline and train baseline models`
  - `feat: add Flask prediction app and input validation`
  - `test: add T01-T05 validation suite`
  - `docs: add Model Card, installation guide, user manual and V2 specs`

### Droits d'acces et procedure de revue
- **Droits d'acces recommandes sur le depot distant (GitHub/GitLab) :**
  - Branche `main` protegee (push direct interdit).
  - Acces en ecriture (Developer/Maintainer) limite aux membres de l'equipe ; acces en lecture seule pour l'enseignant / evaluateur.
- **Procedure de revue :**
  - Toute evolution passe par une branche de travail (`feat/...`, `docs/...`, `fix/...`) et une Pull Request relue par au moins un autre membre du groupe (notamment pour verifier `Guide_installation.md` et la non-regression des tests `T01` a `T05`).

### Statut technique Git local
- **Constat environnement :** L'outil `git` n'est pas installe dans le `PATH` ni dans les emplacements standards de cette machine Windows, et aucun depot distant GitHub n'a ete fourni. L'arborescence, `.gitignore`, `CHANGELOG.md` et la journalisation sont prets pour un `git init`, commit initial et `git remote add origin <URL>` des que `git` sera disponible.
