"""Suite de tests de validation (T01 a T05 et cas limites) pour SmartDelivery ML."""

import json
import unittest

from app import app
from src.config import ALERT_THRESHOLD, METRICS_PATH, MODEL_PATH
from src.predictor import load_pipeline, predict_order
from src.validation import ValidationError


VALID_LOW_RISK = {
    "distance_km": 6.5,
    "poids_kg": 3.2,
    "zone": "Peripherique",
    "trafic": "Faible",
    "meteo": "Sec",
    "type_vehicule": "Utilitaire",
    "heure_expedition": 10,
    "nombre_colis": 2,
    "delai_prevu_min": 95,
}

VALID_HIGH_RISK = {
    "distance_km": 32.5,
    "poids_kg": 18.0,
    "zone": "Urbaine",
    "trafic": "Fort",
    "meteo": "Pluie",
    "type_vehicule": "Moto",
    "heure_expedition": 18,
    "nombre_colis": 13,
    "delai_prevu_min": 35,
}


class SmartDeliveryValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_t01_valid_input_returns_class_and_probability(self) -> None:
        """T01 : Entree valide -> classe predite et probabilite affichees."""
        res = predict_order(VALID_LOW_RISK)
        self.assertIn(res["classe_predite"], (0, 1))
        self.assertGreaterEqual(res["probabilite_retard"], 0.0)
        self.assertLessEqual(res["probabilite_retard"], 1.0)
        self.assertLess(res["latence_ms"], 2000.0)

        resp = self.client.post("/", data={k: str(v) for k, v in VALID_LOW_RISK.items()})
        self.assertEqual(resp.status_code, 200)
        body = resp.get_data(as_text=True)
        self.assertIn("Classe predite", body)

    def test_t02_high_risk_triggers_alert(self) -> None:
        """T02 : Risque >= 0,5 -> alerte affichee."""
        res = predict_order(VALID_HIGH_RISK)
        self.assertGreaterEqual(res["probabilite_retard"], ALERT_THRESHOLD)
        self.assertTrue(res["alerte"])
        self.assertEqual(res["classe_predite"], 1)

        resp = self.client.post("/", data={k: str(v) for k, v in VALID_HIGH_RISK.items()})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Alerte retard", resp.get_data(as_text=True))

    def test_t03_negative_distance_or_empty_field_explicit_error(self) -> None:
        """T03 : Distance negative ou champ vide -> erreur explicite."""
        bad_dist = dict(VALID_LOW_RISK, distance_km=-5.0)
        with self.assertRaises(ValidationError) as ctx1:
            predict_order(bad_dist)
        self.assertIn("strictement positif", str(ctx1.exception))

        empty_field = dict(VALID_LOW_RISK, poids_kg="")
        with self.assertRaises(ValidationError) as ctx2:
            predict_order(empty_field)
        self.assertIn("manquant ou vide", str(ctx2.exception))

        resp = self.client.post("/", data={k: str(v) for k, v in bad_dist.items()})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("Saisie invalide", resp.get_data(as_text=True))

    def test_t03_extra_forbids_id_target_and_unknown_category(self) -> None:
        """Contrat de service : rejet d'id_commande, retard et categorie inconnue."""
        with self.assertRaises(ValidationError):
            predict_order(dict(VALID_LOW_RISK, id_commande=99))
        with self.assertRaises(ValidationError):
            predict_order(dict(VALID_LOW_RISK, retard=1))
        with self.assertRaises(ValidationError):
            predict_order(dict(VALID_LOW_RISK, zone="Inconnue"))

    def test_t04_evaluation_metrics_recorded(self) -> None:
        """T04 : Scores d'evaluation reellement mesures et enregistres."""
        self.assertTrue(METRICS_PATH.exists(), "evaluation_metrics.json absent")
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        self.assertIn("cv_results", data)
        self.assertIn("test_results", data)
        self.assertIn("LogisticRegression", data["cv_results"])
        self.assertIn("RandomForestClassifier", data["cv_results"])
        self.assertLess(data["test_results"]["single_prediction_mean_ms"], 2000.0)

    def test_t05_reload_saved_pipeline_without_retraining(self) -> None:
        """T05 : Rechargement du pipeline Joblib operationnel sans reentrainement."""
        self.assertTrue(MODEL_PATH.exists(), "pipeline.joblib absent")
        load_pipeline.cache_clear()
        pipe = load_pipeline(str(MODEL_PATH))
        self.assertTrue(hasattr(pipe, "predict_proba"))
        res = predict_order(VALID_LOW_RISK, model_path=MODEL_PATH)
        self.assertIn("probabilite_retard", res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
