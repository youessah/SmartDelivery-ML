"""Service de chargement du pipeline et d'inference SmartDelivery ML."""

from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

import joblib

from src.config import ALERT_THRESHOLD, MODEL_PATH
from src.validation import validate_order_input


@lru_cache(maxsize=2)
def load_pipeline(model_path: str = str(MODEL_PATH)) -> Any:
    """Charge une seule fois le pipeline scikit-learn sauvegarde avec Joblib."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Pipeline introuvable a l'emplacement {path}. Executez 'python -m src.train' au prealable."
        )
    return joblib.load(path)


def predict_order(payload: Dict[str, Any], model_path: Path = MODEL_PATH) -> Dict[str, Any]:
    """Valide une commande et retourne la prediction, la probabilite et l'alerte."""
    df_row = validate_order_input(payload)
    pipeline = load_pipeline(str(model_path))

    t0 = time.perf_counter()
    prob_delay = float(pipeline.predict_proba(df_row)[0, 1])
    latency_ms = (time.perf_counter() - t0) * 1000.0

    predicted_class = 1 if prob_delay >= ALERT_THRESHOLD else 0
    alert = prob_delay >= ALERT_THRESHOLD

    return {
        "classe_predite": predicted_class,
        "libelle_classe": "Retard probable" if predicted_class == 1 else "Livraison a l'heure probable",
        "probabilite_retard": round(prob_delay, 4),
        "probabilite_pct": round(prob_delay * 100.0, 1),
        "alerte": alert,
        "seuil_alerte": ALERT_THRESHOLD,
        "message_decision": (
            "ALERTE : Risque de retard >= 50 %. Priorisation ou ajustement logistique recommande "
            "(aide a la decision ; validation humaine requise)."
            if alert
            else "Risque modere (< 50 %). Poursuite du traitement standard recommandee."
        ),
        "latence_ms": round(latency_ms, 2),
    }
