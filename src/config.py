"""Configuration centrale du prototype SmartDelivery ML."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "livraisons.csv"
MODEL_PATH = BASE_DIR / "models" / "pipeline.joblib"
METRICS_PATH = BASE_DIR / "models" / "evaluation_metrics.json"
FIGURES_DIR = BASE_DIR / "docs" / "figures"

TARGET_COLUMN = "retard"
ID_COLUMN = "id_commande"

NUMERIC_FEATURES = [
    "distance_km",
    "poids_kg",
    "heure_expedition",
    "nombre_colis",
    "delai_prevu_min",
]

CATEGORICAL_FEATURES = [
    "zone",
    "trafic",
    "meteo",
    "type_vehicule",
]

FEATURE_COLUMNS = [
    "distance_km",
    "poids_kg",
    "zone",
    "trafic",
    "meteo",
    "type_vehicule",
    "heure_expedition",
    "nombre_colis",
    "delai_prevu_min",
]

ALLOWED_CATEGORIES = {
    "zone": ("Residentielle", "Peripherique", "Urbaine"),
    "trafic": ("Faible", "Moyen", "Fort"),
    "meteo": ("Sec", "Pluie"),
    "type_vehicule": ("Voiture", "Utilitaire", "Moto"),
}

NUMERIC_BOUNDS = {
    "distance_km": {"type": float, "min": 0.0, "strict_min": True, "max": 500.0, "label": "Distance (km)"},
    "poids_kg": {"type": float, "min": 0.0, "strict_min": True, "max": 1000.0, "label": "Poids (kg)"},
    "heure_expedition": {"type": int, "min": 0, "strict_min": False, "max": 23, "label": "Heure d'expedition"},
    "nombre_colis": {"type": int, "min": 1, "strict_min": False, "max": 500, "label": "Nombre de colis"},
    "delai_prevu_min": {"type": int, "min": 1, "strict_min": False, "max": 1440, "label": "Delai prevu (min)"},
}

ALERT_THRESHOLD = 0.5
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
