"""Validation des entrees metier pour le contrat de service SmartDelivery ML."""

from typing import Any, Dict
import math
import pandas as pd

from src.config import (
    ALLOWED_CATEGORIES,
    FEATURE_COLUMNS,
    NUMERIC_BOUNDS,
)


class ValidationError(ValueError):
    """Erreur levee lorsqu'une entree du formulaire ou de l'API est invalide."""


def _parse_numeric(name: str, raw_value: Any) -> float | int:
    spec = NUMERIC_BOUNDS[name]
    label = spec["label"]

    if raw_value is None or (isinstance(raw_value, str) and raw_value.strip() == ""):
        raise ValidationError(f"Champ obligatoire manquant ou vide : {label} ({name}).")

    if isinstance(raw_value, bool):
        raise ValidationError(f"Type invalide pour {label} ({name}) : booleen non autorise.")

    try:
        if spec["type"] is int:
            if isinstance(raw_value, float):
                if not raw_value.is_integer():
                    raise ValidationError(f"{label} ({name}) doit etre un entier.")
                value: float | int = int(raw_value)
            elif isinstance(raw_value, str):
                stripped = raw_value.strip().replace(",", ".")
                parsed_float = float(stripped)
                if not parsed_float.is_integer():
                    raise ValidationError(f"{label} ({name}) doit etre un entier.")
                value = int(parsed_float)
            else:
                value = int(raw_value)
        else:
            if isinstance(raw_value, str):
                raw_value = raw_value.strip().replace(",", ".")
            value = float(raw_value)
    except ValidationError:
        raise
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Valeur numerique invalide pour {label} ({name}) : {raw_value!r}.") from exc

    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        raise ValidationError(f"Valeur non finie interdite pour {label} ({name}).")

    min_val = spec["min"]
    max_val = spec["max"]
    if spec["strict_min"]:
        if value <= min_val:
            raise ValidationError(
                f"{label} ({name}) doit etre strictement positif (> {min_val}), recu {value}."
            )
    else:
        if value < min_val:
            raise ValidationError(
                f"{label} ({name}) doit etre superieur ou egal a {min_val}, recu {value}."
            )

    if value > max_val:
        raise ValidationError(
            f"{label} ({name}) depasse la borne maximale autorisee ({max_val}), recu {value}."
        )

    return value


def _parse_category(name: str, raw_value: Any) -> str:
    allowed = ALLOWED_CATEGORIES[name]
    if raw_value is None or (isinstance(raw_value, str) and raw_value.strip() == ""):
        raise ValidationError(f"Champ categoriel obligatoire manquant ou vide : {name}.")

    if not isinstance(raw_value, str):
        raise ValidationError(f"Le champ {name} doit etre une chaine de caracteres.")

    cleaned = raw_value.strip()
    if cleaned not in allowed:
        raise ValidationError(
            f"Categorie invalide pour {name} : {cleaned!r}. Valeurs attendues : {', '.join(allowed)}."
        )
    return cleaned


def validate_order_input(payload: Dict[str, Any]) -> pd.DataFrame:
    """Valide les 9 variables metier et retourne un DataFrame 1 ligne ordonne."""
    if not isinstance(payload, dict):
        raise ValidationError("Les donnees d'entree doivent etre fournies sous forme de dictionnaire.")

    forbidden = [k for k in ("id_commande", "retard") if k in payload and payload[k] not in (None, "")]
    if forbidden:
        raise ValidationError(
            f"Champs interdits dans le contrat de prediction : {', '.join(forbidden)}."
        )

    cleaned: Dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        if col not in payload:
            raise ValidationError(f"Champ obligatoire absent : {col}.")
        if col in NUMERIC_BOUNDS:
            cleaned[col] = _parse_numeric(col, payload[col])
        else:
            cleaned[col] = _parse_category(col, payload[col])

    return pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
