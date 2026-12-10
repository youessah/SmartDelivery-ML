"""Interface web Flask SmartDelivery ML exploitant le pipeline entraine."""

from __future__ import annotations

from typing import Any, Dict

from flask import Flask, jsonify, render_template_string, request

from src.config import ALERT_THRESHOLD, ALLOWED_CATEGORIES
from src.predictor import load_pipeline, predict_order
from src.validation import ValidationError

app = Flask(__name__)

DEFAULT_FORM_DATA: Dict[str, Any] = {
    "distance_km": "18.5",
    "poids_kg": "8.0",
    "zone": "Urbaine",
    "trafic": "Moyen",
    "meteo": "Sec",
    "type_vehicule": "Voiture",
    "heure_expedition": "14",
    "nombre_colis": "5",
    "delai_prevu_min": "70",
}

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SmartDelivery ML - Prediction du risque de retard</title>
  <style>
    :root {
      --bg: #f1f5f9;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --primary: #1d4ed8;
      --primary-hover: #1e40af;
      --border: #cbd5e1;
      --danger-bg: #fef2f2;
      --danger-border: #dc2626;
      --danger-text: #991b1b;
      --ok-bg: #f0fdf4;
      --ok-border: #16a34a;
      --ok-text: #166534;
      --warn-bg: #fffbeb;
      --warn-border: #d97706;
      --warn-text: #92400e;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 980px;
      margin: 28px auto;
      padding: 0 18px;
    }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
      color: #ffffff;
      padding: 22px 26px;
      border-radius: 12px;
      margin-bottom: 18px;
      box-shadow: 0 4px 14px rgba(15, 23, 42, 0.14);
    }
    header h1 { margin: 0 0 6px; font-size: 1.45rem; }
    header p { margin: 0; color: #cbd5e1; font-size: 0.94rem; }
    .notice {
      background: var(--warn-bg);
      border-left: 4px solid var(--warn-border);
      color: var(--warn-text);
      padding: 10px 14px;
      border-radius: 8px;
      margin-bottom: 18px;
      font-size: 0.9rem;
    }
    .grid {
      display: grid;
      grid-template-columns: 1.35fr 1fr;
      gap: 18px;
      align-items: start;
    }
    @media (max-width: 820px) {
      .grid { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--card);
      border: 1px solid #e2e8f0;
      border-radius: 12px;
      padding: 20px 22px;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .card h2 {
      margin: 0 0 14px;
      font-size: 1.12rem;
      border-bottom: 1px solid #e2e8f0;
      padding-bottom: 8px;
    }
    .presets {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
    }
    .preset-btn {
      background: #e2e8f0;
      color: #0f172a;
      border: none;
      padding: 6px 11px;
      border-radius: 6px;
      font-size: 0.82rem;
      cursor: pointer;
      font-weight: 600;
    }
    .preset-btn:hover { background: #cbd5e1; }
    .fields {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 12px 14px;
    }
    @media (max-width: 540px) {
      .fields { grid-template-columns: 1fr; }
    }
    .field label {
      display: block;
      font-size: 0.84rem;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 4px;
    }
    .field input, .field select {
      width: 100%;
      padding: 8px 10px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 0.94rem;
      background: #fff;
    }
    .field input:focus, .field select:focus {
      outline: 2px solid #93c5fd;
      border-color: var(--primary);
    }
    .actions {
      margin-top: 16px;
      display: flex;
      gap: 10px;
    }
    .btn-submit {
      flex: 1;
      background: var(--primary);
      color: #fff;
      border: none;
      padding: 10px 16px;
      border-radius: 8px;
      font-size: 0.96rem;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-submit:hover { background: var(--primary-hover); }
    .alert-box {
      padding: 14px;
      border-radius: 9px;
      border: 1px solid;
      margin-bottom: 14px;
    }
    .alert-danger {
      background: var(--danger-bg);
      border-color: var(--danger-border);
      color: var(--danger-text);
    }
    .alert-ok {
      background: var(--ok-bg);
      border-color: var(--ok-border);
      color: var(--ok-text);
    }
    .badge {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 0.78rem;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      margin-bottom: 8px;
    }
    .badge-danger { background: #dc2626; color: #fff; }
    .badge-ok { background: #16a34a; color: #fff; }
    .metric-big {
      font-size: 1.9rem;
      font-weight: 700;
      margin: 4px 0;
    }
    .progress-wrap {
      position: relative;
      height: 12px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin: 10px 0 6px;
    }
    .progress-fill {
      height: 100%;
      border-radius: 999px;
    }
    .threshold-line {
      position: absolute;
      left: 50%;
      top: 0;
      bottom: 0;
      width: 2px;
      background: #0f172a;
    }
    .meta-list {
      font-size: 0.85rem;
      color: var(--muted);
      margin-top: 10px;
      padding-left: 16px;
    }
    .small-note {
      font-size: 0.8rem;
      color: var(--muted);
      margin-top: 10px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>SmartDelivery ML &mdash; Estimation du risque de retard</h1>
      <p>Prototype d'aide a la decision logistique avant expedition (pipeline scikit-learn / Joblib)</p>
    </header>

    <div class="notice">
      <strong>Cadre d'usage :</strong> Ce score assiste le responsable logistique avant expedition ; il ne remplace pas la decision humaine et une probabilite non calibree ne constitue pas une certitude.
    </div>

    <div class="grid">
      <div class="card">
        <h2>Caracteristiques de la commande (9 variables)</h2>
        <div class="presets">
          <button type="button" class="preset-btn" onclick="fillPreset('risk')">Exemple a risque</button>
          <button type="button" class="preset-btn" onclick="fillPreset('normal')">Exemple nominal</button>
          <button type="button" class="preset-btn" onclick="fillPreset('invalid')">Exemple invalide</button>
        </div>

        <form method="post" action="/" novalidate>
          <div class="fields">
            <div class="field">
              <label for="distance_km">Distance (km)</label>
              <input id="distance_km" name="distance_km" type="text" value="{{ form_data['distance_km'] }}">
            </div>
            <div class="field">
              <label for="poids_kg">Poids (kg)</label>
              <input id="poids_kg" name="poids_kg" type="text" value="{{ form_data['poids_kg'] }}">
            </div>
            <div class="field">
              <label for="zone">Zone</label>
              <select id="zone" name="zone">
                {% for opt in categories['zone'] %}
                <option value="{{ opt }}" {% if form_data['zone'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="trafic">Trafic</label>
              <select id="trafic" name="trafic">
                {% for opt in categories['trafic'] %}
                <option value="{{ opt }}" {% if form_data['trafic'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="meteo">Meteo</label>
              <select id="meteo" name="meteo">
                {% for opt in categories['meteo'] %}
                <option value="{{ opt }}" {% if form_data['meteo'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="type_vehicule">Type de vehicule</label>
              <select id="type_vehicule" name="type_vehicule">
                {% for opt in categories['type_vehicule'] %}
                <option value="{{ opt }}" {% if form_data['type_vehicule'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="heure_expedition">Heure d'expedition (0-23 h)</label>
              <input id="heure_expedition" name="heure_expedition" type="text" value="{{ form_data['heure_expedition'] }}">
            </div>
            <div class="field">
              <label for="nombre_colis">Nombre de colis</label>
              <input id="nombre_colis" name="nombre_colis" type="text" value="{{ form_data['nombre_colis'] }}">
            </div>
            <div class="field">
              <label for="delai_prevu_min">Delai prevu (min)</label>
              <input id="delai_prevu_min" name="delai_prevu_min" type="text" value="{{ form_data['delai_prevu_min'] }}">
            </div>
          </div>

          <div class="actions">
            <button type="submit" class="btn-submit">Estimer le risque de retard</button>
          </div>
        </form>
      </div>

      <div class="card">
        <h2>Resultat de l'analyse</h2>

        {% if error %}
        <div class="alert-box alert-danger" role="alert">
          <span class="badge badge-danger">Erreur de validation</span>
          <p style="margin: 6px 0 0;"><strong>Saisie invalide :</strong> {{ error }}</p>
        </div>
        <p class="small-note">Corrigez le champ signale puis relancez la prediction. Aucune estimation n'est produite sur des donnees incoherentes.</p>
        {% elif result %}
        <div class="alert-box {% if result['alerte'] %}alert-danger{% else %}alert-ok{% endif %}">
          <span class="badge {% if result['alerte'] %}badge-danger{% else %}badge-ok{% endif %}">
            {% if result['alerte'] %}Alerte retard (&ge; {{ threshold }}){% else %}Risque modere (&lt; {{ threshold }}){% endif %}
          </span>
          <div class="metric-big">{{ result['probabilite_pct'] }} %</div>
          <div><strong>Classe predite :</strong> {{ result['libelle_classe'] }} (classe {{ result['classe_predite'] }})</div>

          <div class="progress-wrap" title="Seuil d'alerte a 50 %">
            <div class="progress-fill" style="width: {{ result['probabilite_pct'] }}%; background: {% if result['alerte'] %}#dc2626{% else %}#16a34a{% endif %};"></div>
            <div class="threshold-line"></div>
          </div>
          <div style="font-size: 0.78rem; display: flex; justify-content: space-between;">
            <span>0 %</span><span>Seuil 50 %</span><span>100 %</span>
          </div>
        </div>

        <p style="font-size: 0.92rem; margin: 0;">{{ result['message_decision'] }}</p>

        <ul class="meta-list">
          <li>Probabilite brute : {{ result['probabilite_retard'] }}</li>
          <li>Seuil d'alerte applique : {{ result['seuil_alerte'] }}</li>
          <li>Temps d'inference mesure : {{ result['latence_ms'] }} ms</li>
        </ul>
        <p class="small-note">Limite : modele entraine sur donnees synthetiques (livraisons.csv, n=2000). Probabilite non calibree.</p>
        {% else %}
        <p style="color: var(--muted);">Renseignez les 9 variables de la commande puis cliquez sur <strong>Estimer le risque de retard</strong> pour obtenir la classe predite, la probabilite et l'alerte au seuil de 0,5.</p>
        {% endif %}
      </div>
    </div>
  </div>

  <script>
    function fillPreset(kind) {
      const presets = {
        risk: {
          distance_km: "32.5", poids_kg: "18.0", zone: "Urbaine",
          trafic: "Fort", meteo: "Pluie", type_vehicule: "Moto",
          heure_expedition: "18", nombre_colis: "13", delai_prevu_min: "35"
        },
        normal: {
          distance_km: "6.5", poids_kg: "3.2", zone: "Peripherique",
          trafic: "Faible", meteo: "Sec", type_vehicule: "Utilitaire",
          heure_expedition: "10", nombre_colis: "2", delai_prevu_min: "95"
        },
        invalid: {
          distance_km: "-5.0", poids_kg: "8.0", zone: "Urbaine",
          trafic: "Moyen", meteo: "Sec", type_vehicule: "Voiture",
          heure_expedition: "14", nombre_colis: "5", delai_prevu_min: "70"
        }
      };
      const data = presets[kind];
      for (const [k, v] of Object.entries(data)) {
        const el = document.getElementById(k);
        if (el) el.value = v;
      }
    }
  </script>
</body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index() -> str:
    form_data = dict(DEFAULT_FORM_DATA)
    result = None
    error = None

    demo_presets = {
        "risque": {
            "distance_km": "32.5", "poids_kg": "18.0", "zone": "Urbaine",
            "trafic": "Fort", "meteo": "Pluie", "type_vehicule": "Moto",
            "heure_expedition": "18", "nombre_colis": "13", "delai_prevu_min": "35",
        },
        "nominal": {
            "distance_km": "6.5", "poids_kg": "3.2", "zone": "Peripherique",
            "trafic": "Faible", "meteo": "Sec", "type_vehicule": "Utilitaire",
            "heure_expedition": "10", "nombre_colis": "2", "delai_prevu_min": "95",
        },
        "invalide": {
            "distance_km": "-5.0", "poids_kg": "8.0", "zone": "Urbaine",
            "trafic": "Moyen", "meteo": "Sec", "type_vehicule": "Voiture",
            "heure_expedition": "14", "nombre_colis": "5", "delai_prevu_min": "70",
        },
    }

    if request.method == "POST":
        for key in DEFAULT_FORM_DATA:
            form_data[key] = request.form.get(key, "")
        try:
            result = predict_order(form_data)
        except ValidationError as exc:
            error = str(exc)
    elif request.args.get("exemple") in demo_presets:
        form_data = dict(demo_presets[request.args["exemple"]])
        try:
            result = predict_order(form_data)
        except ValidationError as exc:
            error = str(exc)

    return render_template_string(
        HTML_TEMPLATE,
        form_data=form_data,
        categories=ALLOWED_CATEGORIES,
        result=result,
        error=error,
        threshold=ALERT_THRESHOLD,
    )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Corps JSON invalide ou absent."}), 400
    try:
        prediction = predict_order(payload)
        return jsonify(prediction), 200
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/health", methods=["GET"])
def health():
    _ = load_pipeline()
    return jsonify({"status": "ok", "threshold": ALERT_THRESHOLD}), 200


if __name__ == "__main__":
    load_pipeline()
    app.run(host="127.0.0.1", port=5000, debug=False)
