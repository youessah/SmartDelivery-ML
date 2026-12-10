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
  <title>SmartDelivery ML — Prédiction du risque de retard</title>
  <style>
    :root {
      --bg: #f8fafc;
      --bg-accent: #eef2ff;
      --card: #ffffff;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #4f46e5;
      --primary-hover: #4338ca;
      --border: #e2e8f0;
      --input-border: #cbd5e1;
      --danger-bg: #fef2f2;
      --danger-border: #ef4444;
      --danger-text: #991b1b;
      --ok-bg: #f0fdf4;
      --ok-border: #22c55e;
      --ok-text: #166534;
      --warn-bg: #fffbeb;
      --warn-border: #f59e0b;
      --warn-text: #92400e;
      --shadow-md: 0 10px 25px -5px rgba(15, 23, 42, 0.07), 0 4px 10px -2px rgba(15, 23, 42, 0.04);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, var(--bg-accent) 0%, var(--bg) 45%);
      color: var(--text);
      line-height: 1.55;
      min-height: 100vh;
    }
    .container { max-width: 1080px; margin: 0 auto; padding: 28px 20px 48px; }
    header {
      background: linear-gradient(135deg, #0f172a 0%, #312e81 60%, #4338ca 100%);
      color: #ffffff;
      padding: 24px 28px;
      border-radius: 16px;
      margin-bottom: 20px;
      box-shadow: var(--shadow-md);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 16px;
    }
    .brand { display: flex; flex-direction: column; gap: 4px; }
    header h1 { margin: 0; font-size: 1.5rem; font-weight: 700; letter-spacing: -0.02em; }
    header p { margin: 0; color: #c7d2fe; font-size: 0.92rem; }
    .status-pill {
      display: inline-flex; align-items: center; gap: 8px;
      background: rgba(255, 255, 255, 0.12);
      border: 1px solid rgba(255, 255, 255, 0.2);
      padding: 7px 14px; border-radius: 999px;
      font-size: 0.82rem; font-weight: 600; color: #f8fafc;
      backdrop-filter: blur(6px);
    }
    .status-dot { width: 8px; height: 8px; border-radius: 50%; background: #4ade80; box-shadow: 0 0 8px #4ade80; }
    .notice {
      background: var(--warn-bg); border: 1px solid #fde68a;
      border-left: 4px solid var(--warn-border); color: var(--warn-text);
      padding: 12px 16px; border-radius: 10px; margin-bottom: 22px;
      font-size: 0.88rem; display: flex; align-items: flex-start; gap: 10px;
    }
    .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 22px; align-items: start; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 16px; padding: 24px; box-shadow: var(--shadow-md);
    }
    .card-header {
      display: flex; justify-content: space-between; align-items: center;
      margin-bottom: 16px; padding-bottom: 12px; border-bottom: 1px solid var(--border);
    }
    .card-header h2 { margin: 0; font-size: 1.12rem; font-weight: 700; color: var(--text); }
    .card-subtitle { font-size: 0.8rem; color: var(--muted); font-weight: 500; }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
    .preset-btn {
      display: inline-flex; align-items: center; gap: 6px;
      background: #f1f5f9; color: #334155; border: 1px solid var(--border);
      padding: 7px 12px; border-radius: 8px; font-size: 0.82rem;
      cursor: pointer; font-weight: 600; transition: all 0.15s ease;
    }
    .preset-btn:hover { background: #e2e8f0; border-color: #cbd5e1; transform: translateY(-1px); }
    .fields { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 16px; }
    @media (max-width: 560px) { .fields { grid-template-columns: 1fr; } }
    .field label {
      display: flex; justify-content: space-between;
      font-size: 0.83rem; font-weight: 600; color: #334155; margin-bottom: 5px;
    }
    .field label span.unit { color: var(--muted); font-weight: 500; font-size: 0.78rem; }
    .field input, .field select {
      width: 100%; padding: 9px 12px; border: 1px solid var(--input-border);
      border-radius: 9px; font-size: 0.93rem; color: var(--text); background: #fff;
      transition: border-color 0.15s ease, box-shadow 0.15s ease;
    }
    .field input:focus, .field select:focus {
      outline: none; border-color: var(--primary);
      box-shadow: 0 0 0 3px rgba(79, 70, 229, 0.15);
    }
    .actions { margin-top: 20px; display: flex; gap: 10px; align-items: center; }
    .btn-primary {
      flex: 1; background: var(--primary); color: #ffffff; border: none;
      padding: 12px 18px; border-radius: 10px; font-size: 0.96rem;
      font-weight: 600; cursor: pointer;
      transition: background 0.15s ease, transform 0.1s ease;
      box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
    }
    .btn-primary:hover { background: var(--primary-hover); transform: translateY(-1px); }
    .btn-secondary {
      background: #ffffff; color: #475569; border: 1px solid var(--input-border);
      padding: 11px 16px; border-radius: 10px; font-size: 0.9rem;
      font-weight: 600; cursor: pointer; transition: background 0.15s ease;
    }
    .btn-secondary:hover { background: #f1f5f9; }
    .alert-box { border-radius: 12px; padding: 18px; border: 1px solid transparent; margin-bottom: 16px; }
    .alert-danger { background: var(--danger-bg); border-color: #fecaca; border-left: 4px solid var(--danger-border); color: var(--danger-text); }
    .alert-ok { background: var(--ok-bg); border-color: #bbf7d0; border-left: 4px solid var(--ok-border); color: var(--ok-text); }
    .badge {
      display: inline-flex; align-items: center; gap: 6px;
      padding: 4px 10px; border-radius: 999px; font-size: 0.78rem;
      font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em;
    }
    .badge-danger { background: #fee2e2; color: #991b1b; }
    .badge-ok { background: #dcfce7; color: #166534; }
    .metric-big { font-size: 2.3rem; font-weight: 800; margin: 10px 0 4px; letter-spacing: -0.03em; }
    .progress-wrap {
      position: relative; height: 10px; background: rgba(15, 23, 42, 0.08);
      border-radius: 999px; overflow: hidden; margin: 14px 0 6px;
    }
    .progress-fill { height: 100%; border-radius: 999px; transition: width 0.35s ease; }
    .threshold-line { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #0f172a; opacity: 0.7; }
    .scale-labels { font-size: 0.76rem; display: flex; justify-content: space-between; color: var(--muted); font-weight: 600; }
    .decision-msg {
      font-size: 0.92rem; margin: 0 0 14px; padding: 12px 14px;
      background: #f8fafc; border: 1px solid var(--border); border-radius: 10px; color: var(--text);
    }
    .meta-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 12px; }
    .meta-item { background: #f8fafc; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; text-align: center; }
    .meta-item .meta-label { display: block; font-size: 0.72rem; color: var(--muted); text-transform: uppercase; font-weight: 600; }
    .meta-item .meta-val { font-size: 0.9rem; font-weight: 700; color: var(--text); }
    .small-note { font-size: 0.78rem; color: var(--muted); margin: 0; line-height: 1.45; }
    .empty-state { text-align: center; padding: 28px 14px; color: var(--muted); }
    .empty-icon { font-size: 2.2rem; margin-bottom: 10px; }
    footer { margin-top: 28px; text-align: center; font-size: 0.8rem; color: var(--muted); }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>SmartDelivery ML</h1>
        <p>Estimation du risque de retard avant expédition (pipeline scikit-learn / Joblib)</p>
      </div>
      <div class="status-pill">
        <span class="status-dot"></span>
        Modèle prêt • Seuil d'alerte {{ threshold }}
      </div>
    </header>

    <div class="notice">
      <span>ℹ️</span>
      <div>
        <strong>Cadre d'usage :</strong> Ce score assiste le responsable logistique avant expédition ; il ne remplace pas la décision humaine et une probabilité non calibrée ne constitue pas une certitude.
      </div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="card-header">
          <h2>Caractéristiques de la commande</h2>
          <span class="card-subtitle">9 variables métier</span>
        </div>

        <div class="presets">
          <button type="button" class="preset-btn" onclick="fillPreset('risk')">🔴 Exemple à risque</button>
          <button type="button" class="preset-btn" onclick="fillPreset('normal')">🟢 Exemple nominal</button>
          <button type="button" class="preset-btn" onclick="fillPreset('invalid')">⚠️ Exemple invalide</button>
        </div>

        <form method="post" action="/">
          <div class="fields">
            <div class="field">
              <label for="distance_km">Distance <span class="unit">km</span></label>
              <input id="distance_km" name="distance_km" type="text" value="{{ form_data['distance_km'] }}" required>
            </div>
            <div class="field">
              <label for="poids_kg">Poids <span class="unit">kg</span></label>
              <input id="poids_kg" name="poids_kg" type="text" value="{{ form_data['poids_kg'] }}" required>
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
              <label for="meteo">Météo</label>
              <select id="meteo" name="meteo">
                {% for opt in categories['meteo'] %}
                <option value="{{ opt }}" {% if form_data['meteo'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="type_vehicule">Type de véhicule</label>
              <select id="type_vehicule" name="type_vehicule">
                {% for opt in categories['type_vehicule'] %}
                <option value="{{ opt }}" {% if form_data['type_vehicule'] == opt %}selected{% endif %}>{{ opt }}</option>
                {% endfor %}
              </select>
            </div>
            <div class="field">
              <label for="heure_expedition">Heure d'expédition <span class="unit">0–23 h</span></label>
              <input id="heure_expedition" name="heure_expedition" type="text" value="{{ form_data['heure_expedition'] }}" required>
            </div>
            <div class="field">
              <label for="nombre_colis">Nombre de colis <span class="unit">entier</span></label>
              <input id="nombre_colis" name="nombre_colis" type="text" value="{{ form_data['nombre_colis'] }}" required>
            </div>
            <div class="field" style="grid-column: 1 / -1;">
              <label for="delai_prevu_min">Délai prévu <span class="unit">minutes</span></label>
              <input id="delai_prevu_min" name="delai_prevu_min" type="text" value="{{ form_data['delai_prevu_min'] }}" required>
            </div>
          </div>
          <div class="actions">
            <button type="submit" class="btn-primary">Estimer le risque de retard</button>
            <button type="button" class="btn-secondary" onclick="fillPreset('normal')">Réinitialiser</button>
          </div>
        </form>
      </div>

      <div class="card">
        <div class="card-header">
          <h2>Résultat de l'analyse</h2>
          <span class="card-subtitle">Inférence temps réel</span>
        </div>

        {% if error %}
        <div class="alert-box alert-danger">
          <span class="badge badge-danger">Erreur de validation</span>
          <p style="margin: 10px 0 0; font-size: 0.92rem;"><strong>Saisie invalide :</strong> {{ error }}</p>
        </div>
        <p class="small-note">Corrigez le champ signalé puis relancez la prédiction. Aucune estimation n'est produite sur des données incohérentes.</p>
        {% elif result %}
        <div class="alert-box {% if result['alerte'] %}alert-danger{% else %}alert-ok{% endif %}">
          <span class="badge {% if result['alerte'] %}badge-danger{% else %}badge-ok{% endif %}">
            {% if result['alerte'] %}Alerte retard (&ge; {{ threshold }}){% else %}Risque modéré (&lt; {{ threshold }}){% endif %}
          </span>
          <div class="metric-big">{{ result['probabilite_pct'] }} %</div>
          <div style="font-size: 0.92rem;"><strong>Classe prédite :</strong> {{ result['libelle_classe'] }} (classe {{ result['classe_predite'] }})</div>

          <div class="progress-wrap" title="Seuil d'alerte à 50 %">
            <div class="progress-fill" style="width: {{ result['probabilite_pct'] }}%; background: {% if result['alerte'] %}#ef4444{% else %}#22c55e{% endif %};"></div>
            <div class="threshold-line"></div>
          </div>
          <div class="scale-labels">
            <span>0 %</span><span>Seuil 50 %</span><span>100 %</span>
          </div>
        </div>

        <div class="decision-msg">{{ result['message_decision'] }}</div>

        <div class="meta-grid">
          <div class="meta-item">
            <span class="meta-label">Probabilité</span>
            <span class="meta-val">{{ result['probabilite_retard'] }}</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">Seuil</span>
            <span class="meta-val">{{ result['seuil_alerte'] }}</span>
          </div>
          <div class="meta-item">
            <span class="meta-label">Latence</span>
            <span class="meta-val">{{ result['latence_ms'] }} ms</span>
          </div>
        </div>
        <p class="small-note">Limite : modèle entraîné sur données synthétiques (livraisons.csv, n=2000). Probabilité non calibrée.</p>
        {% else %}
        <div class="empty-state">
          <div class="empty-icon">📦</div>
          <p style="margin: 0 0 8px; font-weight: 600; color: var(--text);">En attente d'analyse</p>
          <p style="margin: 0; font-size: 0.88rem;">Renseignez les 9 variables de la commande puis cliquez sur <strong>Estimer le risque de retard</strong> pour obtenir la classe prédite, la probabilité et l'alerte au seuil de 0,5.</p>
        </div>
        {% endif %}
      </div>
    </div>

    <footer>
      SmartDelivery ML — Prototype d'aide à la décision logistique • API disponible sur <code>POST /api/predict</code>
    </footer>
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
