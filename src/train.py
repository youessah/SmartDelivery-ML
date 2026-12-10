"""Entrainement, validation croisee et evaluation finale du pipeline SmartDelivery ML."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALERT_THRESHOLD,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    DATA_PATH,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    ID_COLUMN,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def build_preprocessor() -> ColumnTransformer:
    """Construit le ColumnTransformer sans fuite de donnees."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_candidate_models() -> Dict[str, Any]:
    """Retourne les deux modeles candidats specifies dans le cahier des charges."""
    return {
        "LogisticRegression": LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
        ),
    }


def _plot_cv_comparison(cv_summary: Dict[str, Dict[str, Dict[str, float]]], out_path: Path) -> None:
    metrics = ["accuracy", "precision_retard", "recall_retard", "f1_retard", "roc_auc"]
    labels = ["Accuracy", "Precision\n(retard)", "Recall\n(retard)", "F1\n(retard)", "AUC-ROC"]
    lr_vals = [cv_summary["LogisticRegression"][m]["mean"] * 100 for m in metrics]
    rf_vals = [cv_summary["RandomForestClassifier"][m]["mean"] * 100 for m in metrics]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=150)
    b1 = ax.bar(x - width / 2, lr_vals, width, label="LogisticRegression", color="#1d4ed8")
    b2 = ax.bar(x + width / 2, rf_vals, width, label="RandomForestClassifier", color="#0f766e")

    ax.axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.1, label="Cible Recall (75 %)")
    ax.axhline(70.0, color="#d97706", linestyle=":", linewidth=1.2, label="Cible F1 (70 %)")

    ax.set_ylabel("Score (%)")
    ax.set_title("Validation croisee stratifiee (5 folds sur entrainement, n=1600)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix(cm: np.ndarray, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4), dpi=150)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["A l'heure (0)", "Retard (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Matrice de confusion - Test final ({model_name}, n=400)")
    ax.set_xlabel("Classe predite")
    ax.set_ylabel("Classe reelle")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curve(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.4), dpi=150)
    RocCurveDisplay.from_estimator(pipeline, X_test, y_test, ax=ax, name=model_name, color="#1d4ed8")
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748b", label="Hasard (AUC = 0.50)")
    ax.set_title("Courbe ROC sur le jeu de test final")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_lr_coefficients(pipeline: Pipeline, out_path: Path) -> None:
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return
    preproc = pipeline.named_steps["preprocessor"]
    feature_names = preproc.get_feature_names_out()
    coefs = classifier.coef_[0]
    order = np.argsort(np.abs(coefs))
    top_idx = order[-12:]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=150)
    colors = ["#dc2626" if c > 0 else "#0284c7" for c in coefs[top_idx]]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in feature_names[top_idx]]
    ax.barh(clean_names, coefs[top_idx], color=colors)
    ax.axvline(0, color="#334155", linewidth=0.8)
    ax.set_title("Poids des variables (LogisticRegression - rouge = augmente le risque)")
    ax.set_xlabel("Coefficient standardise (log-odds)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> Dict[str, Any]:
    """Execute le workflow complet d'entrainement, selection et sauvegarde."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    dtypes_map = {col: str(dt) for col, dt in df.dtypes.items()}
    duplicate_rows = int(df.duplicated().sum())
    target_counts = {str(k): int(v) for k, v in df[TARGET_COLUMN].value_counts().sort_index().items()}

    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "precision_retard": "precision",
        "recall_retard": "recall",
        "f1_retard": "f1",
        "roc_auc": "roc_auc",
    }

    cv_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, estimator in build_candidate_models().items():
        candidate_pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        scores = cross_validate(candidate_pipe, X_train, y_train, cv=cv, scoring=scoring)
        cv_summary[name] = {
            metric: {
                "mean": round(float(scores[f"test_{metric}"].mean()), 4),
                "std": round(float(scores[f"test_{metric}"].std()), 4),
            }
            for metric in scoring
        }

    # Selection fondee sur recall_retard et f1_retard en validation croisee
    selected_name = max(
        cv_summary.keys(),
        key=lambda m: (
            cv_summary[m]["recall_retard"]["mean"],
            cv_summary[m]["f1_retard"]["mean"],
        ),
    )

    selected_estimator = build_candidate_models()[selected_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", selected_estimator),
        ]
    )
    final_pipeline.fit(X_train, y_train)

    # Evaluation unique sur le jeu de test final
    t0_batch = time.perf_counter()
    y_prob = final_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= ALERT_THRESHOLD).astype(int)
    batch_latency_ms = (time.perf_counter() - t0_batch) * 1000.0

    # Mesure de latence unitaire (1 commande)
    sample_row = X_test.iloc[[0]]
    single_times = []
    for _ in range(25):
        t0 = time.perf_counter()
        _ = final_pipeline.predict_proba(sample_row)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    test_metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_retard": round(float(precision_score(y_test, y_pred)), 4),
        "recall_retard": round(float(recall_score(y_test, y_pred)), 4),
        "f1_retard": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "batch_400_latency_ms": round(batch_latency_ms, 3),
        "single_prediction_mean_ms": round(float(np.mean(single_times)), 3),
        "single_prediction_max_ms": round(float(np.max(single_times)), 3),
    }

    joblib.dump(final_pipeline, model_path)

    _plot_cv_comparison(cv_summary, figures_dir / "cv_comparison.png")
    _plot_confusion_matrix(cm, selected_name, figures_dir / "confusion_matrix.png")
    _plot_roc_curve(final_pipeline, X_test, y_test, selected_name, figures_dir / "roc_curve.png")
    _plot_lr_coefficients(final_pipeline, figures_dir / "feature_coefficients.png")

    report: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(data_path),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "excluded_columns": [ID_COLUMN, TARGET_COLUMN],
            "features_used": FEATURE_COLUMNS,
            "dtypes": dtypes_map,
            "missing_values": missing_counts,
            "duplicate_rows": duplicate_rows,
            "target_distribution": target_counts,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "alert_threshold": ALERT_THRESHOLD,
        "cv_results": cv_summary,
        "selected_model": selected_name,
        "test_results": test_metrics,
        "artifacts": {
            "pipeline_joblib": str(model_path),
            "figures": [
                str(figures_dir / "cv_comparison.png"),
                str(figures_dir / "confusion_matrix.png"),
                str(figures_dir / "roc_curve.png"),
                str(figures_dir / "feature_coefficients.png"),
            ],
        },
    }

    metrics_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
