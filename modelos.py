"""
modelos.py
----------
Preprocesamiento, entrenamiento y evaluación de modelos de detección de fraude.
Modelos incluidos:
  1. Regresión Logística
  2. Random Forest
  3. XGBoost (requiere xgboost instalado)

Técnicas aplicadas:
  - Normalización StandardScaler
  - Manejo del desbalanceo: class_weight='balanced' + SMOTE (opcional)
  - Validación cruzada estratificada
  - Métricas: Precision, Recall, F1, ROC-AUC, AUPRC
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score
)

try:
    from xgboost import XGBClassifier
    XGBOOST_DISPONIBLE = True
except ImportError:
    XGBOOST_DISPONIBLE = False
    print("XGBoost no disponible. Se usarán Regresión Logística y Random Forest.")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_DISPONIBLE = True
except ImportError:
    SMOTE_DISPONIBLE = False

sns.set_theme(style="whitegrid", font_scale=1.1)
FIGURAS = "figuras"
MODELOS_DIR = "modelos"
os.makedirs(FIGURAS, exist_ok=True)
os.makedirs(MODELOS_DIR, exist_ok=True)

SEED = 42
COLORES_MOD = {"Regresión Logística": "#4C72B0",
               "Random Forest": "#55A868",
               "XGBoost": "#DD4949"}


# ─────────────────────────────────────────────
# 1. CARGA Y PREPROCESAMIENTO
# ─────────────────────────────────────────────

def cargar_y_preparar():
    """Carga el dataset, normaliza y separa train/test."""
    ruta = os.path.join("data", "creditcard.csv")
    if not os.path.exists(ruta):
        print("Dataset no encontrado. Ejecuta primero: python generar_datos.py")
        exit(1)

    df = pd.read_csv(ruta)
    print(f"Dataset cargado: {len(df):,} transacciones")

    # Features y target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Normalizar Time y Amount (V1-V28 ya están normalizadas tipo PCA)
    scaler = StandardScaler()
    X_scaled = X.copy()
    X_scaled[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])

    # División estratificada 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=SEED, stratify=y
    )

    print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
    print(f"Fraudes en train: {y_train.sum():,} | en test: {y_test.sum():,}")

    # Guardar scaler
    joblib.dump(scaler, os.path.join(MODELOS_DIR, "scaler.pkl"))

    return X_train, X_test, y_train, y_test, scaler


# ─────────────────────────────────────────────
# 2. ENTRENAMIENTO DE MODELOS
# ─────────────────────────────────────────────

def entrenar_modelos(X_train, y_train):
    """Entrena todos los modelos y los devuelve."""
    modelos = {}

    print("\n→ Entrenando Regresión Logística...")
    lr = LogisticRegression(
        class_weight="balanced", max_iter=1000,
        random_state=SEED, C=0.1
    )
    lr.fit(X_train, y_train)
    modelos["Regresión Logística"] = lr
    joblib.dump(lr, os.path.join(MODELOS_DIR, "logistic_regression.pkl"))
    print("  ✓ Regresión Logística entrenada")

    print("→ Entrenando Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=100, class_weight="balanced",
        max_depth=10, n_jobs=-1, random_state=SEED
    )
    rf.fit(X_train, y_train)
    modelos["Random Forest"] = rf
    joblib.dump(rf, os.path.join(MODELOS_DIR, "random_forest.pkl"))
    print("  ✓ Random Forest entrenado")

    if XGBOOST_DISPONIBLE:
        print("→ Entrenando XGBoost...")
        scale_pos = (y_train == 0).sum() / (y_train == 1).sum()
        xgb = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pos, use_label_encoder=False,
            eval_metric="logloss", random_state=SEED, n_jobs=-1
        )
        xgb.fit(X_train, y_train)
        modelos["XGBoost"] = xgb
        joblib.dump(xgb, os.path.join(MODELOS_DIR, "xgboost.pkl"))
        print("  ✓ XGBoost entrenado")

    return modelos


# ─────────────────────────────────────────────
# 3. EVALUACIÓN Y FIGURAS
# ─────────────────────────────────────────────

def evaluar_modelos(modelos, X_test, y_test):
    """Evalúa todos los modelos y genera métricas."""
    resultados = {}

    for nombre, modelo in modelos.items():
        y_pred = modelo.predict(X_test)
        y_proba = modelo.predict_proba(X_test)[:, 1]

        resultados[nombre] = {
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "roc_auc":   roc_auc_score(y_test, y_proba),
            "auprc":     average_precision_score(y_test, y_proba),
            "y_pred":    y_pred,
            "y_proba":   y_proba,
        }

        print(f"\n{'='*50}")
        print(f"  {nombre}")
        print(f"{'='*50}")
        print(classification_report(y_test, y_pred,
                                    target_names=["Normal", "Fraude"]))
        print(f"  ROC-AUC : {resultados[nombre]['roc_auc']:.4f}")
        print(f"  AUPRC   : {resultados[nombre]['auprc']:.4f}")

    return resultados


def fig6_matrices_confusion(modelos, X_test, y_test, resultados):
    """Figura 6: Matrices de confusión."""
    n = len(modelos)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]
    fig.suptitle("Matrices de Confusión por Modelo",
                 fontsize=14, fontweight="bold")

    for ax, (nombre, r) in zip(axes, resultados.items()):
        cm = confusion_matrix(y_test, r["y_pred"])
        cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Normal", "Fraude"],
                    yticklabels=["Normal", "Fraude"],
                    linewidths=1, linecolor="white",
                    cbar=False, annot_kws={"size": 14, "weight": "bold"})

        # Añadir porcentajes
        for i in range(2):
            for j in range(2):
                ax.text(j + 0.5, i + 0.72, f"({cm_pct[i,j]:.1f}%)",
                        ha="center", va="center", fontsize=10, color="gray")

        ax.set_title(f"{nombre}\nF1={r['f1']:.3f}  ROC-AUC={r['roc_auc']:.3f}",
                     fontsize=11)
        ax.set_ylabel("Clase Real")
        ax.set_xlabel("Clase Predicha")

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig6_matrices_confusion.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig7_curvas_roc(resultados, y_test):
    """Figura 7: Curvas ROC comparativas."""
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Clasificador aleatorio (AUC=0.50)")

    for nombre, r in resultados.items():
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        color = COLORES_MOD.get(nombre, "gray")
        ax.plot(fpr, tpr, lw=2.5, color=color,
                label=f"{nombre} (AUC = {r['roc_auc']:.4f})")

    ax.fill_between([0, 1], [0, 0], [0, 1], alpha=0.05, color="gray")
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([-0.01, 1.05])
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=12)
    ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)", fontsize=12)
    ax.set_title("Curvas ROC — Comparación de Modelos", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(True, alpha=0.4)

    ruta = os.path.join(FIGURAS, "fig7_curvas_roc.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig8_precision_recall(resultados, y_test):
    """Figura 8: Curvas Precision-Recall."""
    fig, ax = plt.subplots(figsize=(8, 6))
    baseline = y_test.mean()
    ax.axhline(y=baseline, color="k", linestyle="--", lw=1.5,
               label=f"Línea base (AUPRC = {baseline:.4f})")

    for nombre, r in resultados.items():
        precision, recall, _ = precision_recall_curve(y_test, r["y_proba"])
        color = COLORES_MOD.get(nombre, "gray")
        ax.plot(recall, precision, lw=2.5, color=color,
                label=f"{nombre} (AUPRC = {r['auprc']:.4f})")

    ax.set_xlim([0.0, 1.01])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall (Sensibilidad)", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Curvas Precision-Recall — Comparación de Modelos",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.grid(True, alpha=0.4)

    ruta = os.path.join(FIGURAS, "fig8_precision_recall.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig9_comparativa_metricas(resultados):
    """Figura 9: Comparativa de métricas entre modelos."""
    metricas = ["precision", "recall", "f1", "roc_auc", "auprc"]
    etiquetas = ["Precisión", "Recall", "F1-Score", "ROC-AUC", "AUPRC"]

    modelos_nombres = list(resultados.keys())
    n_modelos = len(modelos_nombres)
    x = np.arange(len(metricas))
    ancho = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (nombre, r) in enumerate(resultados.items()):
        vals = [r[m] for m in metricas]
        offset = (i - n_modelos / 2 + 0.5) * ancho
        bars = ax.bar(x + offset, vals, ancho,
                      label=nombre,
                      color=list(COLORES_MOD.values())[i % len(COLORES_MOD)],
                      edgecolor="white", linewidth=0.8, alpha=0.9)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8.5,
                    fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(etiquetas, fontsize=11)
    ax.set_ylabel("Valor de la Métrica", fontsize=12)
    ax.set_ylim(0, 1.12)
    ax.set_title("Comparativa de Métricas de Rendimiento por Modelo",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, axis="y", alpha=0.4)

    ruta = os.path.join(FIGURAS, "fig9_comparativa_metricas.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig10_importancia_features(modelos, X_train):
    """Figura 10: Importancia de features (Random Forest)."""
    if "Random Forest" not in modelos:
        return
    rf = modelos["Random Forest"]
    importancias = pd.Series(rf.feature_importances_, index=X_train.columns)
    top15 = importancias.nlargest(15).sort_values()

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(top15)))
    top15.plot(kind="barh", ax=ax, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Importancia (Gini)", fontsize=12)
    ax.set_title("Top 15 Features más Importantes — Random Forest",
                 fontsize=13, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.4)
    for i, val in enumerate(top15.values):
        ax.text(val + 0.001, i, f"{val:.4f}", va="center", fontsize=9)

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig10_importancia_features.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def guardar_resultados(resultados):
    """Guarda métricas en JSON."""
    res_json = {}
    for nombre, r in resultados.items():
        res_json[nombre] = {
            k: float(v) for k, v in r.items()
            if k not in ("y_pred", "y_proba")
        }
    with open(os.path.join(MODELOS_DIR, "resultados.json"), "w", encoding="utf-8") as f:
        json.dump(res_json, f, indent=2, ensure_ascii=False)
    print(f"\n  Métricas guardadas en '{MODELOS_DIR}/resultados.json'")


def ejecutar_modelos():
    X_train, X_test, y_train, y_test, scaler = cargar_y_preparar()

    print("\nEntrenando modelos...")
    modelos = entrenar_modelos(X_train, y_train)

    print("\nEvaluando modelos...")
    resultados = evaluar_modelos(modelos, X_test, y_test)

    print("\nGenerando figuras de resultados...")
    fig6_matrices_confusion(modelos, X_test, y_test, resultados)
    fig7_curvas_roc(resultados, y_test)
    fig8_precision_recall(resultados, y_test)
    fig9_comparativa_metricas(resultados)
    fig10_importancia_features(modelos, X_train)

    guardar_resultados(resultados)
    print("\n✓ Modelos completados. Figuras en 'figuras/', modelos en 'modelos/'")
    return resultados


if __name__ == "__main__":
    ejecutar_modelos()
