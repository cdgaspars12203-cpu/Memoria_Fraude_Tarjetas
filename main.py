"""
main.py
-------
Punto de entrada del proyecto: Detección de Fraude en Tarjetas de Crédito
Asignatura: Aplicaciones de Big Data — Máster en Ingeniería Informática
Universidad de Almería
Autores: Alejandro Ignacio González Palma | Cristian David Gaspar Soto

Ejecutar:
    python main.py
"""

import os
import time

print("=" * 60)
print("  DETECCIÓN DE FRAUDE EN TARJETAS DE CRÉDITO")
print("  Aplicaciones de Big Data — UAL")
print("=" * 60)

# ── PASO 1: Generar / cargar dataset ──────────────────────────
print("\n[1/3] DATOS")
from generar_datos import generar_dataset
import pandas as pd

ruta_csv = os.path.join("data", "creditcard.csv")
if not os.path.exists(ruta_csv):
    df = generar_dataset()
else:
    print(f"Dataset encontrado en '{ruta_csv}'. Cargando...")
    df = pd.read_csv(ruta_csv)
    print(f"  {len(df):,} transacciones cargadas.")

# ── PASO 2: Análisis Exploratorio ─────────────────────────────
print("\n[2/3] ANÁLISIS EXPLORATORIO (EDA)")
t0 = time.time()
from eda import ejecutar_eda
ejecutar_eda(df)
print(f"  EDA completado en {time.time()-t0:.1f}s")

# ── PASO 3: Modelos ───────────────────────────────────────────
print("\n[3/3] ENTRENAMIENTO Y EVALUACIÓN DE MODELOS")
t0 = time.time()
from modelos import ejecutar_modelos
resultados = ejecutar_modelos()
print(f"  Modelos completados en {time.time()-t0:.1f}s")

# ── RESUMEN FINAL ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("  RESUMEN DE RESULTADOS")
print("=" * 60)
for nombre, r in resultados.items():
    print(f"\n  {nombre}:")
    print(f"    F1-Score  : {r['f1']:.4f}")
    print(f"    ROC-AUC   : {r['roc_auc']:.4f}")
    print(f"    Precision : {r['precision']:.4f}")
    print(f"    Recall    : {r['recall']:.4f}")

print("\n✓ Proyecto completado.")
print("  → Figuras guardadas en: figuras/")
print("  → Modelos guardados en: modelos/")
print("=" * 60)
