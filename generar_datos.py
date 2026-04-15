"""
generar_datos.py
----------------
Genera un dataset sintético de fraude en tarjetas de crédito
que replica las propiedades estadísticas del dataset real de Kaggle
(Credit Card Fraud Detection - ULB Machine Learning Group).

Si tienes el dataset real de Kaggle, coloca 'creditcard.csv'
en la carpeta 'data/' y este script se saltará.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
np.random.seed(SEED)

OUTPUT_PATH = os.path.join("data", "creditcard.csv")


def generar_dataset():
    print("Generando dataset sintético de fraude en tarjetas de crédito...")
    n_total = 284807
    n_fraude = 492
    n_normal = n_total - n_fraude

    # --- TRANSACCIONES NORMALES ---
    # 28 features tipo PCA (V1-V28): distribución normal con leve correlación
    cov_base = np.eye(28) + 0.1 * np.random.randn(28, 28)
    cov_normal = cov_base @ cov_base.T / 28
    V_normal = np.random.multivariate_normal(np.zeros(28), cov_normal, n_normal)

    # Amount: log-normal centrada en ~88€
    amount_normal = np.random.lognormal(mean=3.5, sigma=1.5, size=n_normal)
    amount_normal = np.clip(amount_normal, 0.01, 25691)

    # Time: distribuido uniformemente a lo largo de 48h
    time_normal = np.sort(np.random.uniform(0, 172800, n_normal))

    # --- TRANSACCIONES FRAUDULENTAS ---
    # Perfil diferente: montos más pequeños, distribución V desplazada
    means_fraude = np.random.uniform(-2, 2, 28)
    cov_fraude = np.eye(28) * 1.5
    V_fraude = np.random.multivariate_normal(means_fraude, cov_fraude, n_fraude)

    # Fraudes: montos pequeños típicamente (card testing) o grandes
    amount_fraude = np.concatenate([
        np.random.lognormal(mean=1.5, sigma=1.0, size=int(n_fraude * 0.7)),
        np.random.lognormal(mean=4.5, sigma=0.8, size=n_fraude - int(n_fraude * 0.7))
    ])
    amount_fraude = np.clip(amount_fraude, 0.01, 2125)

    time_fraude = np.random.uniform(0, 172800, n_fraude)

    # --- COMBINAR ---
    V_cols = [f"V{i}" for i in range(1, 29)]

    df_normal = pd.DataFrame(V_normal, columns=V_cols)
    df_normal["Time"] = time_normal
    df_normal["Amount"] = amount_normal
    df_normal["Class"] = 0

    df_fraude = pd.DataFrame(V_fraude, columns=V_cols)
    df_fraude["Time"] = time_fraude
    df_fraude["Amount"] = amount_fraude
    df_fraude["Class"] = 1

    df = pd.concat([df_normal, df_fraude], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Reordenar columnas igual que Kaggle
    cols = ["Time"] + V_cols + ["Amount", "Class"]
    df = df[cols]

    os.makedirs("data", exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Dataset guardado en '{OUTPUT_PATH}'")
    print(f"  Total transacciones : {len(df):,}")
    print(f"  Normales            : {(df.Class==0).sum():,}")
    print(f"  Fraudulentas        : {(df.Class==1).sum():,}")
    print(f"  Tasa de fraude      : {(df.Class==1).mean()*100:.3f}%")
    return df


if __name__ == "__main__":
    if os.path.exists(OUTPUT_PATH):
        print(f"Dataset ya existe en '{OUTPUT_PATH}'. Cargando...")
        df = pd.read_csv(OUTPUT_PATH)
    else:
        df = generar_dataset()
    print("\nPrimeras filas:")
    print(df.head())
