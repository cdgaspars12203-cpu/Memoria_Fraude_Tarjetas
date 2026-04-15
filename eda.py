"""
eda.py
------
Análisis Exploratorio de Datos (EDA)
Genera todas las figuras de análisis descriptivo del dataset.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
FIGURAS = "figuras"
os.makedirs(FIGURAS, exist_ok=True)

COLORES = {"normal": "#4C72B0", "fraude": "#DD4949"}


def cargar_datos():
    ruta = os.path.join("data", "creditcard.csv")
    if not os.path.exists(ruta):
        print("Dataset no encontrado. Ejecuta primero: python generar_datos.py")
        exit(1)
    df = pd.read_csv(ruta)
    print(f"Dataset cargado: {len(df):,} transacciones")
    return df


def fig1_distribucion_clases(df):
    """Figura 1: Distribución desbalanceada de clases."""
    conteo = df["Class"].value_counts()
    porcentajes = df["Class"].value_counts(normalize=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Distribución de Clases en el Dataset", fontsize=15, fontweight="bold", y=1.02)

    # Barras
    bars = axes[0].bar(
        ["Normal (0)", "Fraude (1)"],
        conteo.values,
        color=[COLORES["normal"], COLORES["fraude"]],
        edgecolor="white", linewidth=1.5, width=0.5
    )
    axes[0].set_title("Conteo absoluto")
    axes[0].set_ylabel("Número de transacciones")
    for bar, val in zip(bars, conteo.values):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                     f"{val:,}", ha="center", va="bottom", fontweight="bold")
    axes[0].set_ylim(0, conteo.max() * 1.15)

    # Pastel
    wedges, texts, autotexts = axes[1].pie(
        conteo.values,
        labels=["Normal", "Fraude"],
        autopct="%1.3f%%",
        colors=[COLORES["normal"], COLORES["fraude"]],
        startangle=90,
        explode=(0, 0.08),
        textprops={"fontsize": 12}
    )
    autotexts[1].set_fontweight("bold")
    autotexts[1].set_color("white")
    axes[1].set_title("Proporción porcentual")

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig1_distribucion_clases.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig2_distribucion_amount(df):
    """Figura 2: Distribución del importe por clase."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribución del Importe de la Transacción por Clase",
                 fontsize=14, fontweight="bold")

    normal = df[df.Class == 0]["Amount"]
    fraude = df[df.Class == 1]["Amount"]

    # Histograma log-scale
    axes[0].hist(normal, bins=80, alpha=0.6, color=COLORES["normal"],
                 label=f"Normal (n={len(normal):,})", density=True)
    axes[0].hist(fraude, bins=40, alpha=0.7, color=COLORES["fraude"],
                 label=f"Fraude (n={len(fraude):,})", density=True)
    axes[0].set_xlabel("Importe (€)")
    axes[0].set_ylabel("Densidad")
    axes[0].set_title("Distribución (escala lineal)")
    axes[0].legend()
    axes[0].set_xlim(0, 800)

    # Boxplot
    data_box = [normal[normal < np.percentile(normal, 99)],
                fraude[fraude < np.percentile(fraude, 99)]]
    bp = axes[1].boxplot(data_box, patch_artist=True,
                         labels=["Normal", "Fraude"],
                         medianprops=dict(color="white", linewidth=2))
    bp["boxes"][0].set_facecolor(COLORES["normal"])
    bp["boxes"][1].set_facecolor(COLORES["fraude"])
    axes[1].set_ylabel("Importe (€)")
    axes[1].set_title("Boxplot del importe (sin outliers extremos)")

    # Estadísticas en texto
    stats = (f"Normal  — Mediana: {normal.median():.1f}€  Media: {normal.mean():.1f}€\n"
             f"Fraude  — Mediana: {fraude.median():.1f}€  Media: {fraude.mean():.1f}€")
    fig.text(0.5, -0.02, stats, ha="center", fontsize=10,
             bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig2_distribucion_amount.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig3_features_v(df):
    """Figura 3: Comparación de features V para normal vs fraude."""
    v_cols = [f"V{i}" for i in range(1, 15)]
    normal = df[df.Class == 0][v_cols]
    fraude = df[df.Class == 1][v_cols]

    fig, axes = plt.subplots(2, 7, figsize=(18, 7))
    fig.suptitle("Distribución de Features V1–V14: Normal vs Fraude",
                 fontsize=14, fontweight="bold")
    axes = axes.flatten()

    for i, col in enumerate(v_cols):
        axes[i].hist(normal[col], bins=50, alpha=0.5, color=COLORES["normal"],
                     density=True, label="Normal")
        axes[i].hist(fraude[col], bins=30, alpha=0.6, color=COLORES["fraude"],
                     density=True, label="Fraude")
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("")
        axes[i].tick_params(labelsize=8)

    handles = [mpatches.Patch(color=COLORES["normal"], alpha=0.6, label="Normal"),
               mpatches.Patch(color=COLORES["fraude"], alpha=0.7, label="Fraude")]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.04), fontsize=11)

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig3_features_v.png")
    plt.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig4_correlacion(df):
    """Figura 4: Mapa de correlación de features."""
    sample = df.sample(min(5000, len(df)), random_state=42)
    v_cols = [f"V{i}" for i in range(1, 20)] + ["Amount", "Class"]
    corr = sample[v_cols].corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                annot=False, linewidths=0.3, ax=ax,
                cbar_kws={"shrink": 0.8, "label": "Correlación de Pearson"})
    ax.set_title("Mapa de Correlación entre Features V1–V19, Amount y Class",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig4_correlacion.png")
    plt.savefig(ruta, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def fig5_tiempo(df):
    """Figura 5: Transacciones en el tiempo."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Distribución Temporal de Transacciones", fontsize=14, fontweight="bold")

    normal = df[df.Class == 0]
    fraude = df[df.Class == 1]

    axes[0].hist(normal["Time"] / 3600, bins=48, alpha=0.6,
                 color=COLORES["normal"], label="Normal", density=True)
    axes[0].hist(fraude["Time"] / 3600, bins=24, alpha=0.7,
                 color=COLORES["fraude"], label="Fraude", density=True)
    axes[0].set_xlabel("Horas transcurridas")
    axes[0].set_ylabel("Densidad")
    axes[0].set_title("Distribución temporal")
    axes[0].legend()

    # Fraudes por hora
    df["hora"] = (df["Time"] // 3600).astype(int)
    fraudes_hora = df[df.Class == 1].groupby("hora").size()
    axes[1].bar(fraudes_hora.index, fraudes_hora.values,
                color=COLORES["fraude"], alpha=0.8, edgecolor="white")
    axes[1].set_xlabel("Hora del día (aprox.)")
    axes[1].set_ylabel("Número de fraudes")
    axes[1].set_title("Fraudes detectados por franja horaria")

    plt.tight_layout()
    ruta = os.path.join(FIGURAS, "fig5_tiempo.png")
    plt.savefig(ruta, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Guardada: {ruta}")


def resumen_estadistico(df):
    """Imprime el resumen estadístico."""
    print("\n" + "="*55)
    print("  RESUMEN ESTADÍSTICO DEL DATASET")
    print("="*55)
    print(f"  Total transacciones : {len(df):>10,}")
    print(f"  Normales (Class=0)  : {(df.Class==0).sum():>10,}  ({(df.Class==0).mean()*100:.3f}%)")
    print(f"  Fraudulentas (Cl=1) : {(df.Class==1).sum():>10,}  ({(df.Class==1).mean()*100:.3f}%)")
    print(f"  Features            : {df.shape[1]-1:>10}")
    print(f"  Valores nulos       : {df.isnull().sum().sum():>10}")
    print(f"  Importe normal (€)  : media={df[df.Class==0].Amount.mean():.2f}, "
          f"mediana={df[df.Class==0].Amount.median():.2f}")
    print(f"  Importe fraude (€)  : media={df[df.Class==1].Amount.mean():.2f}, "
          f"mediana={df[df.Class==1].Amount.median():.2f}")
    print("="*55 + "\n")


def ejecutar_eda(df=None):
    if df is None:
        df = cargar_datos()
    resumen_estadistico(df)
    print("Generando figuras EDA...")
    fig1_distribucion_clases(df)
    fig2_distribucion_amount(df)
    fig3_features_v(df)
    fig4_correlacion(df)
    fig5_tiempo(df)
    print("✓ EDA completado. Figuras guardadas en 'figuras/'")
    return df


if __name__ == "__main__":
    ejecutar_eda()
