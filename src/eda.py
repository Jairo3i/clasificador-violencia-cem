"""Análisis exploratorio (EDA) SOLO sobre train, para no mirar el test antes de evaluar.

Uso:  python src/eda.py
Genera figuras en reports/figures y tablas en reports/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
TRAIN = RAIZ / "data" / "processed" / "train.parquet"
FIG = RAIZ / "reports" / "figures"
REP = RAIZ / "reports"
OBJ = "TIPO_VIOLENCIA"

# Paleta categórica validada (daltonismo y separación) y orden fijo de las clases
CLASES = ["Psicológica", "Física", "Sexual"]
COLORES = {"Psicológica": "#257de0", "Física": "#f47230", "Sexual": "#00b894"}
TEXTO, TEXTO2, GRILLA = "#1f1f1f", "#5c5c5c", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRILLA, "axes.labelcolor": TEXTO2,
    "xtick.color": TEXTO2, "ytick.color": TEXTO2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def cramer_v(x: pd.Series, y: pd.Series) -> float:
    """V de Cramér entre una variable (tratada como categórica) y la clase. 0 = nada, 1 = la determina."""
    t = pd.crosstab(x.fillna("No marcado").astype(str), y).values
    if t.shape[0] < 2:
        return 0.0
    n = t.sum()
    esp = np.outer(t.sum(1), t.sum(0)) / n
    chi2 = ((t - esp) ** 2 / esp).sum()
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1))))


def fig_clases(y):
    p = y.value_counts(normalize=True).reindex(CLASES) * 100
    n = y.value_counts().reindex(CLASES)
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(CLASES[::-1], p[::-1], color=[COLORES[c] for c in CLASES[::-1]], height=0.6)
    for i, c in enumerate(CLASES[::-1]):
        ax.text(p[c] + 0.8, i, f"{p[c]:.1f} %  (n = {n[c]:,})", va="center", color=TEXTO)
    ax.set_xlim(0, 60); ax.set_xlabel("% de casos en train")
    ax.xaxis.grid(True, color=GRILLA); ax.set_axisbelow(True)
    ax.set_title("Distribución de la variable objetivo (train)", loc="left")
    fig.savefig(FIG / "01_distribucion_clases.png"); plt.close(fig)


def fig_edad(df):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bins = np.arange(0, 91, 2)
    for c in CLASES:
        e = df.loc[df[OBJ] == c, "EDAD_VICTIMA"].dropna()
        h, b = np.histogram(e, bins=bins, density=True)
        ax.plot(b[:-1] + 1, h * 100, color=COLORES[c], lw=2, label=f"{c} (mediana {e.median():.0f})")
    ax.set_xlabel("Edad de la víctima (años)"); ax.set_ylabel("% de la clase por año")
    ax.yaxis.grid(True, color=GRILLA); ax.set_axisbelow(True)
    ax.legend(frameon=False)
    ax.set_title("Edad de la víctima según tipo de violencia (train)", loc="left")
    fig.savefig(FIG / "02_edad_por_clase.png"); plt.close(fig)


def fig_composicion(df, col, nombre, archivo, top=8):
    """Barras 100 % apiladas: qué tipo de violencia predomina en cada categoría."""
    s = df[col].fillna("No marcado")
    cats = s.value_counts().head(top).index
    t = pd.crosstab(s[s.isin(cats)], df[OBJ], normalize="index").reindex(index=cats, columns=CLASES) * 100
    t = t.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(t) + 1.2))
    izq = np.zeros(len(t))
    for c in CLASES:
        ax.barh(t.index, t[c], left=izq, color=COLORES[c], height=0.65, label=c,
                edgecolor="white", linewidth=1.5)
        for i, v in enumerate(t[c]):
            if v >= 8:
                ax.text(izq[i] + v / 2, i, f"{v:.0f}", ha="center", va="center", color="white", fontsize=8.5,
                        fontweight="bold")
        izq += t[c].values
    ax.set_xlim(0, 100); ax.set_xlabel("% dentro de cada categoría")
    ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax.set_title(f"Tipo de violencia según {nombre} (train)", loc="left", pad=26)
    fig.savefig(FIG / archivo); plt.close(fig)


def fig_cramer(r):
    top = r.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index, top.values, color="#257de0", height=0.6)
    for i, v in enumerate(top.values):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center", color=TEXTO, fontsize=8.5)
    ax.set_xlabel("V de Cramér con TIPO_VIOLENCIA"); ax.set_xlim(0, max(0.6, top.max() + 0.08))
    ax.xaxis.grid(True, color=GRILLA); ax.set_axisbelow(True)
    ax.set_title("Variables más asociadas con la clase (train)", loc="left")
    fig.savefig(FIG / "05_cramer_v_top15.png"); plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TRAIN)
    y = df[OBJ]
    X = df.drop(columns=OBJ)
    print(f"Train: {df.shape}")

    resumen = pd.DataFrame({
        "tipo": X.dtypes.astype(str),
        "pct_vacio": (X.isna().mean() * 100).round(2),
        "n_categorias": X.nunique(),
        "pct_valor_dominante": X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0] * 100).round(2),
        "cramer_v": pd.Series({c: cramer_v(X[c], y) for c in X}).round(4),
    }).sort_values("cramer_v", ascending=False)
    resumen.index.name = "variable"
    resumen.to_csv(REP / "eda_resumen_variables.csv", encoding="utf-8-sig")

    print("\nTop 10 por V de Cramér:\n", resumen["cramer_v"].head(10).to_string())
    print(f"\nV de Cramér máxima: {resumen.cramer_v.max():.3f} (> 0.8 sería sospecha de fuga)")
    casi = resumen.index[resumen.pct_valor_dominante > 99.5]
    print(f"Casi constantes (> 99.5 % un mismo valor): {len(casi)}")
    num = X.select_dtypes("number").columns
    print("\nNuméricas:\n", X[num].describe().T.round(1).to_string())

    fig_clases(y)
    fig_edad(df)
    fig_composicion(df, "VINCULO_AGRESOR_VICTIMA", "vínculo con el agresor", "03_vinculo_agresor.png")
    fig_composicion(df, "PRIMERA_VEZ_AGREDE", "si es la primera agresión", "04_primera_vez.png")
    fig_cramer(resumen["cramer_v"])
    print(f"\nFiguras guardadas en {FIG}")


if __name__ == "__main__":
    main()
