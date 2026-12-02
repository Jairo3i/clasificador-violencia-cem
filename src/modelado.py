"""Modelado: comparación por validación cruzada → ajuste de hiperparámetros → evaluación única en test.

Uso:  python src/modelado.py
Genera models/modelo_final.joblib, reports/*.csv|json y figuras en reports/figures.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocesamiento import construir_preprocesador, separar  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data" / "processed"
FIG = RAIZ / "reports" / "figures"
REP = RAIZ / "reports"
MOD = RAIZ / "models"
SEMILLA = 42
CLASES = ["Psicológica", "Física", "Sexual"]
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
# El ajuste usa 3 partes y 6 combinaciones (18 entrenamientos) para no saturar la laptop
CV_AJUSTE = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEMILLA)
NUCLEOS = -1  # núcleos de CPU que se usan; -1 = todos (más rápido, pero deja la PC al 100 %)
METRICAS = {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy"}

# class_weight="balanced": la clase Sexual (21 %) pesa más, para que el modelo no la ignore
MODELOS = {
    "Dummy (clase mayoritaria)": DummyClassifier(strategy="most_frequent"),
    "Regresión logística": LogisticRegression(class_weight="balanced", max_iter=2000),
    "Árbol de decisión": DecisionTreeClassifier(class_weight="balanced", min_samples_leaf=20,
                                                random_state=SEMILLA),
    "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", min_samples_leaf=5,
                                            n_jobs=NUCLEOS, random_state=SEMILLA),
}
# Espacios de búsqueda para el ajuste del mejor modelo
ESPACIOS = {
    "Regresión logística": {"modelo__C": loguniform(1e-3, 1e2)},
    "Árbol de decisión": {"modelo__max_depth": [6, 10, 15, 20, None],
                          "modelo__min_samples_leaf": randint(5, 200),
                          "modelo__criterion": ["gini", "entropy"]},
    "Random Forest": {"modelo__n_estimators": [100, 150, 200],
                      "modelo__max_depth": [10, 20, 30],
                      "modelo__min_samples_leaf": randint(1, 20),
                      "modelo__max_features": ["sqrt", 0.1, 0.2]},
}


def pipe(modelo):
    return Pipeline([("prep", construir_preprocesador()), ("modelo", modelo)])


def comparar(X, y) -> pd.DataFrame:
    filas = []
    for nombre, m in MODELOS.items():
        t = time.time()
        r = cross_validate(pipe(m), X, y, cv=CV, scoring=METRICAS, n_jobs=1 if "Forest" in nombre else NUCLEOS)
        fila = {"modelo": nombre, "segundos": round(time.time() - t)}
        for k in METRICAS:
            fila[f"{k}_media"] = r[f"test_{k}"].mean()
            fila[f"{k}_desv"] = r[f"test_{k}"].std()
        filas.append(fila)
        print(f"  {nombre:28s} F1-macro = {fila['f1_macro_media']:.4f} ± {fila['f1_macro_desv']:.4f}"
              f"  ({fila['segundos']} s)", flush=True)
    return pd.DataFrame(filas).sort_values("f1_macro_media", ascending=False)


def fig_comparacion(res):
    r = res.sort_values("f1_macro_media")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(r.modelo, r.f1_macro_media, xerr=r.f1_macro_desv, color="#257de0", height=0.55,
            error_kw={"ecolor": "#5c5c5c", "capsize": 3})
    for i, v in enumerate(r.f1_macro_media):
        ax.text(v + 0.012, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlim(0, 1); ax.set_xlabel("F1-macro (media de la validación cruzada de 5 partes, train)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Comparación de modelos", loc="left", fontweight="bold")
    fig.savefig(FIG / "06_comparacion_modelos.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_confusion(y_te, pred):
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred, labels=CLASES, normalize="true"),
                           display_labels=CLASES).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_xlabel("Predicción"); ax.set_ylabel("Clase real")
    ax.set_title("Matriz de confusión en test (normalizada por fila)", loc="left", fontweight="bold", fontsize=10)
    fig.savefig(FIG / "07_matriz_confusion_test.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def fig_importancia(imp):
    top = imp.head(15)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.barh(top.index, top["media"], xerr=top["desv"], color="#257de0", height=0.6,
            error_kw={"ecolor": "#5c5c5c", "capsize": 2})
    ax.set_xlabel("Caída del F1-macro al permutar la variable (test)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Importancia de las variables por permutación", loc="left", fontweight="bold")
    fig.savefig(FIG / "08_importancia_permutacion.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def main():
    for d in (FIG, REP, MOD):
        d.mkdir(parents=True, exist_ok=True)
    X_tr, y_tr = separar(pd.read_parquet(DATOS / "train.parquet"))
    X_te, y_te = separar(pd.read_parquet(DATOS / "test.parquet"))

    # 1) Comparación con validación cruzada (solo train)
    print("1) Validación cruzada estratificada (5 partes):", flush=True)
    archivo_cv = REP / "comparacion_modelos_cv.csv"
    if archivo_cv.exists():  # ya calculada antes: se reutiliza para no repetir ~10 min de cómputo
        res = pd.read_csv(archivo_cv).sort_values("f1_macro_media", ascending=False)
        print("  (se reutiliza reports/comparacion_modelos_cv.csv)")
        print(res[["modelo", "f1_macro_media", "f1_macro_desv"]].to_string(index=False), flush=True)
    else:
        res = comparar(X_tr, y_tr)
        res.round(4).to_csv(archivo_cv, index=False, encoding="utf-8-sig")
    fig_comparacion(res)

    # 2) Ajuste de hiperparámetros del mejor modelo (sin contar el Dummy)
    mejor = res[~res.modelo.str.startswith("Dummy")].iloc[0].modelo
    print(f"\n2) Ajuste de hiperparámetros de: {mejor}", flush=True)
    t = time.time()
    busq = RandomizedSearchCV(pipe(MODELOS[mejor]), ESPACIOS[mejor], n_iter=6, scoring="f1_macro",
                              cv=CV_AJUSTE, random_state=SEMILLA, n_jobs=1 if "Forest" in mejor else NUCLEOS,
                              refit=True, verbose=2)
    busq.fit(X_tr, y_tr)
    print(f"  Mejores parámetros: {busq.best_params_}")
    print(f"  F1-macro CV: {busq.best_score_:.4f}  ({round(time.time() - t)} s)")
    pd.DataFrame(busq.cv_results_).sort_values("rank_test_score").to_csv(
        REP / "busqueda_hiperparametros.csv", index=False, encoding="utf-8-sig")

    # 3) Evaluación ÚNICA en test
    final = busq.best_estimator_
    pred = final.predict(X_te)
    metr = {"modelo": mejor, "mejores_parametros": {k: (v if not isinstance(v, np.generic) else v.item())
                                                     for k, v in busq.best_params_.items()},
            "f1_macro_cv": busq.best_score_,
            "test": {"f1_macro": f1_score(y_te, pred, average="macro"),
                     "balanced_accuracy": balanced_accuracy_score(y_te, pred),
                     "accuracy": accuracy_score(y_te, pred)},
            "reporte_por_clase": classification_report(y_te, pred, labels=CLASES, output_dict=True)}
    print("\n3) Test (una sola vez):")
    print(classification_report(y_te, pred, labels=CLASES, digits=3))
    (REP / "metricas_test.json").write_text(json.dumps(metr, indent=2, ensure_ascii=False, default=float),
                                           encoding="utf-8")
    fig_confusion(y_te, pred)

    # 4) Interpretación: importancia por permutación sobre las variables originales
    print("4) Importancia por permutación (muestra de 8000 casos de test)...", flush=True)
    m = X_te.sample(8000, random_state=SEMILLA)
    pi = permutation_importance(final, m, y_te.loc[m.index], scoring="f1_macro", n_repeats=5,
                                random_state=SEMILLA, n_jobs=NUCLEOS)
    imp = pd.DataFrame({"media": pi.importances_mean, "desv": pi.importances_std},
                       index=X_te.columns).sort_values("media", ascending=False)
    imp.round(5).to_csv(REP / "importancia_permutacion.csv", encoding="utf-8-sig")
    print(imp.head(10).round(4).to_string())
    fig_importancia(imp)

    joblib.dump(final, MOD / "modelo_final.joblib", compress=3)
    print(f"\nModelo guardado en {MOD / 'modelo_final.joblib'}")


if __name__ == "__main__":
    main()
