"""Genera los dos archivos de datos que usa la aplicación web.

- app/opciones.json: las categorías de cada variable y el valor por defecto (moda o mediana de train).
  La app solo pide las variables más importantes; las demás se completan con estos valores por defecto.
- app/info_modelo.json: los resultados del modelo que la app muestra en la pestaña «Cómo rinde el modelo».
  Las cifras salen de reports/ (las mismas del informe); la matriz de confusión se recalcula con el modelo
  guardado y el conjunto de prueba.

Uso:  python src/opciones_app.py   (después de modelado.py)
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import confusion_matrix

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import preprocesamiento  # noqa: E402,F401  (joblib necesita importar sus clases)

# ---------- 1) opciones del formulario ----------
tr = pd.read_parquet(RAIZ / "data" / "processed" / "train.parquet").drop(columns="TIPO_VIOLENCIA")

opciones = {"columnas": list(tr.columns), "por_defecto": {}, "categorias": {}}
for c in tr.columns:
    s = tr[c]
    if pd.api.types.is_numeric_dtype(s):
        v = s.median() if c != "DPTO_DOMICILIO" else s.mode().iloc[0]
        opciones["por_defecto"][c] = float(v)
    else:
        moda = s.mode(dropna=False).iloc[0]
        opciones["por_defecto"][c] = None if pd.isna(moda) else moda
        opciones["categorias"][c] = s.dropna().value_counts().index.tolist()

(RAIZ / "app").mkdir(exist_ok=True)
(RAIZ / "app" / "opciones.json").write_text(json.dumps(opciones, ensure_ascii=False, indent=1), encoding="utf-8")
print("app/opciones.json generado con", len(tr.columns), "variables")

# ---------- 2) resultados del modelo ----------
REP = RAIZ / "reports"
CLASES = ["Psicológica", "Física", "Sexual"]
metricas = json.loads((REP / "metricas_test.json").read_text(encoding="utf-8"))
cv = pd.read_csv(REP / "comparacion_modelos_cv.csv")
imp = pd.read_csv(REP / "importancia_permutacion.csv", index_col=0)

test = pd.read_parquet(RAIZ / "data" / "processed" / "test.parquet")
modelo = joblib.load(RAIZ / "models" / "modelo_final.joblib")
pred = modelo.predict(test.drop(columns="TIPO_VIOLENCIA"))
matriz = confusion_matrix(test["TIPO_VIOLENCIA"], pred, labels=CLASES, normalize="true")

info = {
    "modelo": metricas["modelo"],
    "clases": CLASES,
    "n_entrenamiento": int(len(tr)),
    "n_prueba": int(len(test)),
    "n_variables": int(tr.shape[1]),
    "prueba": {k: round(v, 4) for k, v in metricas["test"].items()},
    "f1_macro_cv": round(metricas["f1_macro_cv"], 4),
    "por_clase": {c: {k: round(metricas["reporte_por_clase"][c][k], 4) for k in ("precision", "recall", "f1-score")}
                  | {"casos": int(metricas["reporte_por_clase"][c]["support"])} for c in CLASES},
    "matriz_confusion": [[round(float(v), 4) for v in fila] for fila in matriz],   # filas = clase real
    "comparacion": [{"modelo": r.modelo, "f1_macro": round(r.f1_macro_media, 4), "desv": round(r.f1_macro_desv, 4)}
                    for r in cv.sort_values("f1_macro_media", ascending=False).itertuples()],
    "importancia": [{"variable": v, "caida": round(float(imp.loc[v, "media"]), 4)} for v in imp.index[:10]],
}
(RAIZ / "app" / "info_modelo.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
print("app/info_modelo.json generado")
