"""Genera app/opciones.json: las categorías de cada variable y el valor por defecto (moda o mediana de train).

La app solo pide las variables más importantes; las demás se completan con estos valores por defecto.
Uso:  python src/opciones_app.py
"""
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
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
