"""Genera app/datos_interfaz.json, con los datos de las secciones interactivas de la página.

- reto: 150 casos reales del conjunto de prueba, elegidos al azar (semilla fija). La app los usa en el
  juego «¿Tú o el modelo?»: guarda la fila completa (99 variables) para que el modelo los prediga y una
  ficha corta en palabras para mostrarla. No incluye el departamento ni datos que identifiquen a nadie.
- exploracion: para varias variables, cuántos casos hay de cada tipo de violencia en cada categoría.
  Usa los 141 023 casos del estudio (entrenamiento + prueba); es descriptivo, no entrena nada.
- conteos: casos de cada tipo en el estudio y matriz de confusión en números (conjunto de prueba).

Uso:  python src/datos_interfaz.py   (después de modelado.py; necesita data/processed/)
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
import preprocesamiento  # noqa: E402,F401  (joblib necesita importar sus clases)

CLASES = ["Psicológica", "Física", "Sexual"]
OBJ = "TIPO_VIOLENCIA"
tr = pd.read_parquet(RAIZ / "data" / "processed" / "train.parquet")
te = pd.read_parquet(RAIZ / "data" / "processed" / "test.parquet")
todo = pd.concat([tr, te], ignore_index=True)
columnas = [c for c in tr.columns if c != OBJ]


def sn(v):
    return {"Si": "Sí", "No": "No"}.get(v, v)


def vacio(v):
    return v is None or (isinstance(v, float) and np.isnan(v))


# ------------------------------------------------------------------ 1) casos para el reto
ACUDE = {"Si": "Sí", "No": "No", "Ficha de condición Derivado o Continuador": "No aplica (caso derivado o continuador)",
         "Ficha aperturada fuera del CEM": "No aplica (ficha abierta fuera del CEM)"}
TIPO_VINCULO = {"Vínculo relacional de pareja": ("Pareja", "VINCULO_PAREJA"),
                "Vínculo relacional familiar": ("Familiar", "VINCULO_FAMILIAR"),
                "Sin vínculo relacional de pareja ni familiar": ("Sin vínculo", "SIN_VINCULO")}
FRECUENCIA = {"Diario": "a diario", "Semanal": "cada semana", "Quincenal": "cada quince días", "Mensual": "cada mes",
              "Intermitente": "de forma intermitente"}


def ficha(f):
    """Datos principales del caso, en palabras."""
    tipo, col = TIPO_VINCULO[f["VINCULO_AGRESOR_VICTIMA"]]
    detalle = f[col]
    edad_a = "sin dato" if vacio(f["EDAD_AGRESOR"]) else f"{int(f['EDAD_AGRESOR'])} años"
    historial = ("Primera agresión" if f["PRIMERA_VEZ_AGREDE"] == "Si" else
                 "Agresiones previas" + ("" if vacio(f["FRECUENCIA_AGREDE"]) else
                                         ", " + FRECUENCIA.get(f["FRECUENCIA_AGREDE"], f["FRECUENCIA_AGREDE"].lower())))
    vive = {"Si": "Sí", "No": "No", "Esporádicamente, va de vez en cuando": "A veces"}[f["AGRESOR_VIVE_CASA_VICTIMA"]]
    return [
        ["Edad de la víctima", f"{int(f['EDAD_VICTIMA'])} años"],
        ["Estudia / trabaja", f"{sn(f['ESTUDIA'])} / {sn(f['TRABAJA_VICTIMA'])}"],
        ["Área de residencia", f["AREA_RESIDENCIA_DOMICILIO"]],
        ["Agresor", f"{f['SEXO_AGRESOR']}, {edad_a}"],
        ["Vínculo", tipo + ("" if vacio(detalle) else f": {detalle}")],
        ["Agresor vive en la casa", vive],
        ["Historial", historial],
        ["Agresor en la última agresión", f["ESTADO_AGRESOR_U_A"]],
        ["Quién informa", "La misma víctima" if f["INFORMANTE"] == "Si" else "Otra persona"],
        ["Acude sola", ACUDE.get(f["ACUDE_SOLA"], f["ACUDE_SOLA"])],
        ["Cómo llegó al CEM", f["FORMA_INGRESO"]],
    ]


muestra = te.sample(150, random_state=2025)
reto = []
for _, fila in muestra.iterrows():
    f = [None if vacio(v) else (v.item() if hasattr(v, "item") else v) for v in fila[columnas]]   # en el orden de «columnas»
    reto.append({"fila": f, "real": fila[OBJ], "ficha": ficha(fila)})

# Comprobación: la fila guardada en JSON debe dar la misma predicción que la original
modelo = joblib.load(RAIZ / "models" / "modelo_final.joblib")
desde_json = pd.DataFrame(json.loads(json.dumps([r["fila"] for r in reto])), columns=columnas)
desde_json = desde_json.astype(muestra[columnas].dtypes.to_dict())
for c in desde_json.columns:   # None -> NaN también en las columnas de texto (el modelo solo reconoce NaN)
    desde_json[c] = desde_json[c].where(desde_json[c].notna(), np.nan)
assert np.allclose(modelo.predict_proba(desde_json), modelo.predict_proba(muestra[columnas]))

# ------------------------------------------------------------------ 2) explorar los datos
EDADES_V = ["0 a 5", "6 a 11", "12 a 14", "15 a 17", "18 a 29", "30 a 44", "45 a 59", "60 o más"]
EDADES_A = ["Menos de 18", "18 a 29", "30 a 44", "45 a 59", "60 o más"]


def grupos_edad(s, cortes, nombres):
    return pd.cut(s, bins=cortes, labels=nombres, right=True).astype(object)


def principales(s, n, otros="Otros"):
    top = s.value_counts().index[:n]
    return s.where(s.isin(top) | s.isna(), otros)


tipo_vinculo = todo["VINCULO_AGRESOR_VICTIMA"].map({k: v[0] for k, v in TIPO_VINCULO.items()})
historial = todo["FRECUENCIA_AGREDE"].map(lambda v: None if vacio(v) else v.capitalize())
historial = historial.where(todo["PRIMERA_VEZ_AGREDE"] != "Si", "Primera agresión")

VARIABLES = [
    ("Edad de la víctima", grupos_edad(todo["EDAD_VICTIMA"], [-1, 5, 11, 14, 17, 29, 44, 59, 120], EDADES_V),
     "Años cumplidos al momento de la atención."),
    ("Tipo de vínculo", tipo_vinculo, "Relación entre la víctima y la persona agresora."),
    ("Vínculo familiar", principales(todo["VINCULO_FAMILIAR"], 7), "Solo los casos con agresor familiar."),
    ("Vínculo de pareja", principales(todo["VINCULO_PAREJA"], 5), "Solo los casos con agresor pareja o expareja."),
    ("Agresor sin vínculo", principales(todo["SIN_VINCULO"], 5), "Solo los casos sin vínculo de pareja ni familiar."),
    ("Sexo del agresor", todo["SEXO_AGRESOR"], ""),
    ("Edad del agresor", grupos_edad(todo["EDAD_AGRESOR"], [0, 17, 29, 44, 59, 120], EDADES_A),
     "No incluye los casos sin dato de edad del agresor."),
    ("Historial de agresiones", historial, "Primera agresión o frecuencia de las agresiones anteriores."),
    ("Agresor en la última agresión", todo["ESTADO_AGRESOR_U_A"], ""),
    ("Agresor vive en la casa", todo["AGRESOR_VIVE_CASA_VICTIMA"].map(
        {"Si": "Sí", "No": "No", "Esporádicamente, va de vez en cuando": "A veces"}), ""),
    ("Quién informa", todo["INFORMANTE"].map({"Si": "La misma víctima", "No": "Otra persona"}), ""),
    ("Área de residencia", todo["AREA_RESIDENCIA_DOMICILIO"], ""),
    ("Víctima gestando", todo["VICTIMA_GESTANDO"].map(sn), "Si la víctima estaba embarazada al ser atendida."),
]
ORDEN_NATURAL = {"Edad de la víctima": EDADES_V, "Edad del agresor": EDADES_A,
                 "Historial de agresiones": ["Primera agresión", "Diario", "Semanal", "Quincenal", "Mensual", "Intermitente"]}
exploracion = []
for nombre, serie, nota in VARIABLES:
    tabla = pd.crosstab(serie, todo[OBJ])[CLASES]
    if nombre in ORDEN_NATURAL:
        tabla = tabla.loc[[c for c in ORDEN_NATURAL[nombre] if c in tabla.index]]
    else:
        orden = tabla.sum(axis=1).sort_values(ascending=False).index.tolist()
        if "Otros" in orden:
            orden = [c for c in orden if c != "Otros"] + ["Otros"]
        tabla = tabla.loc[orden]
    exploracion.append({"variable": nombre, "nota": nota, "total": int(tabla.values.sum()),
                        "categorias": [{"nombre": str(i), "conteos": [int(v) for v in fila]} for i, fila in tabla.iterrows()]})

# ------------------------------------------------------------------ 3) conteos
pred = modelo.predict(te[columnas])
conteos = {
    "estudio": {c: int((todo[OBJ] == c).sum()) for c in CLASES},
    "matriz": confusion_matrix(te[OBJ], pred, labels=CLASES).tolist(),   # filas = clase real, columnas = predicha
}

salida = {"clases": CLASES, "columnas": columnas, "reto": reto, "exploracion": exploracion, "conteos": conteos}
(RAIZ / "app" / "datos_interfaz.json").write_text(json.dumps(salida, ensure_ascii=False, separators=(",", ":")),
                                                  encoding="utf-8")
print("app/datos_interfaz.json generado:", len(reto), "casos para el reto,", len(exploracion), "variables para explorar")
