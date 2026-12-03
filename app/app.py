"""Aplicación web: clasificador del tipo de violencia (psicológica, física o sexual) con datos de contexto del caso.

Uso (desde la raíz del proyecto):  streamlit run app/app.py

Cómo está organizada:
- Este archivo (Python) carga el modelo, arma la fila que el modelo espera y calcula la predicción,
  la explicación y la curva por edad.
- bosque.py traduce el Random Forest a algo que se puede mostrar: el voto de cada uno de sus 150 árboles
  y las preguntas que un árbol le hace al caso.
- La carpeta app/interfaz/ tiene la página que se ve (pagina.html, estilos.css, logica.js). Streamlit la
  muestra como un componente a medida: la página envía las respuestas de la ficha (y el árbol elegido) y
  Python le devuelve los resultados.

Requiere models/modelo_final.joblib (src/modelado.py), app/opciones.json y app/info_modelo.json
(src/opciones_app.py) y app/datos_interfaz.json (src/datos_interfaz.py).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))  # joblib necesita importar las clases de preprocesamiento.py
sys.path.insert(0, str(RAIZ / "app"))
import preprocesamiento  # noqa: E402,F401
from bosque import Bosque  # noqa: E402

st.set_page_config(page_title="Clasificador del tipo de violencia – CEM 2025", page_icon=":material/analytics:",
                   layout="wide")


@st.cache_resource
def cargar():
    modelo = joblib.load(RAIZ / "models" / "modelo_final.joblib")
    op = json.loads((RAIZ / "app" / "opciones.json").read_text(encoding="utf-8"))
    info = json.loads((RAIZ / "app" / "info_modelo.json").read_text(encoding="utf-8"))
    datos = json.loads((RAIZ / "app" / "datos_interfaz.json").read_text(encoding="utf-8"))
    return modelo, op, info, datos, Bosque(modelo, info["clases"])


modelo, op, info, datos, bosque = cargar()
cat, defe, columnas = op["categorias"], op["por_defecto"], op["columnas"]
CLASES = info["clases"]   # orden fijo: así cada clase conserva siempre su color
N_ARBOLES = len(bosque.rf.estimators_)

# ------------------------------------------------------------------ opciones de la ficha
SI_NO = {"Si": "Sí", "No": "No"}
PAREJA, FAMILIAR, SIN = ("Vínculo relacional de pareja", "Vínculo relacional familiar",
                         "Sin vínculo relacional de pareja ni familiar")
COL_DETALLE = {PAREJA: "VINCULO_PAREJA", FAMILIAR: "VINCULO_FAMILIAR", SIN: "SIN_VINCULO"}
FRECUENCIA_TEXTO = {"Diario": "a diario", "Semanal": "cada semana", "Quincenal": "cada quince días",
                    "Mensual": "cada mes", "Intermitente": "de forma intermitente"}


def lista(valores, textos=None):
    """Opciones para la página: el valor que entiende el modelo y el texto que se muestra."""
    return [{"valor": v, "texto": (textos or {}).get(v, v)} for v in valores]


OPCIONES = {
    "estudia": lista(["Si", "No"], SI_NO),
    "informante": lista(["Si", "No"], {"Si": "La misma víctima", "No": "Otra persona"}),  # INFORMANTE = "Si": la propia víctima
    "acude": lista(cat["ACUDE_SOLA"], SI_NO),
    "sexo_a": lista(cat["SEXO_AGRESOR"]),
    "estado_ua": lista(cat["ESTADO_AGRESOR_U_A"]),
    "vinculo": lista([PAREJA, FAMILIAR, SIN], {PAREJA: "Pareja", FAMILIAR: "Familiar", SIN: "Sin vínculo"}),
    "det_VINCULO_PAREJA": lista(cat["VINCULO_PAREJA"]),
    "det_VINCULO_FAMILIAR": lista(cat["VINCULO_FAMILIAR"]),
    "det_SIN_VINCULO": lista(cat["SIN_VINCULO"]),
    "vive": lista(["No", "Si", "Esporádicamente, va de vez en cuando"],
                  {"Si": "Sí", "Esporádicamente, va de vez en cuando": "A veces"}),
    "primera": lista(["Si", "No"], SI_NO),
    "frecuencia": lista([f for f in FRECUENCIA_TEXTO if f in cat["FRECUENCIA_AGREDE"]]),
    "estado_g": lista(cat["ESTADO_AGRESOR_G"]),
}
EDADES = {"edad_v": (0, 99), "edad_a": (14, 99)}

# Caso típico: la respuesta más frecuente de cada pregunta en los datos de entrenamiento.
# Es el punto de partida de la ficha y la referencia para explicar cada predicción.
TIPICO = {
    "edad_v": int(defe["EDAD_VICTIMA"]), "estudia": defe["ESTUDIA"], "informante": defe["INFORMANTE"],
    "acude": defe["ACUDE_SOLA"], "sexo_a": defe["SEXO_AGRESOR"], "edad_a": int(defe["EDAD_AGRESOR"]),
    "estado_ua": defe["ESTADO_AGRESOR_U_A"], "vinculo": defe["VINCULO_AGRESOR_VICTIMA"],
    "det_VINCULO_PAREJA": cat["VINCULO_PAREJA"][0], "det_VINCULO_FAMILIAR": cat["VINCULO_FAMILIAR"][0],
    "det_SIN_VINCULO": cat["SIN_VINCULO"][0], "vive": defe["AGRESOR_VIVE_CASA_VICTIMA"],
    "primera": defe["PRIMERA_VEZ_AGREDE"], "frecuencia": defe["FRECUENCIA_AGREDE"], "estado_g": defe["ESTADO_AGRESOR_G"],
}
EJEMPLOS = [
    {"nombre": "Niña de 12 años, agresor familiar", "cambios": {
        "edad_v": 12, "estudia": "Si", "informante": "No", "acude": "No", "edad_a": 40, "vinculo": FAMILIAR,
        "det_VINCULO_FAMILIAR": "Padrastro/Madrastra", "vive": "Si", "primera": "Si"}},
    {"nombre": "Mujer de 35 años, pareja conviviente", "cambios": {
        "edad_v": 35, "edad_a": 40, "estado_ua": "Efectos de alcohol", "det_VINCULO_PAREJA": "Conviviente",
        "vive": "Si", "primera": "No", "frecuencia": "Diario", "estado_g": "Efectos de alcohol"}},
    {"nombre": "Adolescente de 16 años, agresor desconocido", "cambios": {
        "edad_v": 16, "estudia": "Si", "informante": "No", "acude": "No", "edad_a": 30, "vinculo": SIN,
        "det_SIN_VINCULO": "Desconocido/a", "primera": "Si"}},
    {"nombre": "Mujer de 68 años, agresor hijo", "cambios": {
        "edad_v": 68, "edad_a": 40, "vinculo": FAMILIAR, "det_VINCULO_FAMILIAR": "Hijo/a", "vive": "Si",
        "primera": "No", "frecuencia": "Semanal"}},
]
NOMBRES_VARIABLES = {
    "VINCULO_FAMILIAR": "Detalle del vínculo familiar", "SEXO_AGRESOR": "Sexo del agresor",
    "VINCULO_PAREJA": "Detalle del vínculo de pareja", "EDAD_VICTIMA": "Edad de la víctima",
    "ESTADO_AGRESOR_U_A": "Estado del agresor en la última agresión", "VINCULO_AGRESOR_VICTIMA": "Tipo de vínculo",
    "EDAD_AGRESOR": "Edad del agresor", "INFORMANTE": "Quién informa del caso",
    "AGRESOR_VIVE_CASA_VICTIMA": "Si el agresor vive con la víctima",
    "ESTADO_VICTIMA_U_A": "Estado de la víctima en la última agresión",
}


def validar(recibidas):
    """Acepta solo respuestas válidas; lo que falte o no sea válido toma el valor del caso típico."""
    r = dict(TIPICO)
    for clave, valor in (recibidas or {}).items():
        if clave in EDADES:
            try:
                r[clave] = int(min(max(int(valor), EDADES[clave][0]), EDADES[clave][1]))
            except (TypeError, ValueError):
                pass
        elif clave in OPCIONES and valor in {o["valor"] for o in OPCIONES[clave]}:
            r[clave] = valor
    return r


# ------------------------------------------------------------------ de la ficha al modelo
def fila_modelo(r):
    """Convierte las respuestas de la ficha en la fila completa (99 variables) que espera el modelo."""
    f = dict(defe)   # las variables que no se preguntan toman la moda o la mediana de entrenamiento
    for c in COL_DETALLE.values():
        f[c] = None
    f.update({"EDAD_VICTIMA": r["edad_v"], "ESTUDIA": r["estudia"], "INFORMANTE": r["informante"],
              "ACUDE_SOLA": r["acude"], "SEXO_AGRESOR": r["sexo_a"], "EDAD_AGRESOR": r["edad_a"],
              "ESTADO_AGRESOR_U_A": r["estado_ua"], "VINCULO_AGRESOR_VICTIMA": r["vinculo"],
              COL_DETALLE[r["vinculo"]]: r["det_" + COL_DETALLE[r["vinculo"]]],
              "AGRESOR_VIVE_CASA_VICTIMA": r["vive"], "PRIMERA_VEZ_AGREDE": r["primera"]})
    # Campos que en la ficha dependen de otra respuesta (así venían en los datos de entrenamiento)
    if r["primera"] == "Si":   # sin agresiones previas no hay frecuencia ni estado habitual
        f["FRECUENCIA_AGREDE"] = f["ESTADO_AGRESOR_G"] = f["ESTADO_VICTIMA_G"] = None
    else:
        f["FRECUENCIA_AGREDE"], f["ESTADO_AGRESOR_G"] = r["frecuencia"], r["estado_g"]
    if r["estudia"] == "Si":
        f["LUGAR_ESTUDIA"], f["TIPO_GESTION_ESTUDIA"] = cat["LUGAR_ESTUDIA"][0], cat["TIPO_GESTION_ESTUDIA"][0]
    # Los vacíos van como NaN y no como None: el modelo solo reconoce NaN como «No marcado»
    return {c: (np.nan if v is None else v) for c, v in f.items()}


# Cada factor agrupa las respuestas que se cambian juntas al explicar la predicción
FACTORES = {
    "Edad de la víctima": ["edad_v"], "Estudia": ["estudia"], "Quién informa": ["informante"],
    "Acude sola": ["acude"], "Sexo del agresor": ["sexo_a"], "Edad del agresor": ["edad_a"],
    "Agresor en la última agresión": ["estado_ua"],
    "Vínculo": ["vinculo", "det_VINCULO_PAREJA", "det_VINCULO_FAMILIAR", "det_SIN_VINCULO"],
    "Convivencia": ["vive"], "Historial": ["primera", "frecuencia", "estado_g"],
}


def texto_respuesta(nombre, r):
    """Describe en palabras la respuesta dada a cada factor."""
    det = r["det_" + COL_DETALLE[r["vinculo"]]]
    vinculo = {PAREJA: "pareja", FAMILIAR: "familiar", SIN: "sin vínculo"}[r["vinculo"]]
    return {
        "Edad de la víctima": f"{r['edad_v']} años",
        "Estudia": "sí" if r["estudia"] == "Si" else "no",
        "Quién informa": "la misma víctima" if r["informante"] == "Si" else "otra persona",
        "Acude sola": {"Si": "sí", "No": "no"}.get(r["acude"], r["acude"].lower()),
        "Sexo del agresor": r["sexo_a"].lower(),
        "Edad del agresor": f"{r['edad_a']} años",
        "Agresor en la última agresión": r["estado_ua"].lower(),
        "Vínculo": f"{vinculo}, {det.lower()}",
        "Convivencia": {"Si": "vive con la víctima", "No": "no vive con la víctima"}.get(r["vive"], "vive a veces"),
        "Historial": "primera agresión" if r["primera"] == "Si"
        else f"agresiones previas {FRECUENCIA_TEXTO.get(r['frecuencia'], r['frecuencia'].lower())}",
    }[nombre]


@st.cache_data(max_entries=300, show_spinner=False)
def calcular(r):
    """Predicción del caso, peso de cada respuesta y curva por edad. Todo sale de una sola consulta al modelo.

    - Peso de un factor: cuántos puntos cambia la probabilidad de la clase predicha si solo esa respuesta
      se reemplaza por la del caso típico (las demás quedan igual).
    - Curva por edad: las probabilidades al recorrer la edad de la víctima de 0 a 90 años con el resto igual.
    """
    variantes = {n: {**r, **{k: TIPICO[k] for k in claves}} for n, claves in FACTORES.items()}
    variantes = {n: v for n, v in variantes.items() if fila_modelo(v) != fila_modelo(r)}   # solo las que cambian algo
    edades = list(range(0, 91))
    filas = [fila_modelo(r)] + [fila_modelo(v) for v in variantes.values()] + [fila_modelo({**r, "edad_v": e}) for e in edades]
    proba = pd.DataFrame(modelo.predict_proba(pd.DataFrame(filas)[columnas]), columns=modelo.classes_)[CLASES] * 100
    votos = bosque.votos(bosque.transformar(pd.DataFrame(filas[:1])[columnas]))   # 150 árboles x 3 clases
    caso = proba.iloc[0]
    orden = caso.sort_values(ascending=False)
    ganadora, segunda = orden.index[0], orden.index[1]
    n = len(variantes)
    pesos = [{"factor": nombre, "respuesta": texto_respuesta(nombre, r),
              "puntos": round(float(caso[ganadora] - proba[ganadora].iloc[1 + i]), 1)} for i, nombre in enumerate(variantes)]
    pesos = sorted((p for p in pesos if abs(p["puntos"]) >= 1), key=lambda p: -abs(p["puntos"]))[:5]
    curva = proba.iloc[1 + n:].round(1)
    return {
        "clases": [{"nombre": c, "prob": round(float(caso[c]), 1)} for c in CLASES],
        "ganadora": ganadora, "segunda": segunda, "margen": round(float(orden.iloc[0] - orden.iloc[1]), 1),
        "acierto": round(info["por_clase"][ganadora]["precision"] * 100),
        "pesos": pesos,
        "curva": {"edades": edades, **{c: curva[c].tolist() for c in CLASES}},
        # Probabilidad que da cada árbol; su promedio es exactamente la probabilidad final del modelo
        "votos": np.round(votos, 1).tolist(),
    }


@st.cache_data(max_entries=300, show_spinner=False)
def recorrer(r, i):
    """Preguntas que el árbol i (desde 0) le hace al caso, de la raíz a la hoja."""
    return bosque.camino(bosque.transformar(pd.DataFrame([fila_modelo(r)])[columnas]), i)


@st.cache_resource
def preparar_reto():
    """Casos reales del conjunto de prueba para el juego «¿Tú o el modelo?», con la predicción del modelo."""
    filas = pd.DataFrame([c["fila"] for c in datos["reto"]], columns=datos["columnas"])[columnas]
    for c in filas.columns:
        if c in cat:   # texto: los vacíos llegan como None y deben ser NaN
            filas[c] = filas[c].where(filas[c].notna(), np.nan).astype(object)
        else:
            filas[c] = pd.to_numeric(filas[c])
    proba = pd.DataFrame(modelo.predict_proba(filas), columns=modelo.classes_)[CLASES] * 100
    return [{"ficha": c["ficha"], "real": c["real"], "prob": [round(float(v), 1) for v in proba.iloc[i]],
             "modelo": proba.columns[int(np.argmax(proba.iloc[i].values))]} for i, c in enumerate(datos["reto"])]


# ------------------------------------------------------------------ la página
INTERFAZ = RAIZ / "app" / "interfaz"
pagina = st.components.v2.component(
    "clasificador_cem",
    html=(INTERFAZ / "pagina.html").read_text(encoding="utf-8"),
    css=(INTERFAZ / "estilos.css").read_text(encoding="utf-8"),
    js=(INTERFAZ / "logica.js").read_text(encoding="utf-8"),
    isolate_styles=False,   # la página ocupa toda la pantalla y usa sus propias fuentes
)

CLAVE = "pagina"
estado = st.session_state.get(CLAVE, {})
respuestas = validar(estado.get("respuestas"))
try:   # árbol elegido en la sección «Un árbol por dentro» (1 a 150)
    arbol = int(min(max(int(estado.get("arbol") or 1), 1), N_ARBOLES))
except (TypeError, ValueError):
    arbol = 1
base = next(m for m in info["comparacion"] if m["modelo"].startswith("Dummy"))

pagina(
    key=CLAVE,
    data={
        "respuestas": respuestas,
        "resultado": calcular(respuestas),
        "arbol": arbol,
        "camino": recorrer(respuestas, arbol - 1),
        "reto": preparar_reto(),
        "exploracion": datos["exploracion"],
        "conteos": datos["conteos"],
        "tipico": TIPICO,
        "ejemplos": EJEMPLOS,
        "opciones": OPCIONES,
        "edades": EDADES,
        "detalle": {vinculo: "det_" + col for vinculo, col in COL_DETALLE.items()},
        "info": {**info, "f1_base": base["f1_macro"], "n_estudio": sum(datos["conteos"]["estudio"].values()),
                 "importancia": [{"variable": NOMBRES_VARIABLES.get(v["variable"], v["variable"]), "caida": v["caida"]}
                                 for v in info["importancia"]]},
    },
    on_respuestas_change=lambda: None,
    on_arbol_change=lambda: None,
)
