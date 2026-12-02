"""Demo académica: predicción del tipo de violencia (psicológica, física o sexual) a partir de variables de contexto.

Uso (desde la raíz del proyecto):  streamlit run app/app.py
Requiere models/modelo_final.joblib (src/modelado.py) y app/opciones.json (src/opciones_app.py).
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
import preprocesamiento  # noqa: E402,F401

COLORES = {"Psicológica": "#257de0", "Física": "#f47230", "Sexual": "#00b894"}

st.set_page_config(page_title="Clasificador de tipo de violencia - CEM 2025", layout="centered")


@st.cache_resource
def cargar():
    modelo = joblib.load(RAIZ / "models" / "modelo_final.joblib")
    op = json.loads((RAIZ / "app" / "opciones.json").read_text(encoding="utf-8"))
    return modelo, op


modelo, op = cargar()
cat, defe = op["categorias"], op["por_defecto"]


def elegir(etiqueta, col):
    opciones = cat[col]
    d = defe[col] if defe[col] in opciones else opciones[0]
    return st.selectbox(etiqueta, opciones, index=opciones.index(d))


st.title("Clasificador del tipo de violencia")
st.caption("Proyecto académico de Sistemas Inteligentes (UNMSM) con datos abiertos del MIMP de casos atendidos "
           "en los CEM en 2025. Es solo una demostración y no sirve para decidir casos reales.")

# No se usa st.form: dentro de un formulario las listas no se actualizan hasta enviar,
# y el detalle del vínculo y el historial dependen de lo que se elige antes.
with st.container(border=True):
    st.subheader("Víctima")
    c1, c2 = st.columns(2)
    with c1:
        edad_v = st.number_input("Edad de la víctima", 0, 99, int(defe["EDAD_VICTIMA"]))
        estudia = elegir("¿Estudia?", "ESTUDIA")
    with c2:
        # En la ficha, INFORMANTE = "Si" significa que la propia víctima informa del caso
        informante = elegir("¿Quien informa del caso es la misma víctima?", "INFORMANTE")
        acude = elegir("¿Acude sola?", "ACUDE_SOLA")

    st.subheader("Agresor y vínculo")
    c1, c2 = st.columns(2)
    with c1:
        vinculo = elegir("Tipo de vínculo", "VINCULO_AGRESOR_VICTIMA")
        edad_a = st.number_input("Edad del agresor", 14, 99, int(defe["EDAD_AGRESOR"]))
    with c2:
        detalle_col = {"Vínculo relacional de pareja": "VINCULO_PAREJA",
                       "Vínculo relacional familiar": "VINCULO_FAMILIAR"}.get(vinculo, "SIN_VINCULO")
        detalle = st.selectbox("Detalle del vínculo", cat[detalle_col], key=f"detalle_{detalle_col}")
        vive = elegir("¿El agresor vive en la casa de la víctima?", "AGRESOR_VIVE_CASA_VICTIMA")

    st.subheader("Historial de agresiones")
    c1, c2 = st.columns(2)
    with c1:
        primera = elegir("¿Es la primera vez que la agrede?", "PRIMERA_VEZ_AGREDE")
    # La ficha solo registra la frecuencia y el estado habitual cuando ya hubo agresiones antes
    if primera == "No":
        with c2:
            frecuencia = elegir("Frecuencia de las agresiones", "FRECUENCIA_AGREDE")
        estado = elegir("Estado habitual del agresor", "ESTADO_AGRESOR_G")
    else:
        frecuencia = estado = None
    enviar = st.button("Predecir", type="primary")

if enviar:
    fila = dict(defe)  # las variables que no se piden toman la moda o mediana de train
    for c in ("VINCULO_PAREJA", "VINCULO_FAMILIAR", "SIN_VINCULO"):
        fila[c] = None
    fila.update({"EDAD_VICTIMA": edad_v, "ESTUDIA": estudia, "INFORMANTE": informante, "ACUDE_SOLA": acude,
                 "EDAD_AGRESOR": edad_a, "VINCULO_AGRESOR_VICTIMA": vinculo, detalle_col: detalle,
                 "AGRESOR_VIVE_CASA_VICTIMA": vive, "PRIMERA_VEZ_AGREDE": primera,
                 "FRECUENCIA_AGREDE": frecuencia, "ESTADO_AGRESOR_G": estado})
    # Campos que en la ficha dependen de otra respuesta (así venían en los datos de entrenamiento)
    if primera == "Si":
        fila["ESTADO_VICTIMA_G"] = None
    if estudia == "Si":
        fila["LUGAR_ESTUDIA"] = cat["LUGAR_ESTUDIA"][0]            # el valor más frecuente
        fila["TIPO_GESTION_ESTUDIA"] = cat["TIPO_GESTION_ESTUDIA"][0]
    # Los vacíos deben ir como NaN y no como None: el modelo solo reconoce NaN como "No marcado".
    # Con None las casillas vacías se codifican mal y la predicción cambia.
    fila = {c: (np.nan if v is None else v) for c, v in fila.items()}
    X = pd.DataFrame([fila])[op["columnas"]]
    proba = pd.Series(modelo.predict_proba(X)[0], index=modelo.classes_).sort_values(ascending=False)

    st.subheader(f"Predicción: violencia {proba.index[0].lower()}")
    for clase, p in proba.items():
        st.markdown(f"<span style='color:{COLORES[clase]}'>■</span> **{clase}**: {p:.1%}", unsafe_allow_html=True)
        st.progress(float(p))
    st.info("Las probabilidades son el promedio de lo que estiman los árboles del Random Forest para cada clase. "
            "Las variables que no aparecen en el formulario toman el valor más frecuente en los datos de entrenamiento.")
