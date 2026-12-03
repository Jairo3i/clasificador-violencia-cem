"""Aplicación web: clasificador del tipo de violencia (psicológica, física o sexual) con datos de contexto del caso.

Uso (desde la raíz del proyecto):  streamlit run app/app.py
Requiere models/modelo_final.joblib (src/modelado.py) y los archivos app/opciones.json y
app/info_modelo.json (src/opciones_app.py). Los colores y las fuentes están en .streamlit/config.toml.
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

st.set_page_config(page_title="Clasificador del tipo de violencia – CEM 2025", page_icon=":material/analytics:",
                   layout="wide")


@st.cache_resource
def cargar():
    modelo = joblib.load(RAIZ / "models" / "modelo_final.joblib")
    op = json.loads((RAIZ / "app" / "opciones.json").read_text(encoding="utf-8"))
    info = json.loads((RAIZ / "app" / "info_modelo.json").read_text(encoding="utf-8"))
    return modelo, op, info


modelo, op, info = cargar()
cat, defe, columnas = op["categorias"], op["por_defecto"], op["columnas"]
CLASES = info["clases"]   # orden fijo: así cada clase conserva siempre su color en los gráficos


def miles(n):
    """Número con espacio como separador de miles (112 818)."""
    return f"{n:,}".replace(",", " ")


VIOLETA = "#9b7fe0" if st.context.theme.type == "dark" else "#7e57c2"   # gráficos que no son de clases

# ------------------------------------------------------------------ textos de las opciones
SI_NO = {"Si": "Sí", "No": "No"}
QUIEN_INFORMA = {"Si": "La misma víctima", "No": "Otra persona"}   # en la ficha, INFORMANTE = "Si" es la propia víctima
VINCULOS = {"Vínculo relacional de pareja": "Pareja", "Vínculo relacional familiar": "Familiar",
            "Sin vínculo relacional de pareja ni familiar": "Sin vínculo"}
COL_DETALLE = {"Vínculo relacional de pareja": "VINCULO_PAREJA", "Vínculo relacional familiar": "VINCULO_FAMILIAR",
               "Sin vínculo relacional de pareja ni familiar": "SIN_VINCULO"}
VIVE = {"No": "No", "Si": "Sí", "Esporádicamente, va de vez en cuando": "A veces"}
FRECUENCIAS = [f for f in ["Diario", "Semanal", "Quincenal", "Mensual", "Intermitente"] if f in cat["FRECUENCIA_AGREDE"]]
FRECUENCIA_TEXTO = {"Diario": "a diario", "Semanal": "cada semana", "Quincenal": "cada quince días",
                    "Mensual": "cada mes", "Intermitente": "de forma intermitente"}
NOMBRES_VARIABLES = {
    "VINCULO_FAMILIAR": "Detalle del vínculo familiar", "SEXO_AGRESOR": "Sexo del agresor",
    "VINCULO_PAREJA": "Detalle del vínculo de pareja", "EDAD_VICTIMA": "Edad de la víctima",
    "ESTADO_AGRESOR_U_A": "Estado del agresor en la última agresión", "VINCULO_AGRESOR_VICTIMA": "Tipo de vínculo",
    "EDAD_AGRESOR": "Edad del agresor", "INFORMANTE": "Quién informa del caso",
    "AGRESOR_VIVE_CASA_VICTIMA": "Si el agresor vive con la víctima",
    "ESTADO_VICTIMA_U_A": "Estado de la víctima en la última agresión",
}

# ------------------------------------------------------------------ respuestas del formulario
# Caso típico: la respuesta más frecuente de cada pregunta en los datos de entrenamiento.
# Es el punto de partida del formulario y la referencia para explicar cada predicción.
TIPICO = {
    "edad_v": int(defe["EDAD_VICTIMA"]), "estudia": defe["ESTUDIA"], "informante": defe["INFORMANTE"],
    "acude": defe["ACUDE_SOLA"], "sexo_a": defe["SEXO_AGRESOR"], "edad_a": int(defe["EDAD_AGRESOR"]),
    "estado_ua": defe["ESTADO_AGRESOR_U_A"], "vinculo": defe["VINCULO_AGRESOR_VICTIMA"],
    "det_VINCULO_PAREJA": cat["VINCULO_PAREJA"][0], "det_VINCULO_FAMILIAR": cat["VINCULO_FAMILIAR"][0],
    "det_SIN_VINCULO": cat["SIN_VINCULO"][0], "vive": defe["AGRESOR_VIVE_CASA_VICTIMA"],
    "primera": defe["PRIMERA_VEZ_AGREDE"], "frecuencia": defe["FRECUENCIA_AGREDE"], "estado_g": defe["ESTADO_AGRESOR_G"],
}
EJEMPLOS = {
    "Niña de 12 años, agresor familiar": {
        "edad_v": 12, "estudia": "Si", "informante": "No", "acude": "No", "edad_a": 40,
        "vinculo": "Vínculo relacional familiar", "det_VINCULO_FAMILIAR": "Padrastro/Madrastra", "vive": "Si",
        "primera": "Si"},
    "Mujer de 35 años, pareja conviviente": {
        "edad_v": 35, "edad_a": 40, "estado_ua": "Efectos de alcohol", "det_VINCULO_PAREJA": "Conviviente",
        "vive": "Si", "primera": "No", "frecuencia": "Diario", "estado_g": "Efectos de alcohol"},
    "Adolescente de 16 años, agresor desconocido": {
        "edad_v": 16, "estudia": "Si", "informante": "No", "acude": "No", "edad_a": 30,
        "vinculo": "Sin vínculo relacional de pareja ni familiar", "det_SIN_VINCULO": "Desconocido/a", "primera": "Si"},
    "Mujer de 68 años, agresor hijo": {
        "edad_v": 68, "edad_a": 40, "vinculo": "Vínculo relacional familiar", "det_VINCULO_FAMILIAR": "Hijo/a",
        "vive": "Si", "primera": "No", "frecuencia": "Semanal"},
}

for clave, valor in TIPICO.items():   # valores iniciales (y de las preguntas que estaban ocultas)
    st.session_state.setdefault(clave, valor)


def cargar_caso(cambios):
    """Pone en el formulario el caso típico con los cambios del ejemplo elegido."""
    st.session_state.update({**TIPICO, **cambios})


def fila_modelo(r):
    """Convierte las respuestas del formulario en la fila completa (99 variables) que espera el modelo."""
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


def texto_respuesta(nombre, r):
    """Describe en palabras la respuesta dada a cada factor (para el gráfico de explicación)."""
    det = r["det_" + COL_DETALLE[r["vinculo"]]]
    return {
        "Edad de la víctima": f"{r['edad_v']} años",
        "Estudia": "estudia" if r["estudia"] == "Si" else "no estudia",
        "Quién informa": QUIEN_INFORMA[r["informante"]].lower(),
        "Acude sola": "acude sola" if r["acude"] == "Si" else "no acude sola" if r["acude"] == "No" else r["acude"].lower(),
        "Sexo del agresor": r["sexo_a"].lower(),
        "Edad del agresor": f"{r['edad_a']} años",
        "Agresor en la última agresión": r["estado_ua"].lower(),
        "Vínculo": f"{VINCULOS[r['vinculo']].lower()}, {det.lower()}",
        "Convivencia": {"Si": "vive con la víctima", "No": "no vive con la víctima"}.get(r["vive"], "vive a veces"),
        "Historial": "primera agresión" if r["primera"] == "Si"
        else f"agresiones previas {FRECUENCIA_TEXTO.get(r['frecuencia'], r['frecuencia'].lower())}",
    }[nombre]


# Cada factor agrupa las respuestas que se cambian juntas al explicar la predicción
FACTORES = {
    "Edad de la víctima": ["edad_v"], "Estudia": ["estudia"], "Quién informa": ["informante"],
    "Acude sola": ["acude"], "Sexo del agresor": ["sexo_a"], "Edad del agresor": ["edad_a"],
    "Agresor en la última agresión": ["estado_ua"],
    "Vínculo": ["vinculo", "det_VINCULO_PAREJA", "det_VINCULO_FAMILIAR", "det_SIN_VINCULO"],
    "Convivencia": ["vive"], "Historial": ["primera", "frecuencia", "estado_g"],
}


def predecir(r):
    """Devuelve las probabilidades del caso y cuánto pesa cada respuesta.

    El peso de un factor es cuántos puntos cambia la probabilidad de la clase predicha si solo esa
    respuesta se reemplaza por la del caso típico (las demás quedan igual).
    """
    variantes = {n: {**r, **{k: TIPICO[k] for k in claves}} for n, claves in FACTORES.items()}
    variantes = {n: v for n, v in variantes.items() if fila_modelo(v) != fila_modelo(r)}   # solo las que cambian algo
    X = pd.DataFrame([fila_modelo(r)] + [fila_modelo(v) for v in variantes.values()])[columnas]
    proba = pd.DataFrame(modelo.predict_proba(X), columns=modelo.classes_)[CLASES] * 100
    caso, ganadora = proba.iloc[0], proba.iloc[0].idxmax()
    pesos = pd.DataFrame({"factor": [f"{n}: {texto_respuesta(n, r)}" for n in variantes],
                          "puntos": (caso[ganadora] - proba[ganadora].iloc[1:]).round(1).to_numpy()})
    return caso, ganadora, pesos


# ================================================================== página
st.title("Clasificador del tipo de violencia")
st.markdown("Con los datos de contexto de un caso atendido en un Centro Emergencia Mujer (CEM), un modelo de "
            "Machine Learning estima si la violencia fue **psicológica, física o sexual**. Proyecto del curso "
            "Sistemas Inteligentes (UNMSM) con datos abiertos del MIMP de 2025.")

tab_caso, tab_como, tab_rinde, tab_datos = st.tabs([
    ":material/edit_note: Probar un caso", ":material/account_tree: Cómo funciona",
    ":material/monitoring: Cómo rinde el modelo", ":material/info: Datos y límites"])

# ------------------------------------------------------------------ pestaña 1: probar un caso
with tab_caso:
    st.markdown("Cambia las respuestas de la ficha y el resultado se actualiza solo. Para empezar rápido, carga un "
                "caso de ejemplo.")
    with st.container(horizontal=True):
        for nombre, cambios in EJEMPLOS.items():
            st.button(nombre, on_click=cargar_caso, args=(cambios,), key=f"ej_{nombre}")
        st.button("Caso típico", on_click=cargar_caso, args=({},), icon=":material/restart_alt:", type="tertiary",
                  help="Vuelve a las respuestas más frecuentes en los datos.")

    col_ficha, col_resultado = st.columns([7, 5], gap="large")

    with col_ficha, st.container(border=True):
        st.subheader("1. Víctima", anchor=False)
        c1, c2 = st.columns(2)
        c1.number_input("Edad de la víctima", 0, 99, key="edad_v")
        c2.segmented_control("¿Quién informa del caso?", list(QUIEN_INFORMA), key="informante", required=True,
                             format_func=QUIEN_INFORMA.get,
                             help="En los casos de niñas y adolescentes suele informar otra persona.")
        c1.segmented_control("¿Estudia?", ["Si", "No"], key="estudia", required=True, format_func=SI_NO.get)
        c2.selectbox("¿Acude sola al CEM?", cat["ACUDE_SOLA"], key="acude", format_func=lambda v: SI_NO.get(v, v))

        st.subheader("2. Agresor", anchor=False)
        c1, c2 = st.columns(2)
        c1.segmented_control("Sexo del agresor", cat["SEXO_AGRESOR"], key="sexo_a", required=True)
        c2.number_input("Edad del agresor", 14, 99, key="edad_a")
        st.selectbox("Estado del agresor en la última agresión", cat["ESTADO_AGRESOR_U_A"], key="estado_ua")

        st.subheader("3. Vínculo entre ambos", anchor=False)
        st.segmented_control("Tipo de vínculo", list(VINCULOS), key="vinculo", required=True, format_func=VINCULOS.get)
        c1, c2 = st.columns(2)
        col_det = COL_DETALLE[st.session_state["vinculo"]]   # las opciones del detalle dependen del tipo de vínculo
        c1.selectbox("Detalle del vínculo", cat[col_det], key=f"det_{col_det}")
        c2.segmented_control("¿El agresor vive en la casa de la víctima?", list(VIVE), key="vive", required=True,
                             format_func=VIVE.get)

        st.subheader("4. Historial de agresiones", anchor=False)
        st.segmented_control("¿Es la primera vez que la agrede?", ["Si", "No"], key="primera", required=True,
                             format_func=SI_NO.get)
        if st.session_state["primera"] == "No":   # la ficha solo registra esto cuando ya hubo agresiones antes
            c1, c2 = st.columns(2)
            c1.selectbox("Frecuencia de las agresiones", FRECUENCIAS, key="frecuencia")
            c2.selectbox("Estado habitual del agresor", cat["ESTADO_AGRESOR_G"], key="estado_g")

    respuestas = {k: st.session_state[k] for k in TIPICO}
    caso, ganadora, pesos = predecir(respuestas)
    orden = caso.sort_values(ascending=False)
    segunda, margen = orden.index[1], orden.iloc[0] - orden.iloc[1]

    with col_resultado, st.container(border=True):
        st.caption("Lo que estima el modelo para este caso")
        st.header(f"Violencia {ganadora.lower()}", anchor=False)
        st.markdown(f"Probabilidad de **{caso[ganadora]:.1f} %**. La segunda opción es {segunda.lower()}, "
                    f"con {caso[segunda]:.1f} %.")
        st.echarts_chart({
            "dataset": {"source": pd.DataFrame({"tipo": CLASES, "probabilidad": caso[CLASES].round(1).to_numpy()})},
            "grid": {"left": 4, "right": 64, "top": 4, "bottom": 4, "containLabel": True},
            "xAxis": {"type": "value", "min": 0, "max": 100, "show": False},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}, "axisLine": {"show": False},
                      "axisLabel": {"fontSize": 14}},
            "tooltip": {"valueFormatter": "%.1f %%"},
            "series": [{"type": "bar", "colorBy": "data", "barWidth": 22,
                        "encode": {"x": "probabilidad", "y": "tipo"},
                        "label": {"show": True, "position": "right", "formatter": "{@probabilidad} %", "fontSize": 14}}],
        }, height=150, alt=f"Probabilidad de cada tipo de violencia; la mayor es {ganadora.lower()}, "
                           f"con {caso[ganadora]:.1f} %")
        if margen < 15:
            st.warning(f"Solo {margen:.0f} puntos separan a «{ganadora.lower()}» de «{segunda.lower()}». "
                       "Conviene leerlo como un caso dudoso entre esos dos tipos.", title="Resultado ajustado",
                       icon=":material/balance:")
        st.caption(f"En los datos de prueba, cuando el modelo predijo «{ganadora.lower()}» acertó en "
                   f"{info['por_clase'][ganadora]['precision'] * 100:.0f} de cada 100 casos.")

        st.subheader("Qué respuestas pesan más", anchor=False)
        pesos = pesos[pesos["puntos"].abs() >= 1].sort_values("puntos", key=abs, ascending=False).head(5)
        if pesos.empty:
            st.markdown("Este caso es casi igual al caso típico de los datos, así que ninguna respuesta destaca.")
        else:
            pesos["etiqueta"] = pesos["puntos"].map("{:+.0f} pts".format)
            st.echarts_chart({
                "dataset": {"source": pesos},
                "grid": {"left": 4, "right": 70, "top": 4, "bottom": 4, "containLabel": True},
                "xAxis": {"type": "value", "show": False},
                "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False},
                          "axisLabel": {"width": 190, "overflow": "break", "fontSize": 13}},
                "tooltip": {"valueFormatter": "%+.1f puntos"},
                "series": [{"type": "bar", "barWidth": 16, "itemStyle": {"color": VIOLETA},
                            "encode": {"x": "puntos", "y": "factor", "tooltip": ["puntos"]},
                            "label": {"show": True, "position": "right", "formatter": "{@etiqueta}", "fontSize": 13}}],
            }, height=60 + 44 * len(pesos),
                alt=f"Respuestas que más cambian la probabilidad de violencia {ganadora.lower()}; la que más pesa es "
                    f"{pesos.iloc[0]['factor']}")
            st.caption(f"Puntos que cambia la probabilidad de «{ganadora.lower()}» gracias a cada respuesta, frente a "
                       "la respuesta más frecuente en los datos. Un valor positivo la sube y uno negativo la baja. "
                       "Es una aproximación: cada respuesta se cambia sola.")

    with col_resultado, st.expander("Cómo leer el resultado", icon=":material/help:", expanded=True):
        st.markdown(
            "- **El modelo no decide, estima.** Da una probabilidad para cada tipo y muestra como predicción el más "
            "probable.\n"
            "- **Solo ve el contexto.** No sabe qué ocurrió en la agresión: usa la edad, el vínculo, el historial y "
            "otros datos de la ficha. Las variables que no se preguntan aquí toman su valor más frecuente.\n"
            "- **Acierta más con la violencia sexual** y confunde con frecuencia la física con la psicológica, que "
            "suelen darse en la misma relación. Los detalles están en la pestaña «Cómo rinde el modelo».")
    st.caption("Demostración académica. No sirve para decidir casos reales ni reemplaza la evaluación de los "
               "profesionales del CEM.")

# ------------------------------------------------------------------ pestaña 2: cómo funciona
with tab_como:
    st.markdown(f"El modelo aprendió de **{miles(info['n_entrenamiento'])} casos reales** de 2025 en los que ya se "
                "conocía el tipo de violencia. Por eso es **aprendizaje supervisado**, y como la respuesta es una "
                "categoría con tres opciones, es un problema de **clasificación multiclase**.")
    st.mermaid_chart("""
flowchart LR
    A["Base del MIMP<br/>169 536 casos"] --> B["Limpieza<br/>mujeres y 3 tipos"]
    B --> C["Sin pistas directas<br/>se quitan 64 variables"]
    C --> D["División<br/>80 % entrena, 20 % prueba"]
    D --> E["4 modelos<br/>comparados"]
    E --> F["Ajuste del mejor<br/>Random Forest"]
    F --> G["Evaluación final<br/>28 205 casos nuevos"]
""", alt="Proceso del proyecto: de la base del MIMP a la limpieza, la división de los datos, la comparación de "
         "cuatro modelos, el ajuste del mejor y la evaluación final")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("El proceso, paso a paso", anchor=False)
        st.markdown(
            "1. **Datos.** Registro de casos de los CEM de 2025: 169 536 filas y 168 columnas.\n"
            "2. **Limpieza.** Se quitan 391 filas repetidas y se trabaja con los casos de mujeres y tres tipos de "
            "violencia: quedan 141 023.\n"
            "3. **Sin pistas directas.** La ficha tiene 56 casillas de actos concretos (golpes, insultos, "
            "violación) que casi dicen la respuesta. Se quitan, junto con lo que el CEM anota durante o después de "
            f"la atención. Quedan {info['n_variables']} variables de contexto.\n"
            "4. **División.** 80 % de los casos para entrenar y 20 % guardados para la prueba final.\n"
            "5. **Preparación.** Los vacíos se completan, las categorías se pasan a números y las cantidades se "
            "ponen en la misma escala.\n"
            "6. **Comparación.** Se prueban cuatro modelos con validación cruzada de 5 partes.\n"
            "7. **Ajuste.** Se afinan los hiperparámetros del mejor, el Random Forest.\n"
            "8. **Evaluación.** El modelo final se mide una sola vez con los casos que nunca vio.")
    with c2:
        st.subheader("Ideas clave", anchor=False)
        with st.expander("¿Qué es un Random Forest?", expanded=True):
            st.markdown("Son 150 árboles de decisión. Cada árbol hace preguntas del tipo «¿la víctima tiene menos "
                        "de 17 años?» y llega a una respuesta. Cada uno se entrena con una muestra distinta de "
                        "casos y de variables, y el resultado final combina lo que opinan todos. Así se equivoca "
                        "menos que un solo árbol.")
        with st.expander("¿Por qué se quitan variables que ayudarían a acertar?"):
            st.markdown("Porque sería hacer trampa. Si el modelo ve la casilla «violación», acierta que la "
                        "violencia es sexual sin aprender nada. A eso se le llama **fuga de información**. El "
                        "objetivo es anticipar el tipo de violencia solo con el contexto del caso.")
        with st.expander("¿Qué es el F1-macro?"):
            st.markdown("Es la nota del modelo, de 0 a 1. Para cada tipo de violencia combina dos preguntas: "
                        "cuántos casos reales reconoce y cuántas veces acierta cuando lo predice. Luego promedia "
                        "los tres tipos por igual, para que el tipo menos frecuente (sexual) pese lo mismo que "
                        "los otros.")
        with st.expander("¿De dónde sale la explicación de cada caso?"):
            st.markdown("De volver a preguntarle al modelo. Para cada respuesta de la ficha se calcula cuánto "
                        "cambiaría la probabilidad si esa respuesta fuera la más frecuente en los datos y las "
                        "demás quedaran igual.")

# ------------------------------------------------------------------ pestaña 3: cómo rinde el modelo
with tab_rinde:
    base = next(m for m in info["comparacion"] if m["modelo"].startswith("Dummy"))
    st.markdown(f"Estas cifras salen de los **{miles(info['n_prueba'])} casos de prueba**, que el modelo no vio "
                "durante el entrenamiento. Son las mismas del informe.")
    with st.grid(4):
        st.metric("F1-macro del modelo", f"{info['prueba']['f1_macro']:.3f}", border=True,
                  help="Promedio del F1 de los tres tipos de violencia. Va de 0 a 1.")
        st.metric("F1-macro sin aprender nada", f"{base['f1_macro']:.3f}", border=True,
                  help="Lo que obtiene un modelo que siempre responde el tipo más frecuente. Es la línea base.")
        st.metric("Exactitud", f"{info['prueba']['accuracy'] * 100:.1f} %", border=True,
                  help="Porcentaje de casos de prueba en los que acierta el tipo de violencia.")
        st.metric("Casos de prueba", miles(info["n_prueba"]), border=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Por tipo de violencia", anchor=False)
        por_clase = pd.DataFrame([{"Tipo": c, "Reconoce": v["recall"] * 100, "Acierta al predecirlo": v["precision"] * 100,
                                   "Casos de prueba": miles(v["casos"])} for c, v in info["por_clase"].items()])
        barra = dict(min_value=0, max_value=100, format="%.0f %%")
        st.dataframe(por_clase, hide_index=True, column_config={
            "Reconoce": st.column_config.ProgressColumn(help="De los casos reales de ese tipo, cuántos detecta (recall).", **barra),
            "Acierta al predecirlo": st.column_config.ProgressColumn(help="De las veces que predice ese tipo, cuántas acierta (precisión).", **barra),
        }, alt="Recall y precisión por tipo de violencia; la violencia sexual es la mejor reconocida")
        st.caption("La violencia sexual es la que mejor reconoce. La física es la más difícil.")

        st.subheader("Variables que más usa", anchor=False)
        importancia = pd.DataFrame(info["importancia"])
        importancia["variable"] = importancia["variable"].map(lambda v: NOMBRES_VARIABLES.get(v, v))
        st.echarts_chart({
            "dataset": {"source": importancia},
            "grid": {"left": 4, "right": 56, "top": 4, "bottom": 4, "containLabel": True},
            "xAxis": {"type": "value", "show": False},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False},
                      "axisLabel": {"width": 210, "overflow": "break"}},
            "tooltip": {"valueFormatter": "%.3f"},
            "series": [{"type": "bar", "barWidth": 14, "itemStyle": {"color": VIOLETA},
                        "encode": {"x": "caida", "y": "variable", "tooltip": ["caida"]},
                        "label": {"show": True, "position": "right", "formatter": "{@caida}"}}],
        }, height=60 + 36 * len(importancia),
            alt="Las diez variables más importantes para el modelo; la primera es el detalle del vínculo familiar")
        st.caption("Cuánto baja el F1-macro si se desordena cada variable (importancia por permutación). "
                   "Cuanto más baja, más depende el modelo de ella.")
    with c2:
        st.subheader("Dónde se confunde", anchor=False)
        matriz = pd.DataFrame(np.array(info["matriz_confusion"]) * 100, columns=CLASES).round(0).astype(int)
        matriz.insert(0, "real", [f"Caso real: {c.lower()}" for c in CLASES])
        st.echarts_chart({
            "legend": {"top": 0},
            "dataset": {"source": matriz},
            "grid": {"left": 4, "right": 12, "top": 36, "bottom": 4, "containLabel": True},
            "xAxis": {"type": "value", "max": 100, "show": False},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}},
            "tooltip": {"valueFormatter": "%d %%"},
            "series": [{"type": "bar", "stack": "total", "name": c, "barWidth": 26, "encode": {"x": c, "y": "real"},
                        "label": {"show": True, "color": "#ffffff", "formatter": "{@" + c + "}"}} for c in CLASES],
        }, height=230, alt="De cada 100 casos reales de cada tipo, cómo los clasifica el modelo; la mayor confusión "
                           "es entre física y psicológica")
        fis_psi = round(info["matriz_confusion"][1][0] * 100)
        st.caption(f"De cada 100 casos reales de cada tipo, cuántos predice como cada tipo. Por ejemplo, {fis_psi} "
                   "de cada 100 casos físicos se predicen como psicológicos: ambos suelen darse en la misma relación "
                   "de pareja o familiar.")

        st.subheader("Comparación de modelos", anchor=False)
        st.echarts_chart({
            "dataset": {"source": pd.DataFrame(info["comparacion"]).round(3)},
            "grid": {"left": 4, "right": 56, "top": 4, "bottom": 4, "containLabel": True},
            "xAxis": {"type": "value", "min": 0, "max": 1, "show": False},
            "yAxis": {"type": "category", "inverse": True, "axisTick": {"show": False}},
            "tooltip": {"valueFormatter": "%.3f"},
            "series": [{"type": "bar", "barWidth": 18, "itemStyle": {"color": VIOLETA},
                        "encode": {"x": "f1_macro", "y": "modelo", "tooltip": ["f1_macro"]},
                        "label": {"show": True, "position": "right", "formatter": "{@f1_macro}"}}],
        }, height=200, alt="F1-macro de los cuatro modelos en validación cruzada; Random Forest es el mejor con 0.707")
        st.caption("F1-macro en validación cruzada. Los tres modelos que aprenden superan con claridad a la línea "
                   "base; se eligió Random Forest.")

# ------------------------------------------------------------------ pestaña 4: datos y límites
with tab_datos:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.subheader("Los datos", anchor=False)
        st.markdown(
            "- **Fuente:** «BD Registro de Casos - Año 2025», del Programa Nacional Warmi Ñan (MIMP), publicada en "
            "la [Plataforma Nacional de Datos Abiertos](https://www.datosabiertos.gob.pe/dataset/registro-de-casos-"
            "del-centros-emergencia-mujer-y-familia-cemf-programa-nacional-para-la).\n"
            "- **Cada fila** es un caso atendido en un CEM durante 2025.\n"
            "- **Población de estudio:** casos de mujeres con violencia psicológica, física o sexual. La violencia "
            "económica o patrimonial se excluyó por tener muy pocos casos.\n"
            f"- **Tamaño:** {miles(info['n_entrenamiento'])} casos para entrenar y {miles(info['n_prueba'])} para la "
            f"prueba, con {info['n_variables']} variables de contexto.")
        st.subheader("Créditos", anchor=False)
        st.markdown("Trabajo del curso Sistemas Inteligentes, Universidad Nacional Mayor de San Marcos. "
                    "El código está en [GitHub](https://github.com/Jairo3i/clasificador-violencia-cem).")
    with c2:
        st.subheader("Límites del modelo", anchor=False)
        st.markdown(
            "- **Un solo tipo por caso.** La ficha registra un tipo de violencia, aunque en la realidad suelen "
            "darse varios a la vez. Eso pone un tope a lo que el modelo puede acertar.\n"
            "- **Solo casos que llegaron a un CEM.** No representa toda la violencia que ocurre en el país.\n"
            "- **Un solo año.** Se entrenó con datos de 2025; con datos de otros años puede rendir distinto.\n"
            "- **Formulario corto.** Aquí se preguntan las variables principales; las demás toman su valor más "
            "frecuente.")
        st.warning("El modelo es un ejercicio académico. No debe usarse para decidir casos reales ni reemplaza la "
                   "evaluación de los profesionales del CEM.", title="Uso responsable", icon=":material/gavel:")
        st.info("La Línea 100 del MIMP orienta de forma gratuita, las 24 horas, todos los días.",
                title="Si tú o alguien que conoces vive una situación de violencia", icon=":material/call:")
