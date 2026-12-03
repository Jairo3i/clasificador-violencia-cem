# Clasificador del tipo de violencia – CEM 2025

Proyecto del curso Sistemas Inteligentes (UNMSM). Con los datos de contexto de un caso atendido en un Centro Emergencia Mujer (CEM), un modelo de clasificación predice si la violencia fue **psicológica, física o sexual**.

Es un ejercicio académico. No sirve para decidir casos reales ni reemplaza la evaluación de los profesionales del CEM.

La aplicación está hecha en Streamlit y se despliega en Streamlit Community Cloud. La página tiene diseño propio (HTML, CSS y JavaScript) y se muestra dentro de Streamlit como un componente; todo el cálculo se hace en Python con el modelo entrenado.

La página funciona como un sitio de varias pantallas, y se cambia de una a otra con el menú, las flechas de los lados o las flechas del teclado: inicio, explorar los datos, cómo se hizo, probar un caso (con comparación entre dos casos), el modelo por dentro (voto de los 150 árboles y camino de un árbol), resultados (con matriz de confusión interactiva), reto «¿Tú o el modelo?» con casos reales de prueba, y datos y límites.

## Resultado

Modelo final: Random Forest. F1-macro de 0.718 en el conjunto de prueba (28 205 casos), frente a 0.196 de la línea base.

## Contenido

| Carpeta o archivo | Qué tiene |
|---|---|
| `app/app.py` | Aplicación web en Streamlit: carga el modelo, arma la fila de cada caso y calcula la predicción y su explicación |
| `app/bosque.py` | Muestra el Random Forest por dentro: el voto de cada uno de sus 150 árboles y las preguntas que un árbol le hace a un caso |
| `app/interfaz/` | Página que ve la persona: estructura (`pagina.html`), diseño (`estilos.css`) y comportamiento en el navegador (`logica.js`) |
| `app/static/` | Fuentes de la página (licencia abierta OFL) |
| `app/opciones.json`, `app/info_modelo.json` | Opciones de la ficha y resultados del modelo; los genera `src/opciones_app.py` |
| `app/datos_interfaz.json` | Casos reales de prueba para el reto «¿Tú o el modelo?», resúmenes para explorar los datos y matriz de confusión; lo genera `src/datos_interfaz.py` |
| `.streamlit/` | Configuración de Streamlit (`config.toml`) |
| `models/` | Modelo entrenado (`modelo_final.joblib`) |
| `src/` | Código del proyecto: preparación, análisis exploratorio, preprocesamiento, modelado e informe |
| `requirements.txt` | Librerías que necesita la aplicación |

## Ejecutar la aplicación en tu computadora

```
pip install -r requirements.txt
streamlit run app/app.py
```

## Volver a entrenar el modelo

1. Descargar «BD Registro de Casos - Año 2025 SDP» (CSV) de la [Plataforma Nacional de Datos Abiertos](https://www.datosabiertos.gob.pe/dataset/registro-de-casos-del-centros-emergencia-mujer-y-familia-cemf-programa-nacional-para-la) y guardarlo en `data/raw/`.
2. Instalar además `pyarrow`, `matplotlib`, `scipy` y `python-docx`.
3. Ejecutar en orden: `src/preparacion.py`, `src/eda.py`, `src/modelado.py`, `src/opciones_app.py`, `src/datos_interfaz.py` y `src/informe.py`.

La carpeta `data/` no se sube al repositorio porque el CSV pesa 109 MB.

## Datos

Registro de casos de los Centros Emergencia Mujer, año 2025. Programa Nacional Warmi Ñan, Ministerio de la Mujer y Poblaciones Vulnerables (MIMP).
