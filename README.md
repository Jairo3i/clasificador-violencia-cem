# Clasificador del tipo de violencia – CEM 2025

Proyecto del curso Sistemas Inteligentes (UNMSM). Con los datos de contexto de un caso atendido en un Centro Emergencia Mujer (CEM), un modelo de clasificación predice si la violencia fue **psicológica, física o sexual**.

Es un ejercicio académico. No sirve para decidir casos reales ni reemplaza la evaluación de los profesionales del CEM.

La aplicación está hecha en Streamlit y se despliega en Streamlit Community Cloud.

## Resultado

Modelo final: Random Forest. F1-macro de 0.718 en el conjunto de prueba (28 205 casos), frente a 0.196 de la línea base.

## Contenido

| Carpeta o archivo | Qué tiene |
|---|---|
| `app/` | Aplicación web en Streamlit (`app.py`) y sus datos: opciones del formulario (`opciones.json`) y resultados del modelo (`info_modelo.json`) |
| `.streamlit/` | Colores y fuentes de la aplicación (`config.toml`) |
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
3. Ejecutar en orden: `src/preparacion.py`, `src/eda.py`, `src/modelado.py`, `src/opciones_app.py` y `src/informe.py`.

La carpeta `data/` no se sube al repositorio porque el CSV pesa 109 MB.

## Datos

Registro de casos de los Centros Emergencia Mujer, año 2025. Programa Nacional Warmi Ñan, Ministerio de la Mujer y Poblaciones Vulnerables (MIMP).
