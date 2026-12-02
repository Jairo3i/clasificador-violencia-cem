"""Preparación de datos: carga, filtrado, limpieza, eliminación de fuga y split 80/20.

Uso (desde la raíz del proyecto):  python src/preparacion.py
Genera data/processed/train.parquet y data/processed/test.parquet.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "raw" / "BD Registro de Casos - Año 2025 SDP.csv"
SALIDA = RAIZ / "data" / "processed"
OBJETIVO = "TIPO_VIOLENCIA"
SEMILLA = 42

# Variables con fuga: describen el acto de violencia (y por eso definen la clase),
# o se registran durante o después de la atención en el CEM.
FUGA_FIJAS = [
    "MODALIDADES_VCM",                  # describe la modalidad de la violencia
    "NIVEL_DE_RIESGO_VICTIMA",          # lo evalúa el CEM a partir de los hechos
    "CASO_TENTATIVA_DE_FEMINICIDIO",
    "MOVIL_TENTATIVA_DE_FEMINICIDIO",
    "MODALIDAD_TENTATIVA_DE_FEMINICIDIO",
    "DESEA_DENUNCIAR",                  # decisiones tomadas durante la atención
    "DESEA_PATROCINIO_LEGAL",
    "SITUACION_AGRESOR",
]
# Bloque de ~56 indicadores sí/no de actos concretos (de PERTURBACION_POSESION a OTRA_VSEX)
BLOQUE_ACTOS = ("PERTURBACION_POSESION", "OTRA_VSEX")

# Variables que se quitan por otros motivos (no por fuga)
OTRAS = [
    "CEM",                       # identificador del centro (437 valores): memoriza el centro, no generaliza
    "SEXO_VICTIMA",              # queda constante después de filtrar a mujeres
    "FECHA_INGRESO",             # se reemplaza por MES_INGRESO y DIA_SEMANA_INGRESO
    "PROV_DOMICILIO",            # códigos que solo tienen sentido dentro del departamento
    "DIST_DOMICILIO",            # o la provincia: el "1" se repite en cada uno
    "CENTRO_POBLADO_DOMICILIO",
]
NUMERICAS = ["EDAD_VICTIMA", "EDAD_AGRESOR", "HIJAS_VIVAS_0_17", "HIJOS_VIVOS_0_17",
             "HIJAS_VIVAS_18_MAS", "HIJOS_VIVOS_18_MAS"]


def cargar() -> pd.DataFrame:
    df = pd.read_csv(CSV, encoding="utf-8-sig", low_memory=False)
    print(f"Original: {df.shape}")
    # 1) Duplicados exactos (registro repetido): se quitan antes del split para que
    #    la misma fila no termine en train y en test a la vez.
    n = len(df)
    df = df.drop_duplicates()
    print(f"Duplicados eliminados: {n - len(df)}")
    # 2) Población de estudio: mujeres; se excluye la clase económica (735 casos, <0.5 %)
    df = df[(df["SEXO_VICTIMA"] == "Mujer") & (df[OBJETIVO] != "Económica o patrimonial")]
    print(f"Mujeres, 3 clases: {df.shape}")
    return df


def limpiar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Los vacíos vienen como " " en vez de NaN
    df = df.replace(r"^\s*$", np.nan, regex=True)
    # Variables derivadas de la fecha (formato m/d/aaaa, verificado: 0 errores al convertir)
    fecha = pd.to_datetime(df["FECHA_INGRESO"], format="%m/%d/%Y")
    df["MES_INGRESO"] = fecha.dt.month
    df["DIA_SEMANA_INGRESO"] = fecha.dt.dayofweek
    for c in NUMERICAS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    cols = list(df.columns)
    i, j = cols.index(BLOQUE_ACTOS[0]), cols.index(BLOQUE_ACTOS[1])
    actos = cols[i:j + 1]
    quitar = actos + FUGA_FIJAS + OTRAS
    print(f"Columnas quitadas: {len(actos)} de actos + {len(FUGA_FIJAS)} de fuga + {len(OTRAS)} otras")
    return df.drop(columns=quitar)


def main():
    df = limpiar(cargar())
    X, y = df.drop(columns=OBJETIVO), df[OBJETIVO]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEMILLA)
    SALIDA.mkdir(parents=True, exist_ok=True)
    X_tr.assign(**{OBJETIVO: y_tr}).to_parquet(SALIDA / "train.parquet", index=False)
    X_te.assign(**{OBJETIVO: y_te}).to_parquet(SALIDA / "test.parquet", index=False)
    print(f"Train: {X_tr.shape} | Test: {X_te.shape} | Variables: {X.shape[1]}")
    print("Proporción de clases en train:", y_tr.value_counts(normalize=True).round(3).to_dict())
    print("Proporción de clases en test: ", y_te.value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
