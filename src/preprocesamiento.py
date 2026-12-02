"""Preprocesamiento reutilizable (lo importan modelado.py y la app de Streamlit).

Todo se aprende con .fit() solo sobre los datos de entrenamiento de cada fold, así que
no hay fuga de información desde validación o test.
"""
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Variables numéricas reales. DPTO_DOMICILIO es un código y se trata como categórica.
NUMERICAS = ["EDAD_VICTIMA", "EDAD_AGRESOR", "HIJAS_VIVAS_0_17", "HIJOS_VIVOS_0_17",
             "HIJAS_VIVAS_18_MAS", "HIJOS_VIVOS_18_MAS", "MES_INGRESO", "DIA_SEMANA_INGRESO"]


class QuitarCasiConstantes(BaseEstimator, TransformerMixin):
    """Quita las columnas en las que un mismo valor (incluido el vacío) ocupa más de `umbral` de las filas.
    No aportan información y solo agregan ruido y tiempo de cómputo."""

    def __init__(self, umbral=0.995):
        self.umbral = umbral

    def fit(self, X, y=None):
        dom = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
        self.quitar_ = list(dom.index[dom > self.umbral])
        return self

    def transform(self, X):
        return X.drop(columns=self.quitar_)


class ATexto(BaseEstimator, TransformerMixin):
    """Convierte las categóricas a texto para que el OneHotEncoder reciba un solo tipo (DPTO es un número)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for c in X.select_dtypes("number").columns:
            X[c] = X[c].map(lambda v: v if pd.isna(v) else str(int(v))).astype(object)
        return X


def construir_preprocesador() -> Pipeline:
    numerico = Pipeline([
        ("imputar", SimpleImputer(strategy="median")),   # EDAD_AGRESOR tiene ~3 % de vacíos reales
        ("escalar", StandardScaler()),                   # necesario para la regresión logística
    ])
    categorico = Pipeline([
        ("texto", ATexto()),
        # En las casillas, el vacío significa "no marcado", así que es una categoría y no un dato perdido
        ("imputar", SimpleImputer(strategy="constant", fill_value="No marcado")),
        # Las categorías con menos de 50 casos se agrupan en "infrecuente" para evitar sobreajuste
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50)),
    ])
    columnas = ColumnTransformer([
        ("num", numerico, make_column_selector(pattern="^(?:" + "|".join(NUMERICAS) + ")$")),
        ("cat", categorico, make_column_selector(pattern="^(?!(?:" + "|".join(NUMERICAS) + ")$)")),
    ])
    return Pipeline([("casi_constantes", QuitarCasiConstantes()), ("columnas", columnas)])


def separar(df: pd.DataFrame, objetivo="TIPO_VIOLENCIA"):
    return df.drop(columns=objetivo), df[objetivo]
