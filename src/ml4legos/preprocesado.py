"""Construcción del preprocesado como un Pipeline de scikit-learn.

El preprocesado va dentro del Pipeline de cada modelo, así se ajusta solo con
los datos de entrenamiento de cada pliegue y no hay fuga de información.
"""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

_ESTRATEGIAS = {"media": "mean", "mediana": "median", "moda": "most_frequent"}


def inferir_tipos_columnas(
    X: pd.DataFrame,
    numericas: list[str] | None = None,
    categoricas: list[str] | None = None,
    ignorar: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Separa columnas numéricas y categóricas.

    Las listas indicadas tienen prioridad; el resto se deduce del dtype
    (numérico → numérica, lo demás → categórica).
    """
    fijadas = set(numericas or []) | set(categoricas or []) | set(ignorar or [])
    num = list(numericas or [])
    cat = list(categoricas or [])
    for col in X.columns:
        if col in fijadas:
            continue
        es_num = pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col])
        (num if es_num else cat).append(col)
    return num, cat


def _estrategia(valor: str) -> str:
    if valor not in _ESTRATEGIAS:
        raise ValueError(
            f"Imputación {valor!r} no válida. Usa una de estas: {', '.join(_ESTRATEGIAS)}."
        )
    return _ESTRATEGIAS[valor]


def construir_preprocesador(
    numericas: list[str],
    categoricas: list[str],
    imputacion_numerica: str = "media",
    imputacion_categorica: str = "moda",
    normalizar: bool = True,
    pasos_propios: list[tuple[str, object]] | None = None,
) -> Pipeline:
    """Pipeline con imputación, escalado y one-hot.

    ``pasos_propios`` engancha transformadores propios (ver ``ml4legos.propias``),
    que se aplican después del ColumnTransformer.
    """
    pasos_num = [("imputador", SimpleImputer(strategy=_estrategia(imputacion_numerica)))]
    if normalizar:
        pasos_num.append(("escalador", StandardScaler()))
    pasos_cat = [
        ("imputador", SimpleImputer(strategy=_estrategia(imputacion_categorica))),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformadores = []
    if numericas:
        transformadores.append(("num", Pipeline(pasos_num), numericas))
    if categoricas:
        transformadores.append(("cat", Pipeline(pasos_cat), categoricas))

    pasos: list[tuple[str, object]] = [("columnas", ColumnTransformer(transformadores))]
    pasos.extend(pasos_propios or [])
    return Pipeline(pasos)
