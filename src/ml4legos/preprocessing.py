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

_STRATEGIES = {"mean": "mean", "median": "median", "mode": "most_frequent"}


def infer_column_types(
    X: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Separa columnas numéricas y categóricas.

    Las listas indicadas tienen prioridad; el resto se deduce del dtype
    (numérico → numérica, lo demás → categórica).
    """
    fixed = set(numeric_features or []) | set(categorical_features or []) | set(ignore_features or [])
    num = list(numeric_features or [])
    cat = list(categorical_features or [])
    for col in X.columns:
        if col in fixed:
            continue
        is_num = pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col])
        (num if is_num else cat).append(col)
    return num, cat


def _strategy(value: str) -> str:
    if value not in _STRATEGIES:
        raise ValueError(
            f"Imputación {value!r} no válida. Usa una de estas: {', '.join(_STRATEGIES)}."
        )
    return _STRATEGIES[value]


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    numeric_imputation: str = "mean",
    categorical_imputation: str = "mode",
    normalize: bool = True,
    custom_steps: list[tuple[str, object]] | None = None,
) -> Pipeline:
    """Pipeline con imputación, escalado y one-hot.

    ``custom_steps`` engancha transformadores propios (ver ``ml4legos.contrib``),
    que se aplican después del ColumnTransformer.
    """
    num_steps = [("imputer", SimpleImputer(strategy=_strategy(numeric_imputation)))]
    if normalize:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy=_strategy(categorical_imputation))),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformers = []
    if numeric_features:
        transformers.append(("num", Pipeline(num_steps), numeric_features))
    if categorical_features:
        transformers.append(("cat", Pipeline(cat_steps), categorical_features))

    steps: list[tuple[str, object]] = [("columns", ColumnTransformer(transformers))]
    steps.extend(custom_steps or [])
    return Pipeline(steps)


def make_preprocessor(
    X: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
    numeric_imputation: str = "mean",
    categorical_imputation: str = "mode",
    normalize: bool = True,
    custom_steps: list[tuple[str, object]] | None = None,
) -> Pipeline:
    """Infiere los tipos de columna de ``X`` y devuelve el preprocesado sin ajustar.

    Atajo de ``infer_column_types`` + ``build_preprocessor``. Las columnas de
    ``ignore_features`` se descartan. El resultado se pasa a ``compare_models``
    o se pone delante de cualquier estimador en un ``Pipeline``::

        prep = make_preprocessor(X_train)
        board = compare_models(X_train, y_train, "classification", preprocessor=prep)
    """
    numeric, categorical = infer_column_types(
        X, numeric_features, categorical_features, ignore_features
    )
    return build_preprocessor(
        numeric,
        categorical,
        numeric_imputation=numeric_imputation,
        categorical_imputation=categorical_imputation,
        normalize=normalize,
        custom_steps=custom_steps,
    )
