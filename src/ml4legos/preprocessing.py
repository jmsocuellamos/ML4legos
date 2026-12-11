"""Preprocesado de los datos como un Pipeline de scikit-learn.

El preprocesado se AJUSTA solo con el conjunto de entrenamiento y después se
APLICA al test, así no hay fuga de información. Hay dos formas de usarlo:

- ``preproces_df(train, test, target)``: hace todo en una llamada y devuelve
  los conjuntos ya preprocesados, separados en ``X`` e ``y``, y el pipeline
  ajustado.
- ``make_preprocessor(X)`` / ``build_preprocessor(...)``: devuelven el pipeline
  SIN ajustar, para ponerlo delante de un modelo (por ejemplo en
  ``cv_models``), de modo que se ajuste dentro de cada pliegue.

Opciones disponibles (ver las constantes ``NUMERIC_IMPUTATIONS``, ``SCALINGS``,
``CATEGORICAL_IMPUTATIONS`` y ``ENCODINGS``).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer

try:  # estable desde scikit-learn 1.10
    from sklearn.impute import IterativeImputer
except ImportError:  # scikit-learn < 1.10: hay que activarlo
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

# --------------------------------------------------------------------------- opciones
NUMERIC_IMPUTATIONS = {
    "mean": "Media de la variable (SimpleImputer).",
    "median": "Mediana de la variable (SimpleImputer). Robusta frente a atípicos.",
    "most_frequent": "Valor más frecuente (SimpleImputer). Alias: 'mode'.",
    "constant": "Valor fijo indicado en numeric_fill_value (por defecto 0) (SimpleImputer).",
    "knn": "Media de los k casos más parecidos (KNNImputer, k = knn_neighbors).",
    "iterative": "Regresión de cada variable sobre las demás, por rondas (IterativeImputer).",
    "none": "No imputa (los valores perdidos se mantienen).",
}

SCALINGS = {
    "standard": "Media 0 y desviación típica 1 (StandardScaler).",
    "minmax": "Reescala al intervalo [0, 1] (MinMaxScaler).",
    "maxabs": "Divide por el máximo valor absoluto: intervalo [-1, 1] (MaxAbsScaler).",
    "robust": "Resta la mediana y divide por el rango intercuartílico (RobustScaler).",
    "quantile-uniform": "Transforma a una distribución uniforme en [0, 1] con los cuantiles (QuantileTransformer).",
    "quantile-normal": "Transforma a una distribución normal con los cuantiles (QuantileTransformer).",
    "yeo-johnson": "Transformación de potencia Yeo-Johnson hacia la normalidad + media 0 y DT 1 (PowerTransformer).",
    "box-cox": "Transformación de potencia Box-Cox + media 0 y DT 1; solo valores > 0 (PowerTransformer).",
    "none": "Sin estandarizar.",
}

CATEGORICAL_IMPUTATIONS = {
    "most_frequent": "Categoría más frecuente (SimpleImputer). Alias: 'mode'.",
    "constant": "Nueva categoría con el valor de categorical_fill_value, por defecto 'missing' (SimpleImputer).",
    "none": "No imputa (la codificación one-hot trata el perdido como una categoría más).",
}

ENCODINGS = {
    "onehot": "Una columna 0/1 por categoría (OneHotEncoder).",
    "ordinal": "Un entero por categoría, en orden alfabético o el del tipo category (OrdinalEncoder).",
    "target": "Media del objetivo en cada categoría, con validación cruzada interna (TargetEncoder).",
}

_ALIASES = {"mode": "most_frequent", None: "none", False: "none"}


def _option(value, options: dict, what: str) -> str:
    value = _ALIASES.get(value, value)
    if value not in options:
        raise ValueError(f"{what} {value!r} no válido. Opciones: {', '.join(options)}.")
    return value


def _target_encoder(seed):
    """TargetEncoder reproducible en scikit-learn 1.7 a 1.9+ (en 1.9 cambia cómo se fija el azar)."""
    import inspect

    from sklearn.model_selection import KFold

    if inspect.signature(TargetEncoder).parameters["random_state"].default == "deprecated":
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=seed))
    return TargetEncoder(random_state=seed)


class _QuantileTransformer(QuantileTransformer):
    """QuantileTransformer que usa como mucho tantos cuantiles como casos (evita el aviso)."""

    def fit(self, X, y=None):
        self.n_quantiles = min(self.n_quantiles, len(X))
        return super().fit(X, y)


def _to_object(X):
    """Convierte a texto/objeto (las booleanas se tratan como categorías)."""
    return X.astype(object).where(pd.notna(X), np.nan) if isinstance(X, pd.DataFrame) else X.astype(object)


# --------------------------------------------------------------------------- tipos
def infer_column_types(
    X: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Separa columnas numéricas y categóricas.

    Las listas indicadas tienen prioridad; el resto se deduce del tipo: numérico
    (salvo booleano) es numérica; ``category``, ``object``, ``string`` y ``bool``
    son categóricas. Las columnas de ``ignore_features`` se descartan.
    """
    given = list(numeric_features or []) + list(categorical_features or []) + list(ignore_features or [])
    unknown = [c for c in given if c not in X.columns]
    if unknown:
        raise KeyError(f"Estas columnas no están en los datos: {unknown}.")
    fixed = set(given)
    num = list(numeric_features or [])
    cat = list(categorical_features or [])
    for col in X.columns:
        if col in fixed:
            continue
        is_num = pd.api.types.is_numeric_dtype(X[col]) and not pd.api.types.is_bool_dtype(X[col])
        (num if is_num else cat).append(col)
    return num, cat


# --------------------------------------------------------------------------- piezas
def numeric_pipeline(
    imputation: str = "median",
    scaling: str = "standard",
    fill_value: float | None = None,
    knn_neighbors: int = 5,
    missing_indicator: bool = False,
    seed: int | None = 42,
) -> Pipeline:
    """Pipeline para las predictoras numéricas: imputación y estandarización.

    Parameters
    ----------
    imputation
        Cómo imputar los perdidos. Opciones en ``NUMERIC_IMPUTATIONS``.
    scaling
        Método de estandarización. Opciones en ``SCALINGS``.
    fill_value
        Valor para ``imputation="constant"`` (por defecto 0).
    knn_neighbors
        Vecinos para ``imputation="knn"``.
    missing_indicator
        Si es True, añade una columna 0/1 por cada variable con perdidos en el
        entrenamiento que indica qué valores se han imputado.
    seed
        Semilla para los métodos con azar (iterative, quantile).
    """
    imputation = _option(imputation, NUMERIC_IMPUTATIONS, "Imputación numérica")
    scaling = _option(scaling, SCALINGS, "Estandarización")
    steps = []
    if imputation in ("mean", "median", "most_frequent", "constant"):
        extra = {"fill_value": 0 if fill_value is None else fill_value} if imputation == "constant" else {}
        steps.append(("imputer", SimpleImputer(strategy=imputation, add_indicator=missing_indicator, **extra)))
    elif imputation == "knn":
        steps.append(("imputer", KNNImputer(n_neighbors=knn_neighbors, add_indicator=missing_indicator)))
    elif imputation == "iterative":
        steps.append(("imputer", IterativeImputer(random_state=seed, add_indicator=missing_indicator)))

    scalers = {
        "standard": lambda: StandardScaler(),
        "minmax": lambda: MinMaxScaler(),
        "maxabs": lambda: MaxAbsScaler(),
        "robust": lambda: RobustScaler(),
        "quantile-uniform": lambda: _QuantileTransformer(output_distribution="uniform", random_state=seed),
        "quantile-normal": lambda: _QuantileTransformer(output_distribution="normal", random_state=seed),
        "yeo-johnson": lambda: PowerTransformer(method="yeo-johnson"),
        "box-cox": lambda: PowerTransformer(method="box-cox"),
    }
    if scaling in scalers:
        steps.append(("scaler", scalers[scaling]()))
    if not steps:
        steps.append(("passthrough", "passthrough"))
    return Pipeline(steps)


def categorical_pipeline(
    imputation: str = "most_frequent",
    encoding: str = "onehot",
    fill_value: str = "missing",
    onehot_drop: str | None = "first",
    max_categories: int | None = None,
    seed: int | None = 42,
) -> Pipeline:
    """Pipeline para las predictoras categóricas: imputación y codificación.

    Parameters
    ----------
    imputation
        Cómo imputar los perdidos. Opciones en ``CATEGORICAL_IMPUTATIONS``.
    encoding
        Codificación de los factores. Opciones en ``ENCODINGS``.
    fill_value
        Categoría que se asigna con ``imputation="constant"``.
    onehot_drop
        Solo para one-hot. ``"first"`` (por defecto) quita la primera categoría de
        cada factor (codificación con categoría de referencia, evita la
        colinealidad en modelos lineales); ``"if_binary"`` la quita solo en
        factores de dos niveles; ``None`` deja todas.
    max_categories
        Solo para one-hot: número máximo de columnas por factor; las categorías
        menos frecuentes se agrupan en ``infrequent_sklearn``.
    seed
        Semilla para ``encoding="target"``.
    """
    imputation = _option(imputation, CATEGORICAL_IMPUTATIONS, "Imputación categórica")
    if encoding not in ENCODINGS:
        raise ValueError(f"Codificación {encoding!r} no válida. Opciones: {', '.join(ENCODINGS)}.")
    if onehot_drop not in (None, "first", "if_binary"):
        raise ValueError("onehot_drop debe ser 'first', 'if_binary' o None.")
    steps = [("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one"))]
    if imputation != "none":
        extra = {"fill_value": fill_value} if imputation == "constant" else {}
        steps.append(("imputer", SimpleImputer(strategy=imputation, **extra)))
    if encoding == "onehot":
        steps.append(("encoder", OneHotEncoder(
            handle_unknown="infrequent_if_exist" if max_categories else "ignore",
            drop=onehot_drop, max_categories=max_categories, sparse_output=False)))
    elif encoding == "ordinal":
        steps.append(("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-2)))
    else:
        steps.append(("encoder", _target_encoder(seed)))
    return Pipeline(steps)


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    numeric_imputation: str = "median",
    categorical_imputation: str = "most_frequent",
    normalize: bool = True,
    custom_steps: list[tuple[str, object]] | None = None,
    scaling: str | None = None,
    numeric_fill_value: float | None = None,
    categorical_fill_value: str = "missing",
    encoding: str = "onehot",
    onehot_drop: str | None = "first",
    max_categories: int | None = None,
    knn_neighbors: int = 5,
    missing_indicator: bool = False,
    seed: int | None = 42,
) -> Pipeline:
    """Pipeline sin ajustar con el preprocesado de las columnas indicadas.

    Aplica ``numeric_pipeline`` a las numéricas y ``categorical_pipeline`` a las
    categóricas dentro de un ``ColumnTransformer`` (paso ``"columns"``), que
    devuelve DataFrames con los nombres de columna originales.
    ``custom_steps`` engancha transformadores propios (ver ``ml4legos.contrib``)
    que se aplican después.

    Parameters
    ----------
    numeric_features
        Columnas numéricas.
    categorical_features
        Columnas categóricas (factores).
    numeric_imputation
        Imputación de las numéricas. Opciones en ``NUMERIC_IMPUTATIONS``.
    categorical_imputation
        Imputación de las categóricas. Opciones en ``CATEGORICAL_IMPUTATIONS``.
    normalize
        Atajo: si es False y no se indica ``scaling``, no se estandariza.
    custom_steps
        Pasos ``(nombre, transformador)`` que se añaden al final.
    scaling
        Método de estandarización (``SCALINGS``). Por defecto ``"standard"``.
    numeric_fill_value, categorical_fill_value, encoding, onehot_drop, max_categories, knn_neighbors, missing_indicator, seed
        Ver ``numeric_pipeline`` y ``categorical_pipeline``.
    """
    if scaling is None:
        scaling = "standard" if normalize else "none"
    transformers = []
    if numeric_features:
        transformers.append(("num", numeric_pipeline(
            numeric_imputation, scaling, numeric_fill_value, knn_neighbors, missing_indicator, seed),
            list(numeric_features)))
    if categorical_features:
        transformers.append(("cat", categorical_pipeline(
            categorical_imputation, encoding, categorical_fill_value, onehot_drop, max_categories, seed),
            list(categorical_features)))
    if not transformers:
        raise ValueError("No hay variables numéricas ni categóricas que preprocesar.")
    columns = ColumnTransformer(transformers, verbose_feature_names_out=False)
    columns.set_output(transform="pandas")  # DataFrames con nombres de columna
    steps: list[tuple[str, object]] = [("columns", columns)]
    steps.extend(custom_steps or [])
    return Pipeline(steps)


def make_preprocessor(
    X: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
    numeric_imputation: str = "median",
    categorical_imputation: str = "most_frequent",
    normalize: bool = True,
    custom_steps: list[tuple[str, object]] | None = None,
    **options,
) -> Pipeline:
    """Infiere los tipos de columna de ``X`` y devuelve el preprocesado sin ajustar.

    Atajo de ``infer_column_types`` + ``build_preprocessor`` (``options`` admite
    los mismos parámetros que ``build_preprocessor``, como ``scaling`` o
    ``encoding``). Las columnas de ``ignore_features`` se descartan. El resultado
    se pasa a ``cv_models`` o se pone delante de cualquier estimador en un
    ``Pipeline``::

        prep = make_preprocessor(X_train)
        board = compare_task_models(X_train, y_train, "classification", preprocessor=prep)

    Para obtener directamente los datos preprocesados usa ``preproces_df``.
    """
    numeric, categorical = infer_column_types(X, numeric_features, categorical_features, ignore_features)
    return build_preprocessor(
        numeric,
        categorical,
        numeric_imputation=numeric_imputation,
        categorical_imputation=categorical_imputation,
        normalize=normalize,
        custom_steps=custom_steps,
        **options,
    )


# --------------------------------------------------------------------------- preproces_df
class PreprocessResult(NamedTuple):
    """Resultado de ``preproces_df``. Se puede desempaquetar como una tupla::

        X_train, X_test, y_train, y_test, pipeline = preproces_df(train, test, "y")
    """

    X_train: pd.DataFrame
    X_test: pd.DataFrame | None
    y_train: pd.Series
    y_test: pd.Series | None
    pipeline: Pipeline


def preproces_df(
    train: pd.DataFrame,
    test: pd.DataFrame | None,
    target: str,
    numeric_imputation: str = "median",
    scaling: str = "standard",
    categorical_imputation: str = "most_frequent",
    encoding: str = "onehot",
    numeric_fill_value: float | None = None,
    categorical_fill_value: str = "missing",
    onehot_drop: str | None = "first",
    max_categories: int | None = None,
    knn_neighbors: int = 5,
    missing_indicator: bool = False,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
    seed: int | None = 42,
    verbose: bool = False,
) -> PreprocessResult:
    """Preprocesa entrenamiento y test en una sola llamada, sin fuga de información.

    Ajusta el preprocesado SOLO con ``train`` (medianas, medias, escalas,
    categorías...) y lo aplica a ``train`` y a ``test``. Adaptada de
    ``preprocesar_datos`` (preprocesar.py), que había que ejecutar dos veces.

    Los tipos se toman del DataFrame: numérico es predictora numérica;
    ``category``, ``object``, ``string`` y ``bool`` son factores (ver
    ``infer_column_types``). Asígnalos antes, por ejemplo
    ``df["x"] = df["x"].astype("category")``.

    Opciones para predictoras numéricas:

    | ``numeric_imputation`` | Imputa con |
    |---|---|
    | ``"median"`` (defecto) | la mediana |
    | ``"mean"`` | la media |
    | ``"most_frequent"`` | el valor más frecuente |
    | ``"constant"`` | ``numeric_fill_value`` (por defecto 0) |
    | ``"knn"`` | la media de los ``knn_neighbors`` casos más parecidos |
    | ``"iterative"`` | una regresión sobre las demás variables |
    | ``"none"`` | no imputa |

    | ``scaling`` | Resultado |
    |---|---|
    | ``"standard"`` (defecto) | media 0 y desviación típica 1 |
    | ``"minmax"`` | intervalo [0, 1] |
    | ``"maxabs"`` | intervalo [-1, 1] dividiendo por el máximo absoluto |
    | ``"robust"`` | (x - mediana) / rango intercuartílico |
    | ``"quantile-uniform"`` | distribución uniforme en [0, 1] |
    | ``"quantile-normal"`` | distribución normal |
    | ``"yeo-johnson"`` | transformación hacia la normalidad + media 0 y DT 1 |
    | ``"box-cox"`` | igual, solo para valores > 0 |
    | ``"none"`` | sin estandarizar |

    Opciones para predictoras categóricas:

    | ``categorical_imputation`` | Imputa con |
    |---|---|
    | ``"most_frequent"`` (defecto) | la categoría más frecuente |
    | ``"constant"`` | una categoría nueva, ``categorical_fill_value`` |
    | ``"none"`` | no imputa |

    | ``encoding`` | Codificación |
    |---|---|
    | ``"onehot"`` (defecto) | una columna 0/1 por categoría (sin la primera, ver ``onehot_drop``) |
    | ``"ordinal"`` | un entero por categoría |
    | ``"target"`` | media del objetivo en cada categoría |

    Parameters
    ----------
    train
        Conjunto de entrenamiento, con la columna objetivo (por ejemplo, de ``split_sample``).
    test
        Conjunto de test. Puede no tener la columna objetivo (datos nuevos para
        predecir), y entonces ``y_test`` es None. Con None solo se preprocesa ``train``.
    target
        Nombre de la columna objetivo. No se transforma.
    numeric_imputation
        Imputación de las predictoras numéricas (tabla anterior).
    scaling
        Estandarización de las predictoras numéricas (tabla anterior).
    categorical_imputation
        Imputación de las predictoras categóricas (tabla anterior).
    encoding
        Codificación de las predictoras categóricas (tabla anterior).
    numeric_fill_value
        Valor para ``numeric_imputation="constant"``.
    categorical_fill_value
        Categoría para ``categorical_imputation="constant"``.
    onehot_drop
        ``"first"`` (defecto) elimina la primera categoría de cada factor, que
        queda como referencia; ``"if_binary"`` solo en factores de dos niveles;
        None mantiene todas. Una categoría del test que no estaba en el
        entrenamiento se codifica con todo ceros.
    max_categories
        Máximo de columnas one-hot por factor; las categorías poco frecuentes se agrupan.
    knn_neighbors
        Vecinos para ``numeric_imputation="knn"``.
    missing_indicator
        Si es True, añade columnas ``missingindicator_<variable>`` (0/1) que
        marcan los valores imputados de las numéricas.
    numeric_features
        Fuerza estas columnas como numéricas.
    categorical_features
        Fuerza estas columnas como categóricas (por ejemplo, un 0/1 numérico).
    ignore_features
        Columnas que se descartan (identificadores, etc.).
    seed
        Semilla para los métodos con azar (iterative, quantile, target).
    verbose
        Si es True, imprime las columnas de cada tipo, los pasos aplicados y los tamaños.

    Returns
    -------
    PreprocessResult
        ``X_train, X_test, y_train, y_test, pipeline``. Los ``X`` son DataFrames
        con los índices originales; ``pipeline`` es el preprocesado ya ajustado
        con el entrenamiento, que se puede aplicar a datos nuevos con
        ``pipeline.transform(X_nuevo)`` o poner delante de un modelo.
    """
    if not isinstance(train, pd.DataFrame):
        raise TypeError("train debe ser un DataFrame de pandas.")
    if test is not None and not isinstance(test, pd.DataFrame):
        raise TypeError("test debe ser un DataFrame de pandas o None.")
    if target not in train.columns:
        raise KeyError(f"La columna objetivo '{target}' no está en train. Columnas: {list(train.columns)}.")
    if train[target].isna().any():
        raise ValueError(
            f"La columna objetivo '{target}' tiene valores perdidos en train. "
            "Elimínalos antes, por ejemplo con df.dropna(subset=[target])."
        )

    X_train = train.drop(columns=[target])
    y_train = train[target]
    if test is not None:
        X_test = test.drop(columns=[target]) if target in test.columns else test
        y_test = test[target] if target in test.columns else None
        missing_cols = [c for c in X_train.columns if c not in X_test.columns]
        if missing_cols:
            raise KeyError(f"Estas columnas de train no están en test: {missing_cols}.")
        X_test = X_test[X_train.columns]
    else:
        X_test = y_test = None

    numeric, categorical = infer_column_types(X_train, numeric_features, categorical_features, ignore_features)
    pipeline = build_preprocessor(
        numeric,
        categorical,
        numeric_imputation=numeric_imputation,
        categorical_imputation=categorical_imputation,
        scaling=scaling,
        numeric_fill_value=numeric_fill_value,
        categorical_fill_value=categorical_fill_value,
        encoding=encoding,
        onehot_drop=onehot_drop,
        max_categories=max_categories,
        knn_neighbors=knn_neighbors,
        missing_indicator=missing_indicator,
        seed=seed,
    )
    try:
        Xt_train = pipeline.fit_transform(X_train, y_train)  # AJUSTE solo con train
    except ValueError as exc:
        if scaling == "box-cox" and "strictly positive" in str(exc):
            raise ValueError(
                "Box-Cox solo admite valores estrictamente positivos. Usa scaling='yeo-johnson'."
            ) from exc
        raise
    Xt_test = pipeline.transform(X_test) if X_test is not None else None  # solo TRANSFORMA test

    if verbose:
        _print_summary(numeric, categorical, ignore_features, pipeline, Xt_train, Xt_test)
    return PreprocessResult(Xt_train, Xt_test, y_train, y_test, pipeline)


def _print_summary(numeric, categorical, ignored, pipeline, Xt_train, Xt_test) -> None:
    cols = pipeline.named_steps["columns"]
    print(f"Numéricas ({len(numeric)}): {', '.join(numeric) or '-'}")
    if "num" in cols.named_transformers_:
        steps = [type(s).__name__ for _, s in cols.named_transformers_["num"].steps]
        print(f"  pasos: {' -> '.join(steps)}")
    print(f"Categóricas ({len(categorical)}): {', '.join(categorical) or '-'}")
    if "cat" in cols.named_transformers_:
        steps = [type(s).__name__ for n, s in cols.named_transformers_["cat"].steps if n != "to_object"]
        print(f"  pasos: {' -> '.join(steps)}")
    if ignored:
        print(f"Descartadas: {', '.join(ignored)}")
    print(f"Entrenamiento: {Xt_train.shape[0]} filas x {Xt_train.shape[1]} columnas")
    if Xt_test is not None:
        print(f"Test:          {Xt_test.shape[0]} filas x {Xt_test.shape[1]} columnas")
