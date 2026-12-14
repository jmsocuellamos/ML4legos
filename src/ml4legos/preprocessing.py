"""Data preprocessing as a scikit-learn Pipeline.

The preprocessing is FITTED on the training set only and then APPLIED to the
test set, so there is no information leakage. There are two ways to use it:

- ``preproces_df(train, test, target)``: does everything in one call and returns
  the already preprocessed sets, split into ``X`` and ``y``, and the fitted
  pipeline.
- ``make_preprocessor(X)`` / ``build_preprocessor(...)``: return the UNFITTED
  pipeline, to be placed in front of a model (for example in ``cv_models``), so
  that it is fitted within each fold.

Available options (see the constants ``NUMERIC_IMPUTATIONS``, ``SCALINGS``,
``CATEGORICAL_IMPUTATIONS`` and ``ENCODINGS``).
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
    "mean": "Mean of the variable (SimpleImputer).",
    "median": "Median of the variable (SimpleImputer). Robust to outliers.",
    "most_frequent": "Most frequent value (SimpleImputer). Alias: 'mode'.",
    "constant": "Fixed value given in numeric_fill_value (default 0) (SimpleImputer).",
    "knn": "Mean of the k most similar cases (KNNImputer, k = knn_neighbors).",
    "iterative": "Regression of each variable on the others, in rounds (IterativeImputer).",
    "none": "No imputation (missing values are kept).",
}

SCALINGS = {
    "standard": "Mean 0 and standard deviation 1 (StandardScaler).",
    "minmax": "Rescales to the interval [0, 1] (MinMaxScaler).",
    "maxabs": "Divides by the maximum absolute value: interval [-1, 1] (MaxAbsScaler).",
    "robust": "Subtracts the median and divides by the interquartile range (RobustScaler).",
    "quantile-uniform": "Maps to a uniform distribution on [0, 1] using quantiles (QuantileTransformer).",
    "quantile-normal": "Maps to a normal distribution using quantiles (QuantileTransformer).",
    "yeo-johnson": "Yeo-Johnson power transformation towards normality + mean 0 and SD 1 (PowerTransformer).",
    "box-cox": "Box-Cox power transformation + mean 0 and SD 1; only values > 0 (PowerTransformer).",
    "none": "No scaling.",
}

CATEGORICAL_IMPUTATIONS = {
    "most_frequent": "Most frequent category (SimpleImputer). Alias: 'mode'.",
    "constant": "New category with the value of categorical_fill_value, default 'missing' (SimpleImputer).",
    "none": "No imputation (one-hot encoding treats missing as one more category).",
}

ENCODINGS = {
    "onehot": "One 0/1 column per category (OneHotEncoder).",
    "ordinal": "One integer per category, in alphabetical order or that of the category dtype (OrdinalEncoder).",
    "target": "Mean of the target in each category, with internal cross-validation (TargetEncoder).",
}

_ALIASES = {"mode": "most_frequent", None: "none", False: "none"}


def _option(value, options: dict, what: str) -> str:
    value = _ALIASES.get(value, value)
    if value not in options:
        raise ValueError(f"Invalid {what} {value!r}. Options: {', '.join(options)}.")
    return value


def _target_encoder(seed):
    """Reproducible TargetEncoder in scikit-learn 1.7 to 1.9+ (1.9 changes how randomness is fixed)."""
    import inspect

    from sklearn.model_selection import KFold

    if inspect.signature(TargetEncoder).parameters["random_state"].default == "deprecated":
        return TargetEncoder(cv=KFold(5, shuffle=True, random_state=seed))
    return TargetEncoder(random_state=seed)


class _QuantileTransformer(QuantileTransformer):
    """QuantileTransformer that uses at most as many quantiles as cases (avoids the warning)."""

    def fit(self, X, y=None):
        self.n_quantiles = min(self.n_quantiles, len(X))
        return super().fit(X, y)


def _to_object(X):
    """Convert to text/object (booleans are treated as categories)."""
    return X.astype(object).where(pd.notna(X), np.nan) if isinstance(X, pd.DataFrame) else X.astype(object)


# --------------------------------------------------------------------------- tipos
def infer_column_types(
    X: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    ignore_features: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split columns into numeric and categorical.

    The given lists take priority; the rest is deduced from the dtype: numeric
    (except boolean) is numeric; ``category``, ``object``, ``string`` and ``bool``
    are categorical. The ``ignore_features`` columns are dropped.
    """
    given = list(numeric_features or []) + list(categorical_features or []) + list(ignore_features or [])
    unknown = [c for c in given if c not in X.columns]
    if unknown:
        raise KeyError(f"These columns are not in the data: {unknown}.")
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
    """Pipeline for numeric predictors: imputation and standardisation.

    Parameters
    ----------
    imputation
        How to impute missing values. Options in ``NUMERIC_IMPUTATIONS``.
    scaling
        Standardisation method. Options in ``SCALINGS``.
    fill_value
        Value for ``imputation="constant"`` (0 by default).
    knn_neighbors
        Neighbours for ``imputation="knn"``.
    missing_indicator
        If True, adds a 0/1 column for each variable with missing values in
        training, indicating which values were imputed.
    seed
        Seed for the random methods (iterative, quantile).
    """
    imputation = _option(imputation, NUMERIC_IMPUTATIONS, "numeric imputation")
    scaling = _option(scaling, SCALINGS, "scaling")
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
    """Pipeline for categorical predictors: imputation and encoding.

    Parameters
    ----------
    imputation
        How to impute missing values. Options in ``CATEGORICAL_IMPUTATIONS``.
    encoding
        Encoding of the factors. Options in ``ENCODINGS``.
    fill_value
        Category assigned with ``imputation="constant"``.
    onehot_drop
        One-hot only. ``"first"`` (default) drops the first category of each
        factor (reference-category coding, avoids collinearity in linear
        models); ``"if_binary"`` drops it only in two-level factors; ``None``
        keeps them all.
    max_categories
        One-hot only: maximum number of columns per factor; the least frequent
        categories are grouped into ``infrequent_sklearn``.
    seed
        Seed for ``encoding="target"``.
    """
    imputation = _option(imputation, CATEGORICAL_IMPUTATIONS, "categorical imputation")
    if encoding not in ENCODINGS:
        raise ValueError(f"Invalid encoding {encoding!r}. Options: {', '.join(ENCODINGS)}.")
    if onehot_drop not in (None, "first", "if_binary"):
        raise ValueError("onehot_drop must be 'first', 'if_binary' or None.")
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
    """Unfitted pipeline with the preprocessing of the given columns.

    Applies ``numeric_pipeline`` to the numeric columns and ``categorical_pipeline``
    to the categorical ones inside a ``ColumnTransformer`` (step ``"columns"``),
    which returns DataFrames with the original column names. ``custom_steps``
    attaches custom transformers (see ``ml4legos.contrib``) applied afterwards.

    Parameters
    ----------
    numeric_features
        Numeric columns.
    categorical_features
        Categorical columns (factors).
    numeric_imputation
        Imputation of numeric columns. Options in ``NUMERIC_IMPUTATIONS``.
    categorical_imputation
        Imputation of categorical columns. Options in ``CATEGORICAL_IMPUTATIONS``.
    normalize
        Shortcut: if False and ``scaling`` is not given, no standardisation.
    custom_steps
        ``(name, transformer)`` steps added at the end.
    scaling
        Standardisation method (``SCALINGS``). ``"standard"`` by default.
    numeric_fill_value, categorical_fill_value, encoding, onehot_drop, max_categories, knn_neighbors, missing_indicator, seed
        See ``numeric_pipeline`` and ``categorical_pipeline``.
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
        raise ValueError("There are no numeric or categorical variables to preprocess.")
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
    """Infer the column types of ``X`` and return the unfitted preprocessing.

    Shortcut for ``infer_column_types`` + ``build_preprocessor`` (``options``
    accepts the same parameters as ``build_preprocessor``, such as ``scaling`` or
    ``encoding``). The ``ignore_features`` columns are dropped. The result is
    passed to ``cv_models`` or placed in front of any estimator in a
    ``Pipeline``::

        prep = make_preprocessor(X_train)
        board = compare_task_models(X_train, y_train, "classification", preprocessor=prep)

    To get the preprocessed data directly, use ``preproces_df``.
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
    """Result of ``preproces_df``. It can be unpacked as a tuple::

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
    """Preprocess training and test in a single call, without information leakage.

    Fits the preprocessing ONLY on ``train`` (medians, means, scales,
    categories...) and applies it to ``train`` and ``test``. Adapted from
    ``preprocesar_datos`` (preprocesar.py), which had to be run twice.

    Types are taken from the DataFrame: numeric is a numeric predictor;
    ``category``, ``object``, ``string`` and ``bool`` are factors (see
    ``infer_column_types``). Set them beforehand, for example
    ``df["x"] = df["x"].astype("category")``.

    Options for numeric predictors:

    | ``numeric_imputation`` | Imputes with |
    |---|---|
    | ``"median"`` (default) | the median |
    | ``"mean"`` | the mean |
    | ``"most_frequent"`` | the most frequent value |
    | ``"constant"`` | ``numeric_fill_value`` (0 by default) |
    | ``"knn"`` | the mean of the ``knn_neighbors`` most similar cases |
    | ``"iterative"`` | a regression on the other variables |
    | ``"none"`` | no imputation |

    | ``scaling`` | Result |
    |---|---|
    | ``"standard"`` (default) | mean 0 and standard deviation 1 |
    | ``"minmax"`` | interval [0, 1] |
    | ``"maxabs"`` | interval [-1, 1] dividing by the maximum absolute value |
    | ``"robust"`` | (x - median) / interquartile range |
    | ``"quantile-uniform"`` | uniform distribution on [0, 1] |
    | ``"quantile-normal"`` | normal distribution |
    | ``"yeo-johnson"`` | transformation towards normality + mean 0 and SD 1 |
    | ``"box-cox"`` | the same, only for values > 0 |
    | ``"none"`` | no standardisation |

    Options for categorical predictors:

    | ``categorical_imputation`` | Imputes with |
    |---|---|
    | ``"most_frequent"`` (default) | the most frequent category |
    | ``"constant"`` | a new category, ``categorical_fill_value`` |
    | ``"none"`` | no imputation |

    | ``encoding`` | Encoding |
    |---|---|
    | ``"onehot"`` (default) | one 0/1 column per category (without the first one, see ``onehot_drop``) |
    | ``"ordinal"`` | one integer per category |
    | ``"target"`` | mean of the target in each category |

    Parameters
    ----------
    train
        Training set, with the target column (for example, from ``split_sample``).
    test
        Test set. It may lack the target column (new data to predict), in which
        case ``y_test`` is None. With None only ``train`` is preprocessed.
    target
        Name of the target column. It is not transformed.
    numeric_imputation
        Imputation of the numeric predictors (table above).
    scaling
        Standardisation of the numeric predictors (table above).
    categorical_imputation
        Imputation of the categorical predictors (table above).
    encoding
        Encoding of the categorical predictors (table above).
    numeric_fill_value
        Value for ``numeric_imputation="constant"``.
    categorical_fill_value
        Category for ``categorical_imputation="constant"``.
    onehot_drop
        ``"first"`` (default) drops the first category of each factor, which
        becomes the reference; ``"if_binary"`` only in two-level factors; None
        keeps them all. A test category that was not in training is encoded as
        all zeros.
    max_categories
        Maximum number of one-hot columns per factor; infrequent categories are grouped.
    knn_neighbors
        Neighbours for ``numeric_imputation="knn"``.
    missing_indicator
        If True, adds ``missingindicator_<variable>`` (0/1) columns marking the
        imputed values of the numeric predictors.
    numeric_features
        Force these columns to be numeric.
    categorical_features
        Force these columns to be categorical (for example, a numeric 0/1).
    ignore_features
        Columns that are dropped (identifiers, etc.).
    seed
        Seed for the random methods (iterative, quantile, target).
    verbose
        If True, prints the columns of each type, the steps applied and the sizes.

    Returns
    -------
    PreprocessResult
        ``X_train, X_test, y_train, y_test, pipeline``. The ``X`` are DataFrames
        with the original indices; ``pipeline`` is the preprocessing already
        fitted on training, which can be applied to new data with
        ``pipeline.transform(X_new)`` or placed in front of a model.
    """
    if not isinstance(train, pd.DataFrame):
        raise TypeError("train must be a pandas DataFrame.")
    if test is not None and not isinstance(test, pd.DataFrame):
        raise TypeError("test must be a pandas DataFrame or None.")
    if target not in train.columns:
        raise KeyError(f"The target column '{target}' is not in train. Columns: {list(train.columns)}.")
    if train[target].isna().any():
        raise ValueError(
            f"The target column '{target}' has missing values in train. "
            "Remove them first, for example with df.dropna(subset=[target])."
        )

    X_train = train.drop(columns=[target])
    y_train = train[target]
    if test is not None:
        X_test = test.drop(columns=[target]) if target in test.columns else test
        y_test = test[target] if target in test.columns else None
        missing_cols = [c for c in X_train.columns if c not in X_test.columns]
        if missing_cols:
            raise KeyError(f"These train columns are not in test: {missing_cols}.")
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
                "Box-Cox only accepts strictly positive values. Use scaling='yeo-johnson'."
            ) from exc
        raise
    Xt_test = pipeline.transform(X_test) if X_test is not None else None  # solo TRANSFORMA test

    if verbose:
        _print_summary(numeric, categorical, ignore_features, pipeline, Xt_train, Xt_test)
    return PreprocessResult(Xt_train, Xt_test, y_train, y_test, pipeline)


def _print_summary(numeric, categorical, ignored, pipeline, Xt_train, Xt_test) -> None:
    cols = pipeline.named_steps["columns"]
    print(f"Numeric ({len(numeric)}): {', '.join(numeric) or '-'}")
    if "num" in cols.named_transformers_:
        steps = [type(s).__name__ for _, s in cols.named_transformers_["num"].steps]
        print(f"  steps: {' -> '.join(steps)}")
    print(f"Categorical ({len(categorical)}): {', '.join(categorical) or '-'}")
    if "cat" in cols.named_transformers_:
        steps = [type(s).__name__ for n, s in cols.named_transformers_["cat"].steps if n != "to_object"]
        print(f"  steps: {' -> '.join(steps)}")
    if ignored:
        print(f"Ignored: {', '.join(ignored)}")
    print(f"Train: {Xt_train.shape[0]} rows x {Xt_train.shape[1]} columns")
    if Xt_test is not None:
        print(f"Test:  {Xt_test.shape[0]} rows x {Xt_test.shape[1]} columns")
