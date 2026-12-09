"""Catálogo de modelos y métricas de regresión.

Lo usan ``compare_models`` y ``cv_models`` cuando la respuesta es numérica
continua (o cuando se indica ``task="regression"``). Todos los modelos usan
sus hiperparámetros por defecto.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ARDRegression,
    BayesianRidge,
    ElasticNet,
    GammaRegressor,
    HuberRegressor,
    Lars,
    Lasso,
    LassoLars,
    LinearRegression,
    OrthogonalMatchingPursuit,
    PoissonRegressor,
    QuantileRegressor,
    RANSACRegressor,
    Ridge,
    TheilSenRegressor,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR, LinearSVR
from sklearn.tree import DecisionTreeRegressor

from .binary import BinaryMetricSpec, _key

__all__ = [
    "list_regression_metrics",
    "list_regression_models",
    "register_regression_metric",
    "register_regression_model",
]


@dataclass
class RegressionModelSpec:
    id: str
    name: str
    family: str
    factory: Callable[[int | None], BaseEstimator]
    note: str = ""


_REG_MODELS: dict[str, RegressionModelSpec] = {}
_REG_METRICS: dict[str, BinaryMetricSpec] = {}
_REG_ALIASES: dict[str, str] = {}
_OPTIONAL = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}


def register_regression_model(
    id: str,
    name: str,
    factory: Callable[[int | None], BaseEstimator],
    family: str = "Other",
    note: str = "",
    overwrite: bool = False,
) -> None:
    """Añade un modelo al catálogo de regresión.

    Parameters
    ----------
    id : str
        Identificador corto que se usa en ``models=``.
    name : str
        Nombre que aparece en la tabla y en el gráfico.
    factory : callable
        Función ``factory(seed)`` que devuelve el estimador sin entrenar.
    family : str
        Familia del modelo (informativa).
    note : str
        Observación que aparece en ``list_regression_models``.
    overwrite : bool
        Reemplazar un modelo que ya exista con el mismo ``id``.
    """
    if id in _REG_MODELS and not overwrite:
        raise ValueError(f"Ya existe el modelo '{id}'. Usa overwrite=True para reemplazarlo.")
    _REG_MODELS[id] = RegressionModelSpec(id, name, family, factory, note)


def register_regression_metric(
    name: str,
    func: Callable,
    greater_is_better: bool = False,
    description: str = "",
    aliases: tuple[str, ...] = (),
    bounds: tuple | None = (0.0, None),
    overwrite: bool = False,
) -> None:
    """Añade una métrica de regresión.

    Parameters
    ----------
    name : str
        Nombre de la columna en la tabla de resultados.
    func : callable
        Función ``func(y_true, y_pred) -> float``.
    greater_is_better : bool
        Si valores más altos indican un modelo mejor (falso en las métricas de error).
    description : str
        Texto que aparece en ``list_regression_metrics``.
    aliases : tuple of str
        Otros nombres con los que se puede pedir la métrica.
    bounds : tuple or None
        Rango posible (``None`` en un extremo si no está acotado); los
        intervalos de confianza se recortan a ese rango.
    overwrite : bool
        Reemplazar una métrica que ya exista con el mismo nombre.
    """
    if name in _REG_METRICS and not overwrite:
        raise ValueError(f"Ya existe la métrica '{name}'. Usa overwrite=True para reemplazarla.")
    _REG_METRICS[name] = BinaryMetricSpec(name, func, "pred", greater_is_better, description, bounds)
    for alias in (name, *aliases):
        _REG_ALIASES[_key(alias)] = name


def _register_defaults() -> None:
    reg = register_regression_model
    reg("lr", "Linear Regression", lambda s: LinearRegression(), "Linear")
    reg("ridge", "Ridge", lambda s: Ridge(random_state=s), "Linear (penalized)")
    reg("lasso", "Lasso", lambda s: Lasso(random_state=s), "Linear (penalized)")
    reg("enet", "Elastic-Net", lambda s: ElasticNet(random_state=s), "Linear (penalized)")
    reg("lars", "Least Angle Regression", lambda s: Lars(random_state=s), "Linear (penalized)")
    reg("llars", "Lasso Least Angle Regression", lambda s: LassoLars(random_state=s), "Linear (penalized)")
    reg("omp", "Orthogonal Matching Pursuit", lambda s: OrthogonalMatchingPursuit(), "Linear (penalized)")
    reg("br", "Bayesian Ridge", lambda s: BayesianRidge(), "Linear (Bayesian)")
    reg("ard", "Automatic Relevance Determination", lambda s: ARDRegression(), "Linear (Bayesian)")
    reg("huber", "Huber Regressor", lambda s: HuberRegressor(), "Linear (robust)")
    reg("ransac", "RANSAC", lambda s: RANSACRegressor(random_state=s), "Linear (robust)")
    reg("theilsen", "Theil-Sen", lambda s: TheilSenRegressor(random_state=s), "Linear (robust)")
    reg("quantile", "Quantile Regression (median)", lambda s: QuantileRegressor(), "Linear (robust)")
    reg("poisson", "Poisson GLM", lambda s: PoissonRegressor(), "Linear (GLM)",
        note="solo con y >= 0")
    reg("gamma", "Gamma GLM", lambda s: GammaRegressor(), "Linear (GLM)", note="solo con y > 0")
    reg("knn", "K Neighbors", lambda s: KNeighborsRegressor(), "Neighbors")
    reg("svr_linear", "SVR (linear)", lambda s: LinearSVR(random_state=s), "SVM")
    reg("svr_rbf", "SVR (RBF kernel)", lambda s: SVR(), "SVM",
        note="lento con muchos casos (más de unos 10 000)")
    reg("dt", "Decision Tree", lambda s: DecisionTreeRegressor(random_state=s), "Tree")
    reg("rf", "Random Forest", lambda s: RandomForestRegressor(random_state=s), "Ensemble (bagging)")
    reg("et", "Extra Trees", lambda s: ExtraTreesRegressor(random_state=s), "Ensemble (bagging)")
    reg("ada", "AdaBoost", lambda s: AdaBoostRegressor(random_state=s), "Boosting")
    reg("gbr", "Gradient Boosting", lambda s: GradientBoostingRegressor(random_state=s), "Boosting")
    reg("hgb", "Histogram Gradient Boosting",
        lambda s: HistGradientBoostingRegressor(random_state=s), "Boosting")
    try:
        from xgboost import XGBRegressor

        reg("xgboost", "XGBoost", lambda s: XGBRegressor(random_state=s, verbosity=0, n_jobs=1), "Boosting")
    except ImportError:
        pass
    try:
        from lightgbm import LGBMRegressor

        reg("lightgbm", "LightGBM", lambda s: LGBMRegressor(random_state=s, verbose=-1, n_jobs=1), "Boosting")
    except ImportError:
        pass
    try:
        from catboost import CatBoostRegressor

        reg("catboost", "CatBoost",
            lambda s: CatBoostRegressor(random_seed=s, verbose=0, allow_writing_files=False,
                                        thread_count=1), "Boosting")
    except ImportError:
        pass


def _rmsle(y, p):
    if np.min(y) < 0 or np.min(p) < 0:
        return np.nan  # no definido con valores negativos
    return float(np.sqrt(skm.mean_squared_log_error(y, p)))


def _register_default_metrics() -> None:
    reg = register_regression_metric
    reg("MAE", skm.mean_absolute_error, description="Error absoluto medio",
        aliases=("mean_absolute_error", "neg_mean_absolute_error"))
    reg("MSE", skm.mean_squared_error, description="Error cuadrático medio",
        aliases=("mean_squared_error", "neg_mean_squared_error"))
    reg("RMSE", lambda y, p: float(np.sqrt(skm.mean_squared_error(y, p))),
        description="Raíz del error cuadrático medio (en las unidades de y)",
        aliases=("root_mean_squared_error", "neg_root_mean_squared_error"))
    reg("RMSLE", _rmsle, description="Raíz del error cuadrático medio de log(1 + y); NaN si hay negativos",
        aliases=("root_mean_squared_log_error",))
    reg("MAPE", skm.mean_absolute_percentage_error,
        description="Error absoluto medio relativo a y (0.1 = 10 %)",
        aliases=("mean_absolute_percentage_error",))
    reg("MedAE", skm.median_absolute_error, description="Mediana del error absoluto",
        aliases=("median_absolute_error",))
    reg("Max Error", skm.max_error, description="Mayor error absoluto", aliases=("max_error",))
    reg("R2", skm.r2_score, greater_is_better=True,
        description="Coeficiente de determinación (1 = ajuste perfecto)", aliases=("r2_score", "r^2"),
        bounds=(None, 1.0))
    reg("Explained Variance", skm.explained_variance_score, greater_is_better=True,
        description="Proporción de varianza explicada", aliases=("explained_variance",),
        bounds=(None, 1.0))


def list_regression_models() -> pd.DataFrame:
    """Tabla con los modelos disponibles para regresión.

    Returns
    -------
    pandas.DataFrame
        Una fila por modelo (índice ``ID``) con su nombre, familia, el estimador
        que se usa y observaciones.
    """
    rows = [{"ID": m.id, "Model": m.name, "Family": m.family,
             "Estimator": type(m.factory(0)).__name__, "Note": m.note} for m in _REG_MODELS.values()]
    for mid, pkg in _OPTIONAL.items():
        if mid not in _REG_MODELS:
            rows.append({"ID": mid, "Model": pkg, "Family": "Boosting", "Estimator": "-",
                         "Note": 'no instalado: pip install "ml4legos[boosting]"'})
    return pd.DataFrame(rows).set_index("ID")


def list_regression_metrics() -> pd.DataFrame:
    """Tabla con las métricas disponibles para regresión.

    Returns
    -------
    pandas.DataFrame
        Una fila por métrica con su descripción, si mayor es mejor y su rango.
    """
    def rng(b):
        if b is None:
            return "unbounded"
        lo = "-inf" if b[0] is None else format(b[0], "g")
        hi = "inf" if b[1] is None else format(b[1], "g")
        return f"[{lo}, {hi}]"

    return pd.DataFrame([
        {"Metric": m.name, "Description": m.description, "Greater is better": m.greater_is_better,
         "Range": rng(m.bounds)} for m in _REG_METRICS.values()
    ]).set_index("Metric")


def resolve_metric(name: str) -> str:
    key = _key(name)
    if key not in _REG_ALIASES:
        raise ValueError(
            f"Métrica desconocida: {name!r}. Disponibles: {list(_REG_METRICS)} (ver list_regression_metrics())."
        )
    return _REG_ALIASES[key]


def score(model, X, y, metrics) -> dict:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = np.asarray(model.predict(X), dtype=float).ravel()
    row = {}
    for name in metrics:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                row[name] = float(_REG_METRICS[name].func(y, pred))
            except ValueError:
                row[name] = np.nan
    return row


_register_defaults()
_register_default_metrics()
