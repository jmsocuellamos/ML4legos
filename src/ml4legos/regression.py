"""Catalogue of regression models and metrics.

Used by ``compare_models`` and ``cv_models`` when the response is continuous
numeric (or when ``task="regression"`` is given). All models use their
default hyperparameters.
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
    BaggingRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, RANSACRegressor, Ridge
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
    """Add a model to the regression catalogue.

    Parameters
    ----------
    id : str
        Short identifier used in ``models=``.
    name : str
        Name shown in the table and in the plot.
    factory : callable
        Function ``factory(seed)`` that returns the untrained estimator.
    family : str
        Model family (informative).
    note : str
        Remark shown in ``list_regression_models``.
    overwrite : bool
        Replace an existing model with the same ``id``.
    """
    if id in _REG_MODELS and not overwrite:
        raise ValueError(f"Model '{id}' already exists. Use overwrite=True to replace it.")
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
    """Add a regression metric.

    Parameters
    ----------
    name : str
        Column name in the results table.
    func : callable
        Function ``func(y_true, y_pred) -> float``.
    greater_is_better : bool
        Whether higher values mean a better model (false for error metrics).
    description : str
        Text shown in ``list_regression_metrics``.
    aliases : tuple of str
        Other names the metric can be requested by.
    bounds : tuple or None
        Possible range (``None`` at one end if unbounded); confidence
        intervals are clipped to that range.
    overwrite : bool
        Replace an existing metric with the same name.
    """
    if name in _REG_METRICS and not overwrite:
        raise ValueError(f"Metric '{name}' already exists. Use overwrite=True to replace it.")
    _REG_METRICS[name] = BinaryMetricSpec(name, func, "pred", greater_is_better, description, bounds)
    for alias in (name, *aliases):
        _REG_ALIASES[_key(alias)] = name


def _register_defaults() -> None:
    reg = register_regression_model
    reg("lr", "Linear Regression", lambda s: LinearRegression(), "Linear")
    reg("ridge", "Ridge", lambda s: Ridge(random_state=s), "Linear (penalized)")
    reg("lasso", "Lasso", lambda s: Lasso(random_state=s), "Linear (penalized)")
    reg("enet", "Elastic-Net", lambda s: ElasticNet(random_state=s), "Linear (penalized)")
    reg("ransac", "RANSAC", lambda s: RANSACRegressor(random_state=s), "Linear (robust)")
    reg("knn", "K Neighbors", lambda s: KNeighborsRegressor(), "Neighbors")
    reg("svr_linear", "SVR (linear)", lambda s: LinearSVR(random_state=s), "SVM")
    reg("svr_rbf", "SVR (RBF kernel)", lambda s: SVR(), "SVM",
        note="slow with many cases (more than about 10,000)")
    reg("dt", "Decision Tree", lambda s: DecisionTreeRegressor(random_state=s), "Tree")
    reg("bag", "Bagging (trees)", lambda s: BaggingRegressor(n_estimators=100, random_state=s),
        "Ensemble (bagging)")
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


def _smape(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    den = np.abs(y) + np.abs(p)
    ratio = np.divide(2 * np.abs(y - p), den, out=np.zeros_like(den), where=den > 0)
    return float(np.mean(ratio))


def _adjusted_r2(y, p, n_features):
    n = len(y)
    r2 = skm.r2_score(y, p)
    if n - n_features - 1 <= 0:
        return np.nan
    return float(1 - (1 - r2) * (n - 1) / (n - n_features - 1))


_NEEDS_P = {"Adjusted R2"}
"""Métricas que necesitan además el número de predictoras que usa el modelo."""


def _register_default_metrics() -> None:
    reg = register_regression_metric
    reg("MAE", skm.mean_absolute_error, description="Mean absolute error",
        aliases=("mean_absolute_error", "neg_mean_absolute_error"))
    reg("MSE", skm.mean_squared_error, description="Mean squared error",
        aliases=("mean_squared_error", "neg_mean_squared_error"))
    reg("RMSE", lambda y, p: float(np.sqrt(skm.mean_squared_error(y, p))),
        description="Root mean squared error (in the units of y)",
        aliases=("root_mean_squared_error", "neg_root_mean_squared_error"))
    reg("MAPE", skm.mean_absolute_percentage_error,
        description="Mean absolute error relative to y (0.1 = 10 %)",
        aliases=("mean_absolute_percentage_error",))
    reg("SMAPE", _smape,
        description="Symmetric absolute percentage error: mean of 2|y - ŷ| / (|y| + |ŷ|), from 0 to 2 (0.1 = 10 %)",
        aliases=("symmetric_mean_absolute_percentage_error", "smape"), bounds=(0.0, 2.0))
    reg("R2", skm.r2_score, greater_is_better=True,
        description="Coefficient of determination (1 = perfect fit)", aliases=("r2_score", "r^2"),
        bounds=(None, 1.0))
    reg("Adjusted R2", _adjusted_r2, greater_is_better=True,
        description="R2 adjusted for the number of predictors p: 1 - (1 - R2)(n - 1)/(n - p - 1)",
        aliases=("adjusted_r2", "r2_adjusted", "adj_r2", "r2_ajustado"), bounds=(None, 1.0))


def list_regression_models() -> pd.DataFrame:
    """Table of the models available for regression.

    Returns
    -------
    pandas.DataFrame
        One row per model (index ``ID``) with its name, family, the estimator
        used and remarks.
    """
    rows = [{"ID": m.id, "Model": m.name, "Family": m.family,
             "Estimator": type(m.factory(0)).__name__, "Note": m.note} for m in _REG_MODELS.values()]
    for mid, pkg in _OPTIONAL.items():
        if mid not in _REG_MODELS:
            rows.append({"ID": mid, "Model": pkg, "Family": "Boosting", "Estimator": "-",
                         "Note": 'not installed: pip install "ml4legos[boosting]"'})
    return pd.DataFrame(rows).set_index("ID")


def list_regression_metrics() -> pd.DataFrame:
    """Table of the metrics available for regression.

    Returns
    -------
    pandas.DataFrame
        One row per metric with its description, whether higher is better and its range.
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
            f"Unknown metric: {name!r}. Available: {list(_REG_METRICS)} (see list_regression_metrics())."
        )
    return _REG_ALIASES[key]


def _n_features(model, X) -> int:
    """Number of predictors received by the final estimator (after preprocessing)."""
    est = model[-1] if hasattr(model, "steps") else model
    return int(getattr(est, "n_features_in_", np.shape(X)[1]))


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
                if name in _NEEDS_P:
                    row[name] = float(_REG_METRICS[name].func(y, pred, _n_features(model, X)))
                    continue
                row[name] = float(_REG_METRICS[name].func(y, pred))
            except ValueError:
                row[name] = np.nan
    return row


_register_defaults()
_register_default_metrics()
