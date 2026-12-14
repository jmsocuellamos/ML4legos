"""Catalogue of models available for each task.

Each model is stored with a short identifier (as in PyCaret: "lr", "rf"...)
and a factory that creates a new estimator from the seed. In this way each
cross-validation fold starts from a clean estimator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

TASKS = ("classification", "regression", "clustering", "dimensionality_reduction", "timeseries")
"""Tareas con catálogo de modelos. Los modelos de clustering, reducción de la
dimensión y series temporales se registran en sus propios módulos."""


@dataclass
class ModelSpec:
    id: str
    name: str
    factory: Callable[..., BaseEstimator]
    task: str


_CATALOG: dict[str, dict[str, ModelSpec]] = {t: {} for t in TASKS}


def _check_task(task: str) -> None:
    if task not in TASKS:
        raise ValueError(
            f"Task {task!r} does not exist. Use one of: {', '.join(TASKS)}."
        )


def register_model(
    id: str,
    name: str,
    factory: Callable[..., BaseEstimator],
    task: str,
    overwrite: bool = False,
) -> None:
    """Add a model to the catalogue.

    ``factory`` returns an untrained scikit-learn estimator. Its
    arguments depend on the task:

    * classification, regression, timeseries: ``factory(seed)``
    * clustering: ``factory(seed, n_clusters)``
    * dimensionality_reduction: ``factory(seed, n_components)``

    Example::

        register_model("mine", "My model", lambda seed: MyEstimator(), "regression")
    """
    _check_task(task)
    if id in _CATALOG[task] and not overwrite:
        raise ValueError(
            f"A model '{id}' already exists for {task}. Use overwrite=True to replace it."
        )
    _CATALOG[task][id] = ModelSpec(id, name, factory, task)


def get_models(task: str) -> dict[str, ModelSpec]:
    _check_task(task)
    return dict(_CATALOG[task])


def list_models(task: str) -> pd.DataFrame:
    """DataFrame with the models registered for the task."""
    return pd.DataFrame(
        [{"ID": m.id, "Model": m.name} for m in get_models(task).values()]
    ).set_index("ID")


# --- Modelos incluidos de serie -------------------------------------------------

_c = "classification"
register_model("lr", "Logistic Regression", lambda s: LogisticRegression(max_iter=1000, random_state=s), _c)
register_model("knn", "K Neighbors", lambda s: KNeighborsClassifier(), _c)
register_model("dt", "Decision Tree", lambda s: DecisionTreeClassifier(random_state=s), _c)
register_model("rf", "Random Forest", lambda s: RandomForestClassifier(random_state=s, n_jobs=-1), _c)
register_model("gbc", "Gradient Boosting", lambda s: GradientBoostingClassifier(random_state=s), _c)

_r = "regression"
register_model("lr", "Linear Regression", lambda s: LinearRegression(), _r)
register_model("ridge", "Ridge", lambda s: Ridge(random_state=s), _r)
register_model("knn", "K Neighbors", lambda s: KNeighborsRegressor(), _r)
register_model("dt", "Decision Tree", lambda s: DecisionTreeRegressor(random_state=s), _r)
register_model("rf", "Random Forest", lambda s: RandomForestRegressor(random_state=s, n_jobs=-1), _r)
register_model("gbr", "Gradient Boosting", lambda s: GradientBoostingRegressor(random_state=s), _r)


def _register_optional() -> None:
    """XGBoost and LightGBM are registered only if installed ('boosting' extra)."""
    try:
        from xgboost import XGBClassifier, XGBRegressor

        register_model("xgboost", "XGBoost", lambda s: XGBClassifier(random_state=s, verbosity=0), _c)
        register_model("xgboost", "XGBoost", lambda s: XGBRegressor(random_state=s, verbosity=0), _r)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        register_model("lightgbm", "LightGBM", lambda s: LGBMClassifier(random_state=s, verbose=-1), _c)
        register_model("lightgbm", "LightGBM", lambda s: LGBMRegressor(random_state=s, verbose=-1), _r)
    except ImportError:
        pass


_register_optional()
