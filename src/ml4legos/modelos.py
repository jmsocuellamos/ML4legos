"""Catálogo de modelos disponibles para cada tarea.

Cada modelo se guarda con un identificador corto (como en PyCaret: "lr", "rf"...)
y una fábrica que crea un estimador nuevo a partir de la semilla. Así cada
pliegue de validación cruzada parte de un estimador limpio.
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

TAREAS = ("clasificacion", "regresion")


@dataclass
class EspecificacionModelo:
    id: str
    nombre: str
    fabrica: Callable[[int | None], BaseEstimator]
    tarea: str


_CATALOGO: dict[str, dict[str, EspecificacionModelo]] = {t: {} for t in TAREAS}


def _comprobar_tarea(tarea: str) -> None:
    if tarea not in TAREAS:
        raise ValueError(
            f"La tarea {tarea!r} no existe. Usa una de estas: {', '.join(TAREAS)}."
        )


def registrar_modelo(
    id: str,
    nombre: str,
    fabrica: Callable[[int | None], BaseEstimator],
    tarea: str,
    sobrescribir: bool = False,
) -> None:
    """Añade un modelo al catálogo.

    ``fabrica`` recibe la semilla y devuelve un estimador de scikit-learn sin
    entrenar::

        registrar_modelo("mio", "Mi modelo", lambda semilla: MiEstimador(), "regresion")
    """
    _comprobar_tarea(tarea)
    if id in _CATALOGO[tarea] and not sobrescribir:
        raise ValueError(
            f"Ya existe un modelo '{id}' para {tarea}. Usa sobrescribir=True para reemplazarlo."
        )
    _CATALOGO[tarea][id] = EspecificacionModelo(id, nombre, fabrica, tarea)


def obtener_modelos(tarea: str) -> dict[str, EspecificacionModelo]:
    _comprobar_tarea(tarea)
    return dict(_CATALOGO[tarea])


def listar_modelos(tarea: str) -> pd.DataFrame:
    """DataFrame con los modelos registrados para la tarea."""
    return pd.DataFrame(
        [{"ID": m.id, "Modelo": m.nombre} for m in obtener_modelos(tarea).values()]
    ).set_index("ID")


# --- Modelos incluidos de serie -------------------------------------------------

_c = "clasificacion"
registrar_modelo("lr", "Regresión logística", lambda s: LogisticRegression(max_iter=1000, random_state=s), _c)
registrar_modelo("knn", "K vecinos", lambda s: KNeighborsClassifier(), _c)
registrar_modelo("dt", "Árbol de decisión", lambda s: DecisionTreeClassifier(random_state=s), _c)
registrar_modelo("rf", "Random forest", lambda s: RandomForestClassifier(random_state=s, n_jobs=-1), _c)
registrar_modelo("gbc", "Gradient boosting", lambda s: GradientBoostingClassifier(random_state=s), _c)

_r = "regresion"
registrar_modelo("lr", "Regresión lineal", lambda s: LinearRegression(), _r)
registrar_modelo("ridge", "Ridge", lambda s: Ridge(random_state=s), _r)
registrar_modelo("knn", "K vecinos", lambda s: KNeighborsRegressor(), _r)
registrar_modelo("dt", "Árbol de decisión", lambda s: DecisionTreeRegressor(random_state=s), _r)
registrar_modelo("rf", "Random forest", lambda s: RandomForestRegressor(random_state=s, n_jobs=-1), _r)
registrar_modelo("gbr", "Gradient boosting", lambda s: GradientBoostingRegressor(random_state=s), _r)


def _registrar_opcionales() -> None:
    """XGBoost y LightGBM se registran solo si están instalados (extra 'boosting')."""
    try:
        from xgboost import XGBClassifier, XGBRegressor

        registrar_modelo("xgboost", "XGBoost", lambda s: XGBClassifier(random_state=s, verbosity=0), _c)
        registrar_modelo("xgboost", "XGBoost", lambda s: XGBRegressor(random_state=s, verbosity=0), _r)
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier, LGBMRegressor

        registrar_modelo("lightgbm", "LightGBM", lambda s: LGBMClassifier(random_state=s, verbose=-1), _c)
        registrar_modelo("lightgbm", "LightGBM", lambda s: LGBMRegressor(random_state=s, verbose=-1), _r)
    except ImportError:
        pass


_registrar_opcionales()
