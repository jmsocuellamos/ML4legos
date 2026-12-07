"""Catálogo de métricas usadas en la validación cruzada.

Cada métrica se asocia a un *scorer* de scikit-learn. Para las métricas de error
(MAE, RMSE...) scikit-learn devuelve valores negativos; aquí se guardan con
``mayor_es_mejor=False`` y se les da la vuelta al mostrar la tabla.
"""

from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import get_scorer, make_scorer

from .modelos import TAREAS, _comprobar_tarea


@dataclass
class EspecificacionMetrica:
    nombre: str
    puntuador: object
    mayor_es_mejor: bool
    tarea: str


_CATALOGO: dict[str, dict[str, EspecificacionMetrica]] = {t: {} for t in TAREAS}


def registrar_metrica(
    nombre: str,
    puntuador,
    tarea: str,
    mayor_es_mejor: bool = True,
    sobrescribir: bool = False,
) -> None:
    """Añade una métrica.

    ``puntuador`` puede ser el nombre de un scorer de scikit-learn
    (``"f1_macro"``), un scorer ya construido o una función
    ``f(y_real, y_pred) -> float``, que se convierte con ``make_scorer``.
    """
    _comprobar_tarea(tarea)
    if nombre in _CATALOGO[tarea] and not sobrescribir:
        raise ValueError(
            f"Ya existe la métrica '{nombre}' para {tarea}. Usa sobrescribir=True para reemplazarla."
        )
    if isinstance(puntuador, str):
        puntuador = get_scorer(puntuador)
    elif not hasattr(puntuador, "_score_func"):
        puntuador = make_scorer(puntuador, greater_is_better=mayor_es_mejor)
    _CATALOGO[tarea][nombre] = EspecificacionMetrica(nombre, puntuador, mayor_es_mejor, tarea)


def obtener_metricas(tarea: str, binaria: bool = True) -> dict[str, EspecificacionMetrica]:
    _comprobar_tarea(tarea)
    metricas = dict(_CATALOGO[tarea])
    if tarea == "clasificacion" and not binaria and "AUC" in metricas:
        # El AUC binario no vale para multiclase; se usa la versión one-vs-rest.
        metricas["AUC"] = EspecificacionMetrica(
            "AUC", get_scorer("roc_auc_ovr_weighted"), True, tarea
        )
    return metricas


_c = "clasificacion"
registrar_metrica("Accuracy", "accuracy", _c)
registrar_metrica("AUC", "roc_auc", _c)
registrar_metrica("Recall", "recall_weighted", _c)
registrar_metrica("Precision", "precision_weighted", _c)
registrar_metrica("F1", "f1_weighted", _c)

_r = "regresion"
registrar_metrica("MAE", "neg_mean_absolute_error", _r, mayor_es_mejor=False)
registrar_metrica("RMSE", "neg_root_mean_squared_error", _r, mayor_es_mejor=False)
registrar_metrica("R2", "r2", _r)
