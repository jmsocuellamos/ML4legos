"""Plantillas para las piezas propias. Sustituye los TODO por tu código.

Cada plantilla sigue la interfaz de scikit-learn (fit / transform, en inglés)
para que encaje en los Pipelines sin cambios en el resto de la librería.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MiTransformador(BaseEstimator, TransformerMixin):
    """HUECO: transformador propio (limpieza, nuevas variables, selección...).

    Uso: ``ExperimentoClasificacion(objetivo="y", pasos_propios=[("mio", MiTransformador())])``.
    Recibe la matriz ya imputada, escalada y codificada.
    """

    def __init__(self, parametro: float = 1.0):
        self.parametro = parametro

    def fit(self, X, y=None):
        # TODO: aprende lo que necesites de X (medias, columnas a quitar...).
        # Guarda lo aprendido en atributos que acaben en "_": scikit-learn los
        # usa para saber que el transformador está entrenado.
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        # TODO: sustituye por tu transformación. Ahora no cambia nada.
        return np.asarray(X)


def mi_metrica(y_real, y_pred) -> float:
    """HUECO: métrica propia ``f(y_real, y_pred) -> float``.

    Registro: ``registrar_metrica("MiMetrica", mi_metrica, "regresion")``.
    """
    # TODO: sustituye por tu métrica.
    raise NotImplementedError("Rellena mi_metrica en ml4legos/propias/plantillas.py")


def registrar_piezas_propias() -> None:
    """HUECO: registra aquí de una vez tus modelos y métricas propios.

    Ejemplo::

        from ml4legos import registrar_modelo, registrar_metrica
        registrar_modelo("mi_modelo", "Mi modelo", lambda semilla: MiModelo(), "clasificacion")
        registrar_metrica("MiMetrica", mi_metrica, "clasificacion")
    """
    # TODO: añade tus registros.
    pass
