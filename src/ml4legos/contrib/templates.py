"""Plantillas para las piezas propias. Sustituye los TODO por tu código.

Cada plantilla sigue la interfaz de scikit-learn (fit / transform) para que
encaje en los Pipelines sin cambios en el resto de la librería.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyTransformer(BaseEstimator, TransformerMixin):
    """HUECO: transformador propio (limpieza, nuevas variables, selección...).

    Uso: ``ClassificationExperiment(target="y", custom_steps=[("mine", MyTransformer())])``.
    Recibe la matriz ya imputada, escalada y codificada.
    """

    def __init__(self, param: float = 1.0):
        self.param = param

    def fit(self, X, y=None):
        # TODO: aprende lo que necesites de X (medias, columnas a quitar...).
        # Guarda lo aprendido en atributos que acaben en "_": scikit-learn los
        # usa para saber que el transformador está entrenado.
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        # TODO: sustituye por tu transformación. Ahora no cambia nada.
        return np.asarray(X)


def my_metric(y_true, y_pred) -> float:
    """HUECO: métrica propia ``f(y_true, y_pred) -> float``.

    Registro: ``register_metric("MyMetric", my_metric, "regression")``.
    """
    # TODO: sustituye por tu métrica.
    raise NotImplementedError("Rellena my_metric en ml4legos/contrib/templates.py")


def register_custom_pieces() -> None:
    """HUECO: registra aquí de una vez tus modelos y métricas propios.

    Ejemplo::

        from ml4legos import register_model, register_metric
        register_model("my_model", "My model", lambda seed: MyModel(), "classification")
        register_metric("MyMetric", my_metric, "classification")
    """
    # TODO: añade tus registros.
    pass
