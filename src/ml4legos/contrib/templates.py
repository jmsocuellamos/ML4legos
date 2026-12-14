"""Templates for custom pieces. Replace the TODOs with your code.

Each template follows the scikit-learn interface (fit / transform) so that it
fits into Pipelines without changes to the rest of the library.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class MyTransformer(BaseEstimator, TransformerMixin):
    """SLOT: custom transformer (cleaning, new variables, selection...).

    Usage: ``make_preprocessor(X, custom_steps=[("mine", MyTransformer())])``.
    It receives the matrix already imputed, scaled and encoded.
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
    """SLOT: custom metric ``f(y_true, y_pred) -> float``.

    Registration: ``register_metric("MyMetric", my_metric, "regression")``.
    """
    # TODO: sustituye por tu métrica.
    raise NotImplementedError("Fill in my_metric in ml4legos/contrib/templates.py")


def register_custom_pieces() -> None:
    """SLOT: register all your custom models and metrics here at once.

    Example::

        from ml4legos import register_model, register_metric
        register_model("my_model", "My model", lambda seed: MyModel(), "classification")
        register_metric("MyMetric", my_metric, "classification")
    """
    # TODO: añade tus registros.
    pass
