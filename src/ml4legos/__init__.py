"""ML4legos: modelos de machine learning construidos por piezas sobre scikit-learn.

Uso con el flujo por tarea::

    from ml4legos import Classification

    clf = Classification(target="y", folds=5, seed=42).setup(df)
    board = clf.compare_models(n_select=3)
    board.table()   # métricas
    board.best      # mejor Pipeline ya entrenado

O con las funciones sueltas::

    from sklearn.model_selection import train_test_split
    from ml4legos import compare_models, make_preprocessor

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    prep = make_preprocessor(X_train)
    board = compare_models(X_train, y_train, "classification", preprocessor=prep, folds=5)
    board.table()   # métricas
    board.best      # mejor Pipeline ya entrenado
"""

from . import clustering, decomposition, timeseries  # registran sus catálogos de modelos
from .compare import Leaderboard, compare_models
from .evaluation import register_metric
from .models import list_models, register_model
from .preprocessing import build_preprocessor, infer_column_types, make_preprocessor
from .workflow import Classification, Clustering, DimensionalityReduction, Regression, TimeSeries

__version__ = "0.1.0"

__all__ = [
    "Classification",
    "Regression",
    "Clustering",
    "DimensionalityReduction",
    "TimeSeries",
    "Leaderboard",
    "compare_models",
    "make_preprocessor",
    "build_preprocessor",
    "infer_column_types",
    "register_model",
    "register_metric",
    "list_models",
]
