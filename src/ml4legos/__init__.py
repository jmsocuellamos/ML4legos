"""ML4legos: modelos de machine learning construidos por piezas sobre scikit-learn.

Uso::

    from sklearn.model_selection import train_test_split
    from ml4legos import compare_models, make_preprocessor

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, random_state=42)
    prep = make_preprocessor(X_train)
    board = compare_models(X_train, y_train, "classification", preprocessor=prep, folds=5)
    board.table()   # métricas
    board.best      # mejor Pipeline ya entrenado
"""

from .compare import Leaderboard, compare_models
from .evaluation import register_metric
from .models import list_models, register_model
from .preprocessing import build_preprocessor, infer_column_types, make_preprocessor

__version__ = "0.1.0"

__all__ = [
    "Leaderboard",
    "compare_models",
    "make_preprocessor",
    "build_preprocessor",
    "infer_column_types",
    "register_model",
    "register_metric",
    "list_models",
]
