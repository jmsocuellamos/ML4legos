"""ML4legos: modelos de machine learning construidos por piezas sobre scikit-learn.

Uso::

    from ml4legos import ClassificationExperiment

    exp = ClassificationExperiment(target="y", folds=5, seed=42)
    exp.setup(df)
    board = exp.compare_models(n_select=3)
    board.table()   # métricas
    board.best      # mejor Pipeline ya entrenado
"""

from .compare import Leaderboard, compare_models
from .evaluation import register_metric
from .experiment import ClassificationExperiment, RegressionExperiment
from .models import list_models, register_model

__version__ = "0.1.0"

__all__ = [
    "ClassificationExperiment",
    "RegressionExperiment",
    "Leaderboard",
    "compare_models",
    "register_model",
    "register_metric",
    "list_models",
]
