"""ML4legos: modelos de machine learning construidos por piezas sobre scikit-learn.

Uso::

    from ml4legos import ExperimentoClasificacion

    exp = ExperimentoClasificacion(objetivo="y", pliegues=5, semilla=42)
    exp.preparar(df)
    tabla = exp.comparar_modelos(mejores=3)
    tabla.tabla()   # métricas
    tabla.mejor     # mejor Pipeline ya entrenado
"""

from .comparacion import TablaComparacion, comparar_modelos
from .evaluacion import registrar_metrica
from .experimento import ExperimentoClasificacion, ExperimentoRegresion
from .modelos import listar_modelos, registrar_modelo

__version__ = "0.1.0"

__all__ = [
    "ExperimentoClasificacion",
    "ExperimentoRegresion",
    "TablaComparacion",
    "comparar_modelos",
    "registrar_modelo",
    "registrar_metrica",
    "listar_modelos",
]
