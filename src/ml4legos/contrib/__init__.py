"""Espacio para las funciones propias de Javier.

Aquí irán los transformadores, modelos y métricas que aporte el autor, adaptados
desde github.com/ia4legos/MachineLearning. ``templates.py`` contiene los huecos
a rellenar; cuando una pieza esté lista se registra con ``register_model`` /
``register_metric`` o se pasa a ``make_preprocessor(X, custom_steps=[...])``.
"""

from .templates import MyTransformer, my_metric, register_custom_pieces

__all__ = ["MyTransformer", "my_metric", "register_custom_pieces"]
