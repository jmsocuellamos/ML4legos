"""Slot for the author's own functions.

This is where the transformers, models and metrics contributed by the author will go,
adapted from github.com/ia4legos/MachineLearning. ``templates.py`` contains the slots
to fill in; when a piece is ready it is registered with ``register_model`` /
``register_metric`` or passed to ``make_preprocessor(X, custom_steps=[...])``.
"""

from .templates import MyTransformer, my_metric, register_custom_pieces

__all__ = ["MyTransformer", "my_metric", "register_custom_pieces"]
