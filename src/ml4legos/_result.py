"""Common result of the functions that give a table and a plot."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass
class PlotResult:
    """Table and plot given by a function.

    Attributes
    ----------
    table : pandas.DataFrame
        Results.
    figure : matplotlib.figure.Figure or None
        Plot (``None`` if there is nothing to draw).
    """

    table: pd.DataFrame
    figure: object = None

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def as_model(model):
    """TrainedModel from any result of the library that contains one."""
    from .training import TrainedModel

    if isinstance(model, TrainedModel):
        return model
    if isinstance(getattr(model, "model", None), TrainedModel):
        return model.model
    raise ValueError("model must be the result of model_train, model_ensemble, optimize_model, "
                     "variable_selection or prune_tree.")


def as_models(models) -> dict:
    """Dictionary ``{name: model}`` from a model, a list or a dictionary."""
    if isinstance(models, dict):
        if not models:
            raise ValueError("There are no models.")
        return {str(k): v for k, v in models.items()}
    if not isinstance(models, (list, tuple)):
        models = [models]
    if not models:
        raise ValueError("There are no models.")
    out = {}
    for m in models:
        name = getattr(as_model(m), "name", type(m).__name__) if _is_ours(m) else type(m).__name__
        base, i = name, 2
        while name in out:
            name, i = f"{base} ({i})", i + 1
        out[name] = m
    return out


def _is_ours(m) -> bool:
    try:
        as_model(m)
        return True
    except ValueError:
        return False


def finish(fig, table, title, show):
    """Show the table and the plot (if ``show``) and close the figure."""
    from .eda import _show_figure, _show_table

    if show and table is not None:
        _show_table(table, title)
    if fig is not None:
        _show_figure(fig, show)
