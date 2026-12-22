"""Decision regions of the classifiers with two predictors."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ._pipes import final_estimator
from ._result import PlotResult, _is_ours, as_model, as_models, finish
from ._style import BLACK, COLORS, GREY, RED

__all__ = ["decision_regions", "svm_margin"]


def _two(model, X, predictors):
    """The two predictors of the model, in the order in which they are drawn."""
    if predictors is None:
        if _is_ours(model):
            from .importance import _variables

            used = _variables(as_model(model))
            predictors = [c for c in X.columns if c in used]
        else:
            predictors = list(X.columns)
    if len(predictors) != 2:
        raise ValueError(f"The model must use exactly two predictors; it uses {len(predictors)}: "
                         f"{list(predictors)[:6]}. Train it with two columns, or with two principal components.")
    bad = [c for c in predictors if not pd.api.types.is_numeric_dtype(X[c])]
    if bad:
        raise ValueError(f"The predictors must be numeric: {bad}.")
    return list(predictors)


def _outputs(model, D):
    """Position of the predicted class, its probability (or None) and the original labels."""
    if _is_ours(model):
        m = as_model(model)
        pipe, labels = m.pipeline, list(m.classes)
    else:
        pipe, labels = model, list(model.classes_)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P = None
        if hasattr(pipe, "predict_proba"):
            try:
                P = np.asarray(pipe.predict_proba(D))
            except Exception:  # noqa: BLE001 - e.g. an SVM without probabilities
                P = None
        pred = np.asarray(pipe.predict(D))
    if _is_ours(model):
        k = pred.astype(int)
    else:
        k = pd.Index(labels).get_indexer(pred)
    return k, None if P is None else P[np.arange(len(k)), k], labels


def _grid(X, margin, resolution):
    v = X.to_numpy(dtype=float)
    lo, hi = np.nanmin(v, axis=0), np.nanmax(v, axis=0)
    pad = margin * np.where(hi > lo, hi - lo, 1)
    xx, yy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], resolution),
                         np.linspace(lo[1] - pad[1], hi[1] + pad[1], resolution))
    return xx, yy, pd.DataFrame({X.columns[0]: xx.ravel(), X.columns[1]: yy.ravel()})


def _scatter(ax, X, y, labels, size=20):
    y = np.asarray(y, dtype=object)
    for i, c in enumerate(labels):
        m = np.array([v == c for v in y])
        ax.scatter(X.iloc[m, 0], X.iloc[m, 1], color=COLORS[i % len(COLORS)], edgecolor="black", linewidth=0.5,
                   s=size, alpha=0.85, label=str(c), zorder=3)


def _new_cases(ax, points, cols, numbers=True):
    if points is None:
        return
    pts = pd.DataFrame([points] if isinstance(points, dict) else points)
    pts = pts[cols] if set(cols) <= set(pts.columns) else pts.set_axis(cols, axis=1)
    names = [str(i) for i in pts.index] if pts.index.dtype == object or str(pts.index.dtype) == "str" else [
        f"Q{i + 1}" for i in range(len(pts))]
    ax.scatter(pts.iloc[:, 0], pts.iloc[:, 1], marker="*", s=260, color=RED, edgecolor="black", zorder=6,
               label="new cases")
    for (a, b), n in zip(pts.to_numpy(dtype=float), names):
        ax.annotate(n, (a, b), xytext=(8, 6), textcoords="offset points", weight="bold", fontsize=9, zorder=7)
    return pts.set_axis(names)


def decision_regions(models, X: pd.DataFrame, y, points=None, predictors: list[str] | None = None, ncol: int = 2,
                     margin: float = 0.08, resolution: int = 250, title: str | None = None,
                     show: bool = True) -> PlotResult:
    """Decision regions of one or several classifiers trained with two predictors.

    Each zone of the plane has the colour of the class that the model assigns
    there, more intense the higher its probability; the black lines are the
    decision borders and the points, the cases with the colour of their actual
    class.

    Parameters
    ----------
    models : TrainedModel, list or dict
        Classifiers trained with the same two predictors (one panel each); a
        dictionary ``{name: model}`` gives the titles. scikit-learn classifiers
        are also accepted.
    X : pandas.DataFrame
        Data drawn, unpreprocessed.
    y : array-like
        Actual class.
    points : pandas.DataFrame, dict or array, optional
        New cases, marked with a red star. The index, if it is text, gives their names.
    predictors : list of str, optional
        The two predictors (x axis and y axis). By default, those of the model.
    ncol : int
        Panels per row.
    margin : float
        Extra space around the data, as a fraction of their range.
    resolution : int
        Points of the grid per axis.
    title : str, optional
        General title.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the accuracy of each model on the cases drawn and, if
        there are ``points``, the class assigned to each one.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    models = as_models(models)
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y, dtype=object)
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows and y has {len(y)}.")
    n = len(models)
    ncol = max(1, min(ncol, n))
    nrow = -(-n // ncol)
    cols = {name: _two(m, X, predictors) for name, m in models.items()}
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 4.1 * nrow), squeeze=False)
    rows = {}
    for ax, (name, m) in zip(axes.ravel(), models.items()):
        D = X[cols[name]]
        xx, yy, G = _grid(D, margin, resolution)
        k, p, labels = _outputs(m, G)
        K = len(labels)
        rgb = np.array([to_rgb(COLORS[i % len(COLORS)]) for i in range(K)])
        strength = np.full(len(k), 0.6) if p is None else np.clip((p - 1 / K) / (1 - 1 / K), 0, 1)
        img = 1 - (1 - rgb[k]) * (0.15 + 0.5 * strength[:, None])
        ax.imshow(img.reshape(*xx.shape, 3), origin="lower", aspect="auto",
                  extent=(xx.min(), xx.max(), yy.min(), yy.max()))
        for c in range(K):  # border of each class
            z = (k == c).reshape(xx.shape)
            if z.any() and not z.all():
                ax.contour(xx, yy, z.astype(float), levels=[0.5], colors="black", linewidths=1)
        _scatter(ax, D, y, labels)
        ok = D.notna().all(axis=1).to_numpy()
        pred = np.asarray(labels, dtype=object)[_outputs(m, D[ok])[0]]
        acc = float(np.mean([a == b for a, b in zip(pred, y[ok])]))
        rows[name] = {"Accuracy": round(acc, 4)}
        new = _new_cases(ax, points, cols[name])
        if new is not None:
            for q, i in zip(new.index, _outputs(m, new)[0]):
                rows[name][q] = labels[i]
        ax.set_xlabel(cols[name][0])
        ax.set_ylabel(cols[name][1])
        ax.set_title(f"{name} (accuracy = {acc:.3f})", fontsize=10)
    for ax in axes.ravel()[n:]:
        ax.remove()
    axes[0, 0].legend(fontsize=8, framealpha=0.9)
    if title:
        fig.suptitle(title, fontsize=11.5)
    fig.tight_layout()
    table = pd.DataFrame(rows).T
    table.index.name = "Model"
    finish(fig, table, "Accuracy on the cases drawn" + (" and class of the new cases" if points is not None else ""),
           show)
    return PlotResult(table, fig)


def svm_margin(model, X: pd.DataFrame, y, points=None, support: bool = True, title: str | None = None,
               ax=None, show: bool = True) -> PlotResult:
    """Border, margin and support vectors of a binary SVM with two predictors.

    The solid line is the border, where the decision function is 0; the dashed
    lines are the edges of the margin, where it is -1 or 1, and the cases with a
    red circle are the support vectors, the only ones that determine the
    border. It works with any kernel.

    Parameters
    ----------
    model : TrainedModel or SVM of scikit-learn
        Binary SVM trained with two predictors (``"svm_linear"``, ``"svm_rbf"``,
        ``SVMClassifier``...).
    X : pandas.DataFrame
        Training predictors, unpreprocessed.
    y : array-like
        Actual class.
    points : pandas.DataFrame or dict, optional
        New cases, marked with a red star.
    support : bool
        Mark the support vectors.
    title : str, optional
        Title of the plot.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.
    show : bool
        Show the table and the plot.

    Returns
    -------
    PlotResult
        ``table`` has the number of cases of each class, how many are support
        vectors, how many are inside the margin and how many are misclassified.
    """
    import matplotlib.pyplot as plt

    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y, dtype=object)
    cols = _two(model, X, None)
    D = X[cols]
    if _is_ours(model):
        m = as_model(model)
        pipe, labels = m.pipeline, list(m.classes)
    else:
        pipe, labels = model, list(model.classes_)
    if len(labels) != 2 or not hasattr(pipe, "decision_function"):
        raise ValueError("svm_margin needs a binary SVM (with decision_function).")
    xx, yy, G = _grid(D, 0.08, 250)
    F = np.asarray(pipe.decision_function(G)).reshape(xx.shape)
    f = np.asarray(pipe.decision_function(D)).ravel()
    s = np.array([1 if v == labels[1] else -1 for v in y])
    inside = s * f <= 1 + 1e-6
    est = final_estimator(pipe)
    est = getattr(est, "svm_", est)
    if getattr(est, "support_", None) is not None and len(getattr(pipe, "steps", [])) and max(est.support_) >= len(D):
        sv = inside  # trained with resampled data: the positions do not match
    elif getattr(est, "support_", None) is not None:
        sv = np.isin(np.arange(len(D)), est.support_)
    else:
        sv = inside  # LinearSVC does not store them: they are the cases on or inside the margin
    fig, ax = (plt.subplots(figsize=(6.2, 4.8)) if ax is None else (ax.figure, ax))
    _scatter(ax, D, y, labels, size=32)
    if F.min() < 1 and F.max() > -1:
        ax.contourf(xx, yy, F, levels=[-1, 1], colors=[GREY], alpha=0.18)
        ax.contour(xx, yy, F, levels=[-1, 0, 1], colors=BLACK, linestyles=["--", "-", "--"], linewidths=[1.2, 2, 1.2])
    if support:
        ax.scatter(D.iloc[sv, 0], D.iloc[sv, 1], s=120, facecolors="none", edgecolors=RED, linewidths=1.4, zorder=5,
                   label=f"support vectors ({int(sv.sum())})")
    _new_cases(ax, points, cols)
    ax.set_xlabel(cols[0])
    ax.set_ylabel(cols[1])
    ax.set_title(title or "Border (solid) and margin (dashed)", fontsize=10.5)
    ax.legend(fontsize=8, framealpha=0.9)
    fig.tight_layout()
    rows = {str(c): {"Cases": int((s == g).sum()), "Support vectors": int((sv & (s == g)).sum()),
                     "Inside the margin": int(((s * f < 1 - 1e-6) & (s == g)).sum()),
                     "Misclassified": int(((s * f < 0) & (s == g)).sum())} for c, g in zip(labels, (-1, 1))}
    table = pd.DataFrame(rows).T
    table.loc["Total"] = table.sum()
    table.index.name = "Class"
    finish(fig, table, "Support vectors and margin", show)
    return PlotResult(table, fig)
