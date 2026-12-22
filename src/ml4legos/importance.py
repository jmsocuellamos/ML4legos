"""Predictor importance and Shapley values.

* ``variable_importance`` gives the importance computed by the model itself
  (coefficients in linear models, impurity reduction or gain in trees and their
  ensembles), grouped into the original predictors.
* ``shapley_values`` computes the Shapley values (SHAP) of each predictor for
  each observation with the ``shap`` library: with ``TreeExplainer`` for tree
  models and with the permutation method, which works for any model, for the
  rest (ensembles of models included).

Both functions work with the **original** predictors: for a factor, the
*dummy* columns that represent it are summed.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .selection import _ENSEMBLES, _KIND_LABEL, _group, _importance_kind, _raw_importance, list_selection_models
from ._pipes import final_estimator, transformers
from .training import TrainedModel

__all__ = [
    "ImportanceResult",
    "ShapResult",
    "list_importance_models",
    "list_shap_models",
    "shapley_values",
    "variable_importance",
]


# =========================================================================== utilidades
def _as_model(model) -> TrainedModel:
    if isinstance(model, TrainedModel):
        return model
    if hasattr(model, "model") and isinstance(model.model, TrainedModel):
        return model.model  # OptimizationResult or SelectionResult
    raise ValueError("model must be the result of model_train, optimize_model or variable_selection.")


def _variables(model: TrainedModel) -> list[str]:
    """Original predictors received by the model."""
    pipe = model.pipeline
    if "select" in pipe.named_steps:
        return list(pipe.named_steps["select"].columns)
    cols = getattr(pipe, "feature_names_in_", None)
    if cols is None:
        cols = getattr(final_estimator(pipe), "feature_names_in_", None)
    if cols is None:
        raise ValueError("The model does not store the predictor names: train it with a DataFrame.")
    return [str(c) for c in cols]


def _model_columns(model: TrainedModel, n_out: int | None = None) -> list[str]:
    """Names of the columns received by the final estimator."""
    steps = transformers(model.pipeline)
    if len(steps) == 0:
        return _variables(model)
    names = [str(c) for c in steps.get_feature_names_out()]
    if n_out is not None and len(names) != n_out:
        raise ValueError("The model columns cannot be matched to the original predictors.")
    return names


def _blues(values, lo=0.35, hi=0.95):
    import matplotlib.pyplot as plt

    v = np.asarray(values, dtype=float)
    span = v.max() - v.min() if len(v) and v.max() > v.min() else 1.0
    return plt.cm.Blues(lo + (hi - lo) * (v - v.min()) / span)


def _barh(series: pd.Series, xlabel: str, title: str, ax=None, fmt="{:.1f}"):
    import matplotlib.pyplot as plt

    s = series.iloc[::-1]  # largest on top
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.38 * len(s) + 1.5))
    ax.barh(range(len(s)), s.to_numpy(), color=_blues(s.to_numpy()), edgecolor="#08519c", linewidth=0.6)
    ax.set_yticks(range(len(s)), [str(i) for i in s.index])
    for i, v in enumerate(s.to_numpy()):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8, color="#08306b")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_xlim(0, s.max() * 1.15 if s.max() > 0 else 1)
    ax.grid(axis="x", alpha=0.3)
    fig = ax.figure
    fig.tight_layout()
    return fig


# =========================================================================== variable_importance
def list_importance_models(task: str = "classification") -> pd.DataFrame:
    """Catalogue models that provide their own predictor importance.

    They are the same ones that support RFE selection (``list_selection_models``):
    linear models (coefficients) and tree models (feature importances).

    Parameters
    ----------
    task : {"classification", "regression"}
        Type of problem.

    Returns
    -------
    pandas.DataFrame
        One row per model with ``Model``, ``Available`` (Yes/No) and ``Importance``.
    """
    return list_selection_models(task).rename(columns={"RFE": "Available"})


@dataclass
class ImportanceResult:
    """Result of ``variable_importance``.

    Attributes
    ----------
    table : pandas.DataFrame
        One row per predictor, from most to least important: ``Importance``
        (model value), ``Relative (%)`` (percentage of the total),
        ``Cumulative (%)`` and ``Columns`` (model columns that represent it).
    detail : pandas.DataFrame
        Importance of each model column (for example, each *dummy* of a
        factor); for single-output linear models, also the coefficient with
        its sign.
    importance_type : str
        Importance measure used.
    model : TrainedModel
        Model analysed.
    """

    table: pd.DataFrame
    detail: pd.DataFrame
    importance_type: str
    model: TrainedModel = field(repr=False)

    def plot(self, top: int | None = None, ax=None):
        """Bar chart of the relative importance, from largest to smallest.

        Parameters
        ----------
        top : int, optional
            Number of predictors drawn (all by default).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        s = self.table["Relative (%)"]
        if top:
            s = s.iloc[:top]
        return _barh(s, "Relative importance (% of total)",
                     f"Variable importance: {self.model.name} ({self.importance_type})", ax)

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def variable_importance(model, show: bool = True, top: int | None = None) -> ImportanceResult:
    """Importance of each predictor according to the model itself, sorted from largest to smallest.

    The importance is the one given by the trained model:

    * linear models (linear and logistic regression, LDA, linear SVM, RANSAC):
      absolute value of the coefficients, which are comparable because the
      preprocessing standardises the numeric variables (in multiclass, summed
      over the classes);
    * trees, forests and *boosting*: feature importances
      (``feature_importances_``): total impurity reduction or gain of the
      splits that use each predictor.

    For a factor, the importance of its *dummy* columns is summed. Models
    without their own importance (K neighbours, SVM with radial kernel, QDA,
    Naive Bayes, HGB) and ensembles of models do not have it: for them, use
    Shapley values (``shapley_values``).

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Trained model (``model_train``), optimised model (``optimize_model``) or
        model with the selected predictors (``variable_selection``).
    show : bool
        Show the table and the plot.
    top : int, optional
        Number of predictors in the plot (all by default).

    Returns
    -------
    ImportanceResult
        With ``table``, ``detail`` and ``plot()``.
    """
    model = _as_model(model)
    task = "regression" if model.task == "regression" else "classification"
    if model.members or model.id in _ENSEMBLES:
        raise ValueError("Model ensembles (voting or stacking) have no predictor importance "
                         "of their own: use shapley_values.")
    kind = _importance_kind(model.estimator)
    if kind is None:
        avail = list_importance_models(task)
        yes = list(avail.index[avail["Available"] == "Yes"])
        raise ValueError(f"{model.name} gives neither coefficients nor variable importances. "
                         f"Models that do: {yes}. For this model use shapley_values.")
    raw = _raw_importance(model.estimator)
    columns = _model_columns(model, len(raw))
    variables = _variables(model)
    groups = _group(columns, variables)
    detail = pd.DataFrame({"Column": columns, "Predictor": [variables[g] for g in groups],
                           "Importance": raw})
    coef = getattr(model.estimator, "coef_", None)
    if kind == "coef_" and coef is not None and np.atleast_2d(coef).shape[0] == 1:
        detail["Coefficient"] = np.atleast_2d(coef)[0]
    detail = detail.sort_values("Importance", ascending=False, kind="stable").set_index("Column").round(4)

    imp = pd.Series(0.0, index=pd.Index(variables, name="Predictor"))
    ncol = pd.Series(0, index=imp.index)
    for g, v in zip(groups, raw):
        imp.iloc[g] += v
        ncol.iloc[g] += 1
    imp = imp.sort_values(ascending=False, kind="stable")
    total = imp.sum()
    rel = 100 * imp / total if total > 0 else imp * 0
    table = pd.DataFrame({"Importance": imp, "Relative (%)": rel, "Cumulative (%)": rel.cumsum(),
                          "Columns": ncol.loc[imp.index]}).round(4)
    result = ImportanceResult(table=table, detail=detail, importance_type=_KIND_LABEL[kind], model=model)
    if show:
        from .eda import _show_figure, _show_table

        avail = list_importance_models(task)
        print(f"Variable importance of {model.name}: {_KIND_LABEL[kind]}"
              + (" (summed over the dummy columns of each factor)" if model.has_preprocessor else ""))
        print(f"Available for: {', '.join(avail.index[avail['Available'] == 'Yes'])}")
        print(f"Not available for: {', '.join(avail.index[avail['Available'] == 'No'])}, and ensembles "
              "(use shapley_values)")
        _show_table(table, "Importance of each predictor (highest first)")
        _show_figure(result.plot(top), True)
    return result


# =========================================================================== shapley_values
_TREE_TYPES = ("DecisionTree", "RandomForest", "ExtraTrees", "GradientBoosting", "HistGradientBoosting",
               "XGB", "LGBM", "CatBoost")


def _is_tree(est) -> bool:
    name = type(est).__name__
    return any(name.startswith(t) for t in _TREE_TYPES)


def list_shap_models(task: str = "classification") -> pd.DataFrame:
    """How ``shapley_values`` computes the Shapley values for each catalogue model.

    They can be computed for **every** model: for tree models with
    ``TreeExplainer`` (exact and fast) and for the rest with the permutation
    method (approximate and slower), which only needs the model's predictions.
    Also for ensembles of models (voting, stacking), with permutations.

    Parameters
    ----------
    task : {"classification", "regression"}
        Type of problem.

    Returns
    -------
    pandas.DataFrame
        One row per model with ``Model``, ``Explainer`` and ``Output`` (what is explained).
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")
    if task == "regression":
        from .regression import _REG_MODELS as registry
    else:
        from .binary import _MODELS as registry
    rows = []
    for mid, spec in registry.items():
        est = spec.factory(0)
        tree = _is_tree(est)
        if task == "regression":
            out = "prediction"
        elif hasattr(est, "predict_proba") and getattr(est, "probability", True):
            out = "class probability"
        else:
            out = "decision function"
        rows.append({"ID": mid, "Model": spec.name, "Explainer": "Tree (exact)" if tree else "Permutation",
                     "Output": out})
    rows.append({"ID": "voting / stacking", "Model": "Ensembles", "Explainer": "Permutation",
                 "Output": "prediction" if task == "regression" else "class probability"})
    return pd.DataFrame(rows).set_index("ID")


class _Encoder:
    """Convert the original predictors to a numeric matrix (factors to codes) and back."""

    def __init__(self, X: pd.DataFrame):
        self.columns = list(X.columns)
        self.dtypes = X.dtypes
        self.categories = {}
        for c in self.columns:
            if not pd.api.types.is_numeric_dtype(X[c]) or isinstance(X[c].dtype, pd.CategoricalDtype):
                cat = X[c].astype("category")
                self.categories[c] = cat.cat.categories
        self.factors = list(self.categories)

    def encode(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.columns)), dtype=float)
        for j, c in enumerate(self.columns):
            if c in self.categories:
                codes = pd.Categorical(X[c], categories=self.categories[c]).codes.astype(float)
                codes[codes < 0] = np.nan
                out[:, j] = codes
            else:
                out[:, j] = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
        return out

    def decode(self, Z: np.ndarray) -> pd.DataFrame:
        data = {}
        for j, c in enumerate(self.columns):
            col = np.asarray(Z[:, j], dtype=float)
            if c in self.categories:
                codes = np.where(np.isfinite(col), col, -1).astype(int)
                cat = pd.Categorical.from_codes(codes, categories=self.categories[c])
                data[c] = cat if isinstance(self.dtypes[c], pd.CategoricalDtype) else np.asarray(cat, dtype=object)
            else:
                data[c] = col
        return pd.DataFrame(data, copy=False)


@dataclass
class ShapResult:
    """Result of ``shapley_values``.

    Attributes
    ----------
    values : pandas.DataFrame
        Shapley value of each predictor (columns) for each analysed
        observation (rows), for the output shown (``output``).
    data : pandas.DataFrame
        Predictor values of those observations.
    base_value : float
        Mean value of the model output on the background data: the prediction
        for each observation is ``base_value`` plus the sum of its Shapley values.
    importance : pandas.DataFrame
        Mean absolute Shapley value of each predictor (and its percentage),
        from largest to smallest.
    output : str
        What is explained (probability of a class, prediction...).
    explainer : str
        ``"tree"`` or ``"permutation"``.
    all_values : dict
        In multiclass, the values of each class (class -> DataFrame).
    """

    values: pd.DataFrame
    data: pd.DataFrame
    base_value: float
    importance: pd.DataFrame
    output: str
    explainer: str
    model: TrainedModel = field(repr=False)
    all_values: dict = field(default_factory=dict, repr=False)
    base_values: dict = field(default_factory=dict, repr=False)

    def _order(self, top=None):
        order = list(self.importance.index)
        return order[:top] if top else order

    def plot_importance(self, top: int | None = None, ax=None):
        """Bars with the mean absolute Shapley value of each predictor, from largest to smallest.

        Parameters
        ----------
        top : int, optional
            Number of predictors drawn.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        s = self.importance["Mean |SHAP|"]
        if top:
            s = s.iloc[:top]
        return _barh(s, f"Mean |SHAP value| ({self.output})",
                     f"SHAP importance: {self.model.name}", ax, fmt="{:.4g}")

    def plot_summary(self, top: int | None = None, class_=None, ax=None):
        """Shapley values of each observation (beeswarm plot).

        Each point is an observation: its horizontal position is the Shapley
        value (how much that predictor raises or lowers the model output) and
        the colour, the value of the predictor (light = low, dark = high; grey
        for factors). Predictors are sorted from most to least important.

        Parameters
        ----------
        top : int, optional
            Number of predictors drawn.
        class_ : optional
            In multiclass, class drawn (by default, that of ``values``).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap

        vals, out = self._class_values(class_)
        order = self._order(top)[::-1]
        if ax is None:
            _, ax = plt.subplots(figsize=(8.5, 0.45 * len(order) + 1.6))
        cmap = LinearSegmentedColormap.from_list("blues", plt.cm.Blues(np.linspace(0.25, 1, 256)))
        rng = np.random.default_rng(0)
        for i, c in enumerate(order):
            v = vals[c].to_numpy(dtype=float)
            # vertical jitter according to density, so the points can be seen
            hist, edges = np.histogram(v, bins=40)
            dens = hist[np.clip(np.digitize(v, edges) - 1, 0, len(hist) - 1)] / max(hist.max(), 1)
            yj = i + rng.uniform(-0.38, 0.38, len(v)) * dens
            x = self.data[c]
            if pd.api.types.is_numeric_dtype(x) and not isinstance(x.dtype, pd.CategoricalDtype):
                xv = x.to_numpy(dtype=float)
                lo, hi = np.nanpercentile(xv, [5, 95]) if np.isfinite(xv).any() else (0, 1)
                col = np.clip((xv - lo) / (hi - lo if hi > lo else 1), 0, 1)
                ax.scatter(v, yj, c=col, cmap=cmap, vmin=0, vmax=1, s=10, alpha=0.85, linewidths=0)
            else:
                ax.scatter(v, yj, color="#9e9e9e", s=10, alpha=0.7, linewidths=0)
        ax.axvline(0, color="#636363", lw=0.8)
        ax.set_yticks(range(len(order)), order)
        ax.set_xlabel(f"SHAP value (impact on {out})")
        ax.set_title(f"SHAP values: {self.model.name}")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
        cb = ax.figure.colorbar(sm, ax=ax, ticks=[0, 1], aspect=30, pad=0.02)
        cb.ax.set_yticklabels(["Low", "High"])
        cb.set_label("Predictor value (grey: factor)")
        ax.grid(axis="x", alpha=0.3)
        fig = ax.figure
        fig.tight_layout()
        return fig

    def plot_dependence(self, predictor: str, class_=None, ax=None):
        """Shapley value of a predictor against its value.

        On the x axis, the value of the predictor; on the y axis, its Shapley
        value. For factors, a box plot per level (with the mean as a point).

        Parameters
        ----------
        predictor : str
            Predictor.
        class_ : optional
            In multiclass, class drawn.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        if predictor not in self.values.columns:
            raise ValueError(f"{predictor!r} is not a predictor of the model: {list(self.values.columns)}.")
        vals, out = self._class_values(class_)
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4.4))
        x, v = self.data[predictor], vals[predictor].to_numpy(dtype=float)
        if pd.api.types.is_numeric_dtype(x) and not isinstance(x.dtype, pd.CategoricalDtype):
            ax.scatter(x.to_numpy(dtype=float), v, color="#3182bd", s=14, alpha=0.7, linewidths=0)
        else:
            levels = [lv for lv in pd.Series(x).astype("category").cat.categories if (x == lv).any()]
            groups = [v[(x == lv).to_numpy()] for lv in levels]
            ax.boxplot(groups, tick_labels=[str(lv) for lv in levels], showfliers=False, showmeans=True,
                       patch_artist=True, boxprops={"facecolor": "#c6dbef", "edgecolor": "#08519c"},
                       medianprops={"color": "#08519c"},
                       meanprops={"marker": "o", "markerfacecolor": "#08306b", "markeredgecolor": "#08306b"})
        ax.axhline(0, color="#636363", lw=0.8)
        ax.set_xlabel(predictor)
        ax.set_ylabel(f"SHAP value of {predictor}")
        ax.set_title(f"SHAP dependence: {predictor} ({out})")
        ax.grid(axis="y", alpha=0.3)
        fig = ax.figure
        fig.tight_layout()
        return fig

    def plot_observation(self, i: int = 0, class_=None, top: int | None = None, ax=None):
        """Contribution of each predictor to the prediction for one observation.

        Horizontal bars with the Shapley value of each predictor for observation
        ``i`` (position in ``values``): dark those that raise the model output
        and light those that lower it. The title gives the base value and the
        prediction (base value + sum of the contributions).

        Parameters
        ----------
        i : int
            Position of the observation in ``values``.
        class_ : optional
            In multiclass, class drawn.
        top : int, optional
            Number of predictors (those with the largest absolute contribution).
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        vals, out = self._class_values(class_)
        base = self.base_values.get(class_, self.base_value) if class_ is not None else self.base_value
        row = vals.iloc[i]
        row = row.reindex(row.abs().sort_values(ascending=False).index)
        if top:
            row = row.iloc[:top]
        row = row.iloc[::-1]
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.42 * len(row) + 1.6))
        colors = ["#08519c" if v >= 0 else "#9ecae1" for v in row]
        ax.barh(range(len(row)), row.to_numpy(), color=colors, edgecolor="#08306b", linewidth=0.5)
        labels = [f"{c} = {self._fmt(self.data.iloc[i][c])}" for c in row.index]
        ax.set_yticks(range(len(row)), labels)
        ax.axvline(0, color="#636363", lw=0.8)
        pred = base + vals.iloc[i].sum()
        ax.set_xlabel(f"SHAP value (impact on {out})")
        ax.set_title(f"Observation {vals.index[i]}: base {base:.4g} -> prediction {pred:.4g}")
        ax.grid(axis="x", alpha=0.3)
        fig = ax.figure
        fig.tight_layout()
        return fig

    @staticmethod
    def _fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4g}"
        return str(v)

    def _class_values(self, class_):
        if class_ is None or not self.all_values:
            return self.values, self.output
        if class_ not in self.all_values:
            raise ValueError(f"Unknown class: {class_!r}. Classes: {list(self.all_values)}.")
        return self.all_values[class_], f"probability of {class_}"

    def __repr__(self) -> str:
        return f"ShapResult({self.explainer}, {self.output})\n{self.importance!r}"

    def _repr_html_(self) -> str:
        return f"<p><b>SHAP values</b> ({self.explainer}, {self.output})</p>" + self.importance._repr_html_()


def _gather_model(model, Xs, bg, variables):
    """Fast version of the model for the permutation method.

    If the preprocessing treats each predictor separately (column-wise
    imputation, standardisation and encoding), mixing the predictors of two
    observations and then preprocessing is the same as mixing their already
    preprocessed columns. The sample and the background data are then
    preprocessed only once, and each predictor is encoded as the row number it
    is taken from. Returns None if that does not hold (the pipeline is used then).
    """
    pipe, est = model.pipeline, model.estimator
    steps = transformers(pipe)
    try:
        both = pd.concat([Xs, bg])
        T = steps.transform(both) if len(steps) else both
        names = _model_columns(model, T.shape[1])
        T = np.asarray(T, dtype=float)
        groups = _group(names, variables)
        # check: random mix of predictors from different rows
        rng = np.random.default_rng(0)
        k = min(30, len(both))
        rows = rng.integers(0, len(both), size=(k, len(variables)))
        mixed = pd.DataFrame({v: both[v].iloc[rows[:, j]].to_numpy() for j, v in enumerate(variables)})
        for v in variables:
            if isinstance(both[v].dtype, pd.CategoricalDtype):
                mixed[v] = pd.Categorical(mixed[v], categories=both[v].cat.categories)
        direct = np.asarray(steps.transform(mixed) if len(steps) else mixed, dtype=float)
        gathered = T[rows[:, groups], np.arange(T.shape[1])]
        if not np.allclose(direct, gathered, equal_nan=True):
            return None
    except Exception:  # noqa: BLE001
        return None
    method = ("predict_proba" if model.task != "regression" and hasattr(est, "predict_proba")
              else "decision_function" if model.task != "regression" else "predict")
    use_names = getattr(est, "feature_names_in_", None) is not None
    cols = np.arange(T.shape[1])

    def call(E):
        idx = np.asarray(E, dtype=int)[:, groups]
        Z = T[idx, cols]
        if use_names:
            Z = pd.DataFrame(Z, columns=names)
        return getattr(est, method)(Z)

    n = len(Xs)
    data_s = np.tile(np.arange(n, dtype=float)[:, None], (1, len(variables)))
    data_b = np.tile(np.arange(n, n + len(bg), dtype=float)[:, None], (1, len(variables)))
    return call, data_s, data_b


def _sample(X, n, seed):
    if n is None or len(X) <= n:
        return X
    return X.sample(n=n, random_state=seed)


def shapley_values(
    model,
    X: pd.DataFrame,
    n_samples: int | None = 100,
    background=50,
    class_=None,
    seed: int | None = 42,
    max_evals: int | str = "auto",
    show: bool = True,
    top: int | None = None,
) -> ShapResult:
    """Shapley values (SHAP) of each predictor with the ``shap`` library.

    The Shapley value of a predictor for an observation is what that predictor
    adds to or subtracts from the model output (probability of a class or
    prediction) relative to the mean output: the prediction for the observation
    is the base value plus the sum of the values of all its predictors.

    They can be computed for **every** model (``list_shap_models``):

    * trees, forests and *boosting* (HGB included): ``shap.TreeExplainer``,
      exact and fast, on the model columns; for a factor the values of its
      *dummy* columns are summed;
    * the rest (linear, LDA, QDA, Naive Bayes, K neighbours, SVM, AdaBoost) and
      ensembles of models: permutation method (``shap.PermutationExplainer``),
      which only uses the model's predictions and works directly with the
      original predictors; it is approximate and slower.

    In classification, the probability of the positive class (binary) or of
    each class (multiclass) is explained; if the model does not give
    probabilities (SVM), its decision function. In regression, the prediction.

    Parameters
    ----------
    model : TrainedModel, OptimizationResult or SelectionResult
        Trained model (ensembles from ``model_ensemble`` too).
    X : pandas.DataFrame
        Observations to explain, unpreprocessed (for example, the test sample).
        If it has more than ``n_samples`` rows, a sample is taken.
    n_samples : int or None
        Observations explained (None = all).
    background : int or pandas.DataFrame
        Background data used to "remove" a predictor: a number of rows taken
        from ``X`` or a DataFrame (for example, a sample of the training data).
    class_ : optional
        In multiclass, class shown (by default, the first); all are computed.
    seed : int, default 42
        Seed of the samples and permutations.
    max_evals : int or "auto"
        Permutations only: model evaluations per observation. With ``"auto"``,
        ``10 (2p + 1)`` (ten permutations of the ``p`` predictors, traversed in
        both directions); more evaluations give more precise and slower values.
    show : bool
        Show the table and the importance and beeswarm plots.
    top : int, optional
        Number of predictors in the plots.

    Returns
    -------
    ShapResult
        With ``values``, ``data``, ``base_value``, ``importance``,
        ``plot_importance()``, ``plot_summary()``, ``plot_dependence()`` and
        ``plot_observation()``.
    """
    try:
        import shap
    except ImportError as exc:  # pragma: no cover
        raise ImportError('shapley_values needs the shap library: pip install "ml4legos[explain]"') from exc

    model = _as_model(model)
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a DataFrame with the predictors.")
    variables = _variables(model)
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"X is missing predictors of the model: {missing}.")
    X = X[variables]
    Xs = _sample(X, n_samples, seed)
    bg = background if isinstance(background, pd.DataFrame) else _sample(X, int(background), seed + 1)
    bg = bg[variables]

    pipe, est = model.pipeline, model.estimator
    classes = list(model.classes)
    if model.task == "regression":
        kind_out = "prediction"
    elif hasattr(pipe, "predict_proba"):
        kind_out = "probability"
    else:
        kind_out = "decision"
    use_tree = not model.members and _is_tree(est)

    values = base = None
    explainer_name = "tree"
    if use_tree:
        try:
            steps = transformers(pipe)
            Zs = steps.transform(Xs) if len(steps) else Xs
            Zb = steps.transform(bg) if len(steps) else bg
            cols = _model_columns(model, Zs.shape[1])
            Zs = pd.DataFrame(np.asarray(Zs, dtype=float), columns=cols)
            Zb = pd.DataFrame(np.asarray(Zb, dtype=float), columns=cols)
            mo = "probability" if kind_out == "probability" else "raw"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                expl = shap.TreeExplainer(est, data=Zb, feature_perturbation="interventional",
                                          model_output=mo)
                sv = expl(Zs, check_additivity=False)
            groups = _group(cols, variables)
            vals = np.asarray(sv.values, dtype=float)
            agg = np.zeros((vals.shape[0], len(variables)) + vals.shape[2:])
            for j, g in enumerate(groups):
                agg[:, g] += vals[:, j]
            values, base = agg, np.asarray(sv.base_values, dtype=float)
        except Exception:  # noqa: BLE001 - if TreeExplainer does not support the model, permutations
            values = None
    if values is None:
        explainer_name = "permutation"
        fast = None if model.members else _gather_model(model, Xs, bg, variables)
        if fast is not None:  # column-by-column preprocessing: computed only once
            call, data_s, data_b = fast
        else:
            enc = _Encoder(pd.concat([Xs, bg]))
            data_s, data_b = enc.encode(Xs), enc.encode(bg)
            method = {"probability": "predict_proba", "decision": "decision_function"}.get(kind_out, "predict")

            def call(Z):
                return getattr(pipe, method)(enc.decode(Z))

        def f(Z):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = call(Z)
            return np.asarray(out, dtype=float)

        masker = shap.maskers.Independent(data_b, max_samples=len(data_b))
        expl = shap.PermutationExplainer(f, masker, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # "auto": 10 antithetic permutations of the predictors per observation
            me = 10 * (2 * len(variables) + 1) if max_evals == "auto" else int(max_evals)
            sv = expl(data_s, max_evals=max(me, 2 * len(variables) + 1), silent=True)
        values, base = np.asarray(sv.values, dtype=float), np.asarray(sv.base_values, dtype=float)

    # output being explained
    index = Xs.index
    all_values, base_values = {}, {}
    if values.ndim == 3:  # one output per class
        code_classes = [classes[int(c)] for c in pipe.classes_] if classes else list(range(values.shape[2]))
        for k, lab in enumerate(code_classes):
            all_values[lab] = pd.DataFrame(values[:, :, k], index=index, columns=variables)
            base_values[lab] = float(np.mean(base[..., k]))
        if len(code_classes) == 2:  # binary: the positive class (code 1)
            shown = code_classes[1]
            all_values, base_values = {}, {}
            vdf = pd.DataFrame(values[:, :, 1], index=index, columns=variables)
            bval = float(np.mean(base[..., 1]))
        else:
            shown = class_ if class_ is not None else code_classes[0]
            if shown not in all_values:
                raise ValueError(f"Unknown class: {shown!r}. Classes: {code_classes}.")
            vdf, bval = all_values[shown], base_values[shown]
    else:
        vdf = pd.DataFrame(values, index=index, columns=variables)
        bval = float(np.mean(base))
        shown = model.pos_label if model.task == "binary" else None

    if model.task == "regression":
        output = "prediction"
    elif kind_out == "decision":
        output = "decision function" + (f" ({shown})" if shown is not None and all_values else "")
    else:
        output = f"probability of {shown}"

    if all_values:  # importance: mean over all classes
        mabs = sum(v.abs().mean() for v in all_values.values()) / len(all_values)
    else:
        mabs = vdf.abs().mean()
    mabs = mabs.sort_values(ascending=False, kind="stable")
    total = mabs.sum()
    importance = pd.DataFrame({"Mean |SHAP|": mabs, "Relative (%)": 100 * mabs / total if total > 0 else mabs * 0})
    importance.index.name = "Predictor"
    importance = importance.round(6)
    result = ShapResult(values=vdf, data=Xs.copy(), base_value=bval, importance=importance, output=output,
                        explainer=explainer_name, model=model, all_values=all_values, base_values=base_values)
    if show:
        from .eda import _show_figure, _show_table

        how = ("TreeExplainer (exact), summed over the dummy columns of each factor" if explainer_name == "tree"
               else "permutation explainer (approximate, model-agnostic)")
        print(f"SHAP values of {model.name}: {how}")
        print(f"Explained output: {output}" + (" (importance averaged over all classes)" if all_values else ""))
        print(f"Observations explained: {len(Xs)} | background: {len(bg)} | base value: {bval:.4g}")
        _show_table(importance, "Mean |SHAP value| of each predictor (highest first)")
        _show_figure(result.plot_importance(top), True)
        _show_figure(result.plot_summary(top), True)
    return result
