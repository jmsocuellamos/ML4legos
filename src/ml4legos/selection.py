"""Predictor selection: recursive feature elimination (RFE) and forward selection.

``variable_selection`` starts from a model trained with ``model_train`` (or the
optimised model from ``optimize_model``) and removes, one by one, the predictor
least important to the model, retraining it each time. The importance of each
predictor comes from the model itself:

* absolute value of the coefficients (``coef_``) in linear models;
* feature importances (``feature_importances_``) in trees and their ensembles
  (forests, *boosting*).

That is why the method is only available for models that provide one of the two
(``list_selection_models``). It does not apply to combinations of several models
(voting or *stacking*).

The elimination works with the **original** predictors: when the model carries
the preprocessing inside, the importance of a factor is the sum of that of its
*dummy* columns, and the factor enters or leaves as a whole.

With ``method="forward"`` the predictors are added one by one instead: at each
step, the one that most improves the metric in an inner cross-validation. It
only uses the predictions, so it works with **every** model (nearest neighbours,
QDA, Naive Bayes, SVM with kernel, ensembles...), but it trains many more models.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from ._pipes import NestedPipeline, final_estimator, transformers
from .binary import _context, _fit
from .training import TrainedModel, _class_weight_arg

__all__ = ["SELECTION_METHODS", "SELECTION_RULES", "SelectionResult", "list_selection_models", "variable_selection"]

SELECTION_RULES = {
    "best": "The number of predictors with the best mean of the metric in cross-validation",
    "one_se": "The smallest number of predictors whose mean is within one standard error of the best",
}
"""Reglas para elegir el número de predictoras en ``variable_selection``."""

SELECTION_METHODS = {
    "rfe": "Recursive feature elimination: needs coefficients or feature importances",
    "forward": "Forward selection: adds the predictor that most improves the metric; works with every model",
}
"""Ways of ordering the predictors in ``variable_selection``."""

_ENSEMBLES = ("voting", "stacking", "bagging")


# =========================================================================== utilidades
class _SelectColumns(TransformerMixin, BaseEstimator):
    """First step of the model with selected predictors: keeps those columns.

    In this way the model accepts the full data set (with all the predictors)
    and uses only the selected ones.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(self.columns, dtype=object)
        self.n_features_in_ = len(self.columns)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("The model with selected predictors needs a DataFrame with column names.")
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"Selected predictors are missing: {missing}.")
        return X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def _importance_kind(est) -> str | None:
    """Which importance a trained estimator provides (None if none)."""
    for obj in (est, getattr(est, "estimator_", None)):  # RANSAC stores the model in estimator_
        if obj is None:
            continue
        try:
            if getattr(obj, "feature_importances_", None) is not None:
                return "feature_importances_"
        except Exception:  # noqa: BLE001 - some models raise an error instead of lacking the attribute
            pass
        try:
            if getattr(obj, "coef_", None) is not None:
                return "coef_" if obj is est else "estimator_.coef_"
        except Exception:  # noqa: BLE001
            pass
    return None


_KIND_LABEL = {
    "coef_": "|coefficients|",
    "estimator_.coef_": "|coefficients| of the inlier model",
    "feature_importances_": "feature importances",
}


def _raw_importance(est) -> np.ndarray:
    kind = _importance_kind(est)
    if kind == "feature_importances_":
        obj = est if getattr(est, "feature_importances_", None) is not None else est.estimator_
        return np.asarray(obj.feature_importances_, dtype=float).ravel()
    if kind is None:
        raise ValueError(f"{type(est).__name__} gives neither coefficients nor variable importances.")
    coef = np.asarray(est.coef_ if kind == "coef_" else est.estimator_.coef_, dtype=float)
    if hasattr(coef, "toarray"):
        coef = coef.toarray()
    coef = np.abs(np.atleast_2d(coef))
    return coef.sum(axis=0)  # multiclass: sum over the classes


def _transformed_names(pipe: Pipeline, X: pd.DataFrame, n_out: int) -> list[str]:
    """Names of the columns received by the model."""
    steps = transformers(pipe)
    if len(steps) == 0:
        return list(X.columns)
    try:
        names = list(steps.get_feature_names_out())
        if len(names) == n_out:
            return names
    except Exception:  # noqa: BLE001
        pass
    out = steps.transform(X.iloc[:2])
    if isinstance(out, pd.DataFrame):
        return list(out.columns)
    if out.shape[1] == X.shape[1]:
        return list(X.columns)
    raise ValueError("The preprocessed columns cannot be matched to the original predictors.")


def _group(names: list[str], variables: list[str]) -> np.ndarray:
    """For each preprocessed column, the position of its original predictor."""
    order = sorted(range(len(variables)), key=lambda i: -len(str(variables[i])))
    idx = []
    for n in names:
        n = str(n)
        hit = next((i for i in order if n == str(variables[i])), None)
        if hit is None:
            hit = next((i for i in order if n.startswith(f"{variables[i]}_")), None)
        if hit is None:
            hit = next((i for i in order if n.startswith(f"missingindicator_{variables[i]}")), None)
        if hit is None:
            raise ValueError(f"The preprocessed column '{n}' does not match any original predictor.")
        idx.append(hit)
    return np.asarray(idx)


def _variable_importance(pipe: Pipeline, X: pd.DataFrame, variables: list[str]) -> np.ndarray:
    raw = _raw_importance(final_estimator(pipe))
    names = _transformed_names(pipe, X, len(raw))
    groups = _group(names, variables)
    imp = np.zeros(len(variables))
    np.add.at(imp, groups, raw)
    return imp


def _subset_preprocessor(prep, keep: list[str]):
    """Untrained copy of the preprocessing that only uses the ``keep`` columns."""
    prep = clone(prep)
    keep_set = set(keep)

    def fix(ct: ColumnTransformer):
        new = []
        for name, trans, cols in ct.transformers:
            if isinstance(cols, (list, tuple, np.ndarray, pd.Index)):
                cols = [c for c in cols if c in keep_set]
                if not cols:
                    continue
            new.append((name, trans, cols))
        if not new:
            raise ValueError("Preprocessing leaves no columns.")
        ct.set_params(transformers=new)

    if isinstance(prep, ColumnTransformer):
        fix(prep)
        return prep
    if isinstance(prep, NestedPipeline):
        return NestedPipeline(_subset_preprocessor(prep.pipeline, keep))
    if isinstance(prep, Pipeline):
        for _, step in prep.steps:
            if isinstance(step, ColumnTransformer):
                fix(step)
        return prep
    return prep


def _subset_pipeline(base: Pipeline, keep: list[str]) -> Pipeline:
    steps = []
    for name, step in base.steps:
        if name == "select":
            continue
        if name == "preprocessor":
            step = _subset_preprocessor(step, keep)
        else:
            step = clone(step)
        steps.append((name, step))
    # the class of the pipeline is kept: that of imbalanced-learn allows resampling steps
    return type(base)([("select", _SelectColumns(list(keep)))] + steps)


def _eliminate(base, X, y, sw, variables, min_features, test=None, ctx=None, metric=None):
    """Recursive elimination. Returns the elimination order and, if there is ``test``, the metric by size."""
    current = list(variables)
    removed, scores = [], {}
    while True:
        pipe = _fit(_subset_pipeline(base, current), X, y, sw)
        if test is not None:
            Xte, yte = test
            scores[len(current)] = ctx.score(pipe, Xte, yte, [metric])[metric]
        if len(current) <= min_features:
            break
        imp = _variable_importance(pipe, X[current], current)
        worst = int(np.flatnonzero(imp == imp.min())[-1])  # tie: the last one
        removed.append(current.pop(worst))
    return removed, current, scores


def _forward(base, X, y, sw, variables, ctx, metric, greater, inner_folds, seed, n_jobs=None):
    """Order of the predictors by forward selection with an inner cross-validation."""
    from joblib import Parallel, delayed
    from sklearn.model_selection import KFold, StratifiedKFold

    cls = KFold if ctx.kind == "regression" else StratifiedKFold
    splits = list(cls(n_splits=inner_folds, shuffle=True, random_state=seed).split(X, y))
    left, order = list(variables), []
    while len(left) > 1:
        vals = Parallel(n_jobs=n_jobs)(
            delayed(_cv_subset)(base, X, y, sw, order + [c], tr, te, ctx, metric) for c in left for tr, te in splits)
        mean = np.asarray(vals, dtype=float).reshape(len(left), len(splits)).mean(axis=1)
        mean = np.where(np.isnan(mean), -np.inf if greater else np.inf, mean)
        order.append(left.pop(int(np.argmax(mean) if greater else np.argmin(mean))))
    return order + left


def _fold_forward(base, X, y, sw, variables, min_features, tr, te, ctx, metric, greater, inner_folds, seed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sub = X.iloc[tr].reset_index(drop=True)
        order = _forward(base, sub, y[tr], None if sw is None else sw[tr], variables, ctx, metric,
                         greater, inner_folds, seed)
    return {k: _cv_subset(base, X, y, sw, order[:k], tr, te, ctx, metric)
            for k in range(min_features, len(variables) + 1)}


def _fold_path(base, X, y, sw, variables, min_features, tr, te, ctx, metric):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, scores = _eliminate(base, X.iloc[tr], y[tr], None if sw is None else sw[tr], variables,
                                  min_features, (X.iloc[te], y[te]), ctx, metric)
    return scores


def _cv_subset(base, X, y, sw, keep, tr, te, ctx, metric):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = _fit(_subset_pipeline(base, keep), X.iloc[tr], y[tr], None if sw is None else sw[tr])
        return ctx.score(pipe, X.iloc[te], y[te], [metric])[metric]


# =========================================================================== catalogue
_SUPPORT_CACHE: dict[str, pd.DataFrame] = {}


def list_selection_models(task: str = "classification") -> pd.DataFrame:
    """Catalogue models that ``variable_selection`` (RFE) can be used with.

    The method needs the model to provide an importance for each predictor:
    the coefficients (linear models) or the feature importances (trees,
    forests and *boosting*). Models that provide neither (nearest neighbours,
    SVM with radial kernel, QDA, Naive Bayes, histogram-based *boosting*...)
    do not support RFE selection.

    Parameters
    ----------
    task : {"classification", "regression"}
        Type of problem.

    Returns
    -------
    pandas.DataFrame
        One row per model with ``Model``, ``RFE`` (Yes/No) and ``Importance``
        (which importance measure is used).
    """
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")
    if task in _SUPPORT_CACHE:
        return _SUPPORT_CACHE[task].copy()
    rng = np.random.default_rng(0)
    Xs = pd.DataFrame(rng.normal(size=(60, 3)), columns=["a", "b", "c"])
    if task == "regression":
        from .regression import _REG_MODELS as registry

        ys = Xs["a"].to_numpy() + rng.normal(scale=0.5, size=60)
    else:
        from .binary import _MODELS as registry

        ys = (Xs["a"] + rng.normal(scale=0.5, size=60) > 0).astype(int).to_numpy()
    rows = []
    for mid, spec in registry.items():
        kind = None
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est = spec.factory(0)
                if "verbose" in est.get_params() and type(est).__module__.startswith("lightgbm"):
                    est.set_params(verbose=-1)
                kind = _importance_kind(est.fit(Xs, ys))
        except Exception:  # noqa: BLE001
            kind = None
        rows.append({"ID": mid, "Model": spec.name, "RFE": "Yes" if kind else "No",
                     "Importance": _KIND_LABEL.get(kind, "-")})
    table = pd.DataFrame(rows).set_index("ID")
    _SUPPORT_CACHE[task] = table
    return table.copy()


# =========================================================================== resultado
@dataclass
class SelectionResult:
    """Result of ``variable_selection``.

    Attributes
    ----------
    selected : list of str
        Selected predictors, from most to least relevant.
    model : TrainedModel
        Model trained on the whole training sample with only the selected
        predictors. It accepts the full data set (it keeps the selected ones),
        so it can be used directly in ``predict_model``, ``evaluate_predict``,
        ``cv_models`` and ``optimize_model``.
    table : pandas.DataFrame
        Evolution of the metric as the predictors are added in order of
        relevance: ``Predictor`` (the one added), ``N`` (number of predictors),
        ``Mean``, ``SD``, ``Lower``, ``Upper`` and ``Selected``.
    comparison : pandas.DataFrame
        Cross-validation metric (same folds) of the model with all the
        predictors and with the selected ones.
    metrics : pandas.DataFrame
        All the metrics on the training sample for both models.
    ranking : pandas.Series
        Position of each predictor (1 = the most relevant, the last to be removed).
    importance : pandas.Series
        Importance of each predictor in the model with all of them
        (normalised to sum to 1).
    folds : pandas.DataFrame
        Value of the metric in each fold for each number of predictors.
    metric : str
        Metric used.
    rule : str
        Rule for choosing the number of predictors.
    importance_type : str
        Importance measure of the model.
    method : str
        ``"rfe"`` or ``"forward"``.
    """

    selected: list
    model: TrainedModel
    table: pd.DataFrame
    comparison: pd.DataFrame
    metrics: pd.DataFrame
    ranking: pd.Series
    importance: pd.Series
    folds: pd.DataFrame
    metric: str
    rule: str
    importance_type: str
    base: TrainedModel = field(repr=False, default=None)
    confidence: float = 0.95
    greater_is_better: bool = True
    method: str = "rfe"

    @property
    def n_selected(self) -> int:
        """Number of selected predictors."""
        return len(self.selected)

    def plot(self, ax=None):
        """Evolution of the metric as the predictors are added in order of relevance.

        Each point is the cross-validation mean with its confidence interval;
        the band marks the interval of the model with all the predictors and
        the vertical line, the chosen number of predictors.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        t = self.table
        if ax is None:
            _, ax = plt.subplots(figsize=(max(7, 0.55 * len(t) + 3), 4.6))
        x = t["N"].to_numpy()
        allrow = t.iloc[-1]
        ax.axhspan(allrow["Lower"], allrow["Upper"], color="#deebf7", zorder=0,
                   label=f"All predictors ({self.confidence:.0%} CI)")
        ax.fill_between(x, t["Lower"], t["Upper"], color="#9ecae1", alpha=0.5, zorder=1,
                        label=f"{self.confidence:.0%} CI")
        ax.plot(x, t["Mean"], "-o", color="#08519c", markersize=5, zorder=3, label="Mean")
        ax.axvline(self.n_selected, color="#3182bd", ls="--", lw=1.4, zorder=2,
                   label=f"Selected: {self.n_selected} predictors")
        ax.set_xticks(x, [f"+ {p}" for p in t["Predictor"]], rotation=45, ha="right")
        ax.set_xlabel("Predictors added in order of relevance")
        ax.set_ylabel(self.metric)
        ax.set_title(f"{self.metric} by number of predictors ({'RFE' if self.method == 'rfe' else 'forward selection'}, {self.base.name if self.base else ''})")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        fig = ax.figure
        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return f"SelectionResult({self.n_selected} predictors: {self.selected})"

    def _repr_html_(self) -> str:
        return f"<p><b>{self.n_selected} selected predictors</b>: {', '.join(map(str, self.selected))}</p>" \
            + self.table._repr_html_()


# =========================================================================== variable_selection
def variable_selection(
    model,
    X: pd.DataFrame,
    y,
    metric: str | None = None,
    rule: str = "best",
    min_features: int = 1,
    folds: int = 10,
    seed: int | None = None,
    confidence: float = 0.95,
    n_jobs: int | None = None,
    show: bool = True,
    method: str = "rfe",
    inner_folds: int = 5,
) -> SelectionResult:
    """Select predictors by recursive elimination or forward selection with cross-validation.

    With ``method="rfe"`` (recursive feature elimination), a simple (``model_train``) or optimised (``optimize_model``) model,
    never a combination of models, and always with the training sample:

    1. In each cross-validation fold the model is trained with all the
       predictors, the least important one is removed, the model is retrained,
       and so on down to ``min_features``; each model is evaluated on the
       held-out part of the fold.
    2. The mean of the metric over the folds for each number of predictors
       decides how many are selected (``rule``).
    3. The same elimination with the whole training sample gives the order of
       relevance of the predictors: the most relevant ones are selected.
    4. The model with all the predictors and the model with the selected ones
       are compared on the same folds, and the latter is trained on the whole
       sample.

    The importance of each predictor is the absolute value of its coefficients
    or its importance in the model (see ``list_selection_models``); for a factor
    with several *dummy* columns they are summed, and the factor enters or leaves
    as a whole.

    With ``method="forward"`` the predictors are added instead of removed: at
    each step enters the one that most improves the mean of the metric in a
    cross-validation with ``inner_folds`` folds, done only with the training part
    of each outer fold. It works with every model, also with ensembles, but
    with ``p`` predictors it trains about ``folds * inner_folds * p**2 / 2`` models.

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Model from ``model_train`` or result of ``optimize_model`` (the optimised
        model is used). With ``"rfe"`` it must provide coefficients or importances.
    X : pandas.DataFrame
        Training predictors the model was trained with (unpreprocessed if the
        model carries its own preprocessing).
    y : array-like
        Training response.
    metric : str, optional
        Metric that decides the number of predictors. By default Recall for
        binary, Balanced Accuracy for multiclass and SMAPE for regression.
    rule : {"best", "one_se"}
        ``"best"``: the number of predictors with the best mean.
        ``"one_se"``: the smallest number whose mean is within one standard
        error of the best (a simpler model, almost as good).
    min_features : int
        Minimum number of predictors.
    folds : int
        Cross-validation folds.
    seed : int, optional
        Seed of the folds. By default, the model's seed (42 if it had none).
    confidence : float
        Level of the confidence intervals.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show the tables and the plot.
    method : {"rfe", "forward"}
        How the predictors are ordered (``SELECTION_METHODS``).
    inner_folds : int
        ``"forward"`` only: folds of the inner cross-validation.

    Returns
    -------
    SelectionResult
        With ``selected`` (selected predictors), ``model`` (model trained with
        them), ``table`` (evolution of the metric), ``comparison`` and
        ``metrics`` (all predictors vs. the selected ones), ``ranking``,
        ``importance`` and ``plot()``.
    """
    from .tuning import OptimizationResult

    if isinstance(model, OptimizationResult):
        model = model.model
    if not isinstance(model, TrainedModel):
        raise ValueError("model must be the result of model_train or optimize_model.")
    task = "regression" if model.task == "regression" else "classification"
    if method not in SELECTION_METHODS:
        raise ValueError(f"method must be one of {list(SELECTION_METHODS)}.")
    if int(inner_folds) < 2:
        raise ValueError("inner_folds must be at least 2.")
    if model.members and any(m.has_preprocessor for m in model.members) and "preprocessor" not in model.pipeline.named_steps:
        raise ValueError(
            "Predictor selection does not apply to model ensembles whose members carry their own "
            "preprocessing: use a single model from model_train or the tuned one from optimize_model.")
    if method == "rfe" and (model.members or model.id in _ENSEMBLES):
        raise ValueError(
            "Predictor selection by RFE does not apply to model ensembles (voting, stacking or bagging): "
            "use method='forward' or a single model.")
    kind = _importance_kind(model.estimator)
    if method == "rfe" and kind is None:
        avail = list_selection_models(task)
        yes = list(avail.index[avail["RFE"] == "Yes"])
        raise ValueError(
            f"{model.name} gives neither coefficients nor variable importances, so it does not support RFE. "
            f"Models that support it: {yes}. For this model use method='forward'.")
    if rule not in SELECTION_RULES:
        raise ValueError(f"rule must be one of {list(SELECTION_RULES)}.")
    if int(folds) < 2:
        raise ValueError("folds must be at least 2.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    folds = int(folds)
    seed = (model.seed if model.seed is not None else 42) if seed is None else seed

    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a DataFrame with the predictor names.")
    # predictors: those used by the model (if it already was a model with selection, the starting ones)
    base = model.unfitted()
    if "select" in base.named_steps:
        variables = list(base.named_steps["select"].columns)
    else:
        variables = list(X.columns)
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"X is missing predictors of the model: {missing}.")
    if not 1 <= int(min_features) < len(variables):
        raise ValueError(f"min_features must be between 1 and {len(variables) - 1}.")
    min_features = int(min_features)

    ctx = _context(X[variables], y, task, model.pos_label, True if model.has_preprocessor else None,
                   _class_weight_arg(model), folds)
    if model.task != ctx.kind:
        raise ValueError(f"{model.name} was trained for a {model.task} problem; these data are {ctx.kind}.")
    if model.classes and list(model.classes) != list(ctx.classes):
        raise ValueError("The classes of y do not match those of the model: use the same training data.")
    metric = ctx.resolve(metric or ctx.default_metric())
    spec = ctx.spec(metric)
    greater = spec.greater_is_better
    sw = ctx.sw_all if model.weighting == "sample_weight" else None
    Xc, yc = ctx.X, ctx.y
    splits = ctx.splitter(folds, seed)
    for key, val in base.named_steps["model"].get_params(deep=True).items():
        if key.split("__")[-1] in ("random_state", "random_seed") and val is None:
            base.set_params(**{f"model__{key}": seed})

    from joblib import Parallel, delayed

    start = time.perf_counter()
    # 1. recursive elimination within each fold
    if method == "forward":
        paths = Parallel(n_jobs=n_jobs)(
            delayed(_fold_forward)(base, Xc, yc, sw, variables, min_features, tr, te, ctx, metric, greater,
                                   int(inner_folds), seed) for tr, te in splits)
    else:
        paths = Parallel(n_jobs=n_jobs)(
            delayed(_fold_path)(base, Xc, yc, sw, variables, min_features, tr, te, ctx, metric)
            for tr, te in splits)
    sizes = list(range(min_features, len(variables) + 1))
    folds_df = pd.DataFrame({f"Fold {i}": [p.get(n, np.nan) for n in sizes] for i, p in enumerate(paths, 1)},
                            index=pd.Index(sizes, name="N"))
    mean, sd = folds_df.mean(axis=1), folds_df.std(axis=1, ddof=1)
    k = folds_df.count(axis=1)
    half = stats.t.ppf(0.5 + confidence / 2, np.maximum(k - 1, 1)) * sd / np.sqrt(k)
    lower, upper = mean - half, mean + half
    if spec.bounds is not None:
        lower, upper = lower.clip(*spec.bounds), upper.clip(*spec.bounds)

    # 2. number of predictors
    if mean.isna().all():
        raise RuntimeError(f"Could not compute {metric} with this model.")
    best_n = int(mean.idxmax() if greater else mean.idxmin())
    if rule == "one_se":
        se = sd[best_n] / np.sqrt(k[best_n])
        ok = mean >= mean[best_n] - se if greater else mean <= mean[best_n] + se
        n_sel = int(min(ok[ok].index))
    else:
        n_sel = best_n

    # 3. relevance order with the whole sample
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "forward":
            removed = []
            last = _forward(base, Xc, yc, sw, variables, ctx, metric, greater, int(inner_folds), seed, n_jobs)
        else:
            removed, last, _ = _eliminate(base, Xc, yc, sw, variables, min_features)
        full_pipe = _fit(_subset_pipeline(base, variables), Xc, yc, sw)
        imp_all = (np.full(len(variables), np.nan) if kind is None
                   else _variable_importance(full_pipe, Xc[variables], variables))
    if method == "rfe" and len(last) > 1:  # those remaining at the end, ordered by importance
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_last = _fit(_subset_pipeline(base, last), Xc, yc, sw)
            imp_last = _variable_importance(p_last, Xc[last], last)
        last = [last[i] for i in np.argsort(-imp_last, kind="stable")]
    order = last + removed[::-1]  # from most to least relevant
    selected = order[:n_sel]
    ranking = pd.Series(range(1, len(order) + 1), index=pd.Index(order, name="Predictor"), name="Rank")
    total = imp_all.sum()
    importance = pd.Series(imp_all / total if total > 0 else imp_all, index=pd.Index(variables, name="Predictor"),
                           name="Importance").loc[order].round(4)

    # table: predictors added in order of relevance
    rows = []
    for n in sizes:
        added = order[n - 1] if n > min_features else ", ".join(map(str, order[:min_features]))
        rows.append({"Predictor": added, "N": n, "Mean": mean[n], "SD": sd[n], "Lower": lower[n],
                     "Upper": upper[n], "Selected": "*" if n == n_sel else ""})
    table = pd.DataFrame(rows, index=pd.Index(range(1, len(rows) + 1), name="Step")).round(4)
    path_time = time.perf_counter() - start

    # 4. comparison with the same folds and final model
    vals, times = {}, {}
    for key, keep in (("all", variables), ("selected", selected)):
        t0 = time.perf_counter()
        vals[key] = Parallel(n_jobs=n_jobs)(
            delayed(_cv_subset)(base, Xc, yc, sw, keep, tr, te, ctx, metric) for tr, te in splits)
        times[key] = round(time.perf_counter() - t0, 2)
    cvf = pd.DataFrame(vals, index=[f"Fold {i}" for i in range(1, folds + 1)]).T
    cm, cs, ck = cvf.mean(axis=1), cvf.std(axis=1, ddof=1), cvf.count(axis=1)
    ch = stats.t.ppf(0.5 + confidence / 2, np.maximum(ck - 1, 1)) * cs / np.sqrt(ck)
    clo, cup = cm - ch, cm + ch
    if spec.bounds is not None:
        clo, cup = clo.clip(*spec.bounds), cup.clip(*spec.bounds)
    names = {"all": f"{model.name} (all predictors)", "selected": f"{model.name} (selected predictors)"}
    npred = {"all": len(variables), "selected": len(selected)}
    comparison = pd.DataFrame({"Model": [names[i] for i in cvf.index], "Predictors": pd.Series(npred),
                               "Mean": cm, "SD": cs, "Lower": clo, "Upper": cup, "Folds": ck,
                               "Time (s)": pd.Series(times)}).round(4)
    comparison.index.name = "ID"

    metric_names = [c for c in model.metrics.columns if c not in ("Model", "Time (s)")] or list(ctx.store)
    mrows, fitted_sel = [], None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for key, keep in (("all", variables), ("selected", selected)):
            t0 = time.perf_counter()
            fitted = full_pipe if key == "all" else _fit(_subset_pipeline(base, keep), Xc, yc, sw)
            el = time.perf_counter() - t0
            if key == "selected":
                fitted_sel, sel_time = fitted, el
            mrows.append({"ID": key, "Model": names[key], "Predictors": len(keep),
                          **ctx.score(fitted, Xc, yc, metric_names)})
    metrics = pd.DataFrame(mrows).set_index("ID").round(4)

    mtable = pd.DataFrame([{"ID": model.id, "Model": names["selected"],
                            **metrics.loc["selected"].drop(["Model", "Predictors"]).to_dict(),
                            "Time (s)": round(sel_time, 2)}]).set_index("ID").round(4)
    sel_model = replace(model, name=names["selected"], pipeline=fitted_sel, metrics=mtable, seed=seed,
                        base_id=model.base_id or model.id)
    result = SelectionResult(
        selected=selected, model=sel_model, table=table, comparison=comparison, metrics=metrics,
        ranking=ranking, importance=importance, folds=folds_df.round(4), metric=metric, rule=rule,
        importance_type=_KIND_LABEL.get(kind, "none"), base=model, confidence=confidence, greater_is_better=greater,
        method=method,
    )
    if show:
        _show_selection(result, ctx, folds, path_time, task)
    return result


def _show_selection(res: SelectionResult, ctx, folds, path_time, task):
    from .eda import _show_figure, _show_table

    cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
    ctx.header(res.metric, f"{cvname} on the training sample (n = {len(ctx.y)})", res.base.weighting, res.base.balance)
    if res.method == "forward":
        print(f"Method: forward selection with {res.base.name}; at each step enters the predictor that most "
              f"improves {res.metric} in an inner cross-validation (available for every model)")
    else:
        print(f"Method: recursive feature elimination (RFE) with {res.base.name}; "
              f"importance = {res.importance_type}"
              + (" (summed over the dummy columns of each factor)" if res.base.has_preprocessor else ""))
        avail = list_selection_models(task)
        yes = [f"{i}" for i in avail.index[avail["RFE"] == "Yes"]]
        no = [f"{i}" for i in avail.index[avail["RFE"] == "No"]]
        print(f"RFE available for: {', '.join(yes)}")
        print(f"RFE not available for: {', '.join(no) or '-'} (no coefficients or feature importances); "
              "never for ensembles (voting, stacking)")
    rule = "best mean" if res.rule == "best" else "fewest predictors within one SE of the best mean"
    print(f"{'Selection' if res.method == 'forward' else 'Elimination'} path computed in {path_time:.1f} s; rule: {rule}")
    _show_table(res.table, f"{res.metric} as predictors are added in order of relevance "
                           f"({res.confidence:.0%} CI over {folds} folds; * = selected)")
    print(f"\nSelected predictors ({res.n_selected} of {len(res.ranking)}): {', '.join(map(str, res.selected))}")
    _show_table(res.comparison, f"{res.metric}: all predictors vs selected predictors "
                                f"(same {folds} folds, {res.confidence:.0%} CI)")
    _show_table(res.metrics, "All metrics on the training sample")
    _show_figure(res.plot(), True)
