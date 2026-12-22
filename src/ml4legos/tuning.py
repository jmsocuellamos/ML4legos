"""Hyperparameter optimisation of a trained model.

``optimize_model`` takes a model from ``model_train`` (or ``model_ensemble``), searches
for the hyperparameters that improve the chosen metric by cross-validation with
the same training sample and returns a table comparing the untuned model with the
optimised one, the hyperparameters found and the optimised model already trained.

Search methods (``method=``):

* ``"random"``: random search (``RandomizedSearchCV``), ``n_iter`` random
  combinations from the space. Default method.
* ``"grid"``: grid search, every combination of the values given.
* ``"halving"``: random search by successive halving
  (``HalvingRandomSearchCV``). Many combinations with little data and only the
  best ones with all of it.
* ``"bayes"``: Bayesian optimisation with Optuna (TPE sampler): each
  combination is chosen from the results of the previous ones. Requires
  ``pip install ml4legos[tuning]``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

from .binary import _context, _cv_fold, _fit
from .training import TrainedModel, _class_weight_arg, _show

__all__ = [
    "SEARCH_METHODS",
    "OptimizationResult",
    "list_search_spaces",
    "optimize_model",
    "search_space",
]

SEARCH_METHODS = {
    "random": "Random search (RandomizedSearchCV): n_iter random combinations",
    "grid": "Grid search: every combination of the values",
    "halving": "Random search by successive halving (HalvingRandomSearchCV)",
    "bayes": "Bayesian optimization with Optuna (TPE): n_iter combinations chosen from the previous ones",
}
"""Métodos de búsqueda disponibles en ``optimize_model``."""

LOG = "log"

# Default spaces. Format of each hyperparameter:
#   (min, max)          uniform interval (integer if both ends are integers)
#   (min, max, "log")   interval on a logarithmic scale
#   [v1, v2, ...]       specific values (categorical)
_TREE = {"max_depth": (2, 20), "min_samples_leaf": (1, 50)}
_FOREST = {"n_estimators": (100, 500), "max_depth": (3, 30), "min_samples_leaf": (1, 20),
           "max_features": ["sqrt", "log2", 0.3, 0.5, 0.7]}
_GB = {"n_estimators": (50, 500), "learning_rate": (0.01, 0.3, LOG), "max_depth": (2, 8),
       "subsample": (0.5, 1.0)}
_HGB = {"max_iter": (50, 500), "learning_rate": (0.01, 0.3, LOG), "max_leaf_nodes": (15, 127),
        "min_samples_leaf": (5, 100), "l2_regularization": (1e-6, 10.0, LOG)}
_XGB = {"n_estimators": (50, 500), "learning_rate": (0.01, 0.3, LOG), "max_depth": (2, 10),
        "subsample": (0.5, 1.0), "colsample_bytree": (0.5, 1.0), "min_child_weight": (1, 10)}
_LGBM = {"n_estimators": (50, 500), "learning_rate": (0.01, 0.3, LOG), "num_leaves": (15, 127),
         "min_child_samples": (5, 100), "subsample": (0.5, 1.0), "subsample_freq": [1],
         "colsample_bytree": (0.5, 1.0)}
_CAT = {"iterations": (100, 1000), "learning_rate": (0.01, 0.3, LOG), "depth": (4, 10),
        "l2_leaf_reg": (1.0, 10.0, LOG)}
_KNN = {"n_neighbors": (1, 50), "weights": ["uniform", "distance"], "p": [1, 2, 3, 4, 5]}

_SPACES = {
    "classification": {
        "ridge": {"C": (1e-3, 1e3, LOG)},
        "lasso": {"C": (1e-3, 1e3, LOG)},
        "enet": {"C": (1e-3, 1e3, LOG), "l1_ratio": (0.0, 1.0)},
        "lda": {"solver": ["lsqr", "eigen"], "shrinkage": (0.0, 1.0)},
        "qda": {"reg_param": (0.0, 1.0)},
        "rda": {"lam": (0.0, 1.0), "gamma": (0.0, 1.0)},
        "bag": {"n_estimators": (50, 300), "max_samples": (0.3, 1.0), "max_features": (0.3, 1.0)},
        "nb": {"var_smoothing": (1e-12, 1e-2, LOG)},
        "knn": _KNN,
        "svm_linear": {"C": (1e-3, 1e2, LOG)},
        "svm_rbf": {"C": (1e-2, 1e3, LOG), "gamma": (1e-4, 10.0, LOG)},
        "dt": {**_TREE, "criterion": ["gini", "entropy"]},
        "rf": _FOREST,
        "et": _FOREST,
        "ada": {"n_estimators": (50, 500), "learning_rate": (0.01, 2.0, LOG)},
        "gbc": _GB,
        "hgb": _HGB,
        "xgboost": _XGB,
        "lightgbm": _LGBM,
        "catboost": _CAT,
    },
    "regression": {
        "bag": {"n_estimators": (50, 300), "max_samples": (0.3, 1.0), "max_features": (0.3, 1.0)},
        "ridge": {"alpha": (1e-3, 1e3, LOG)},
        "lasso": {"alpha": (1e-4, 1e2, LOG)},
        "enet": {"alpha": (1e-4, 1e2, LOG), "l1_ratio": (0.0, 1.0)},
        "ransac": {"min_samples": (0.1, 1.0)},
        "knn": _KNN,
        "svr_linear": {"C": (1e-3, 1e3, LOG)},
        "svr_rbf": {"C": (1e-2, 1e5, LOG), "gamma": (1e-4, 10.0, LOG)},
        "dt": {**_TREE, "criterion": ["squared_error", "friedman_mse", "absolute_error"]},
        "rf": _FOREST,
        "et": _FOREST,
        "ada": {"n_estimators": (50, 500), "learning_rate": (0.01, 2.0, LOG),
                "loss": ["linear", "square", "exponential"]},
        "gbr": _GB,
        "hgb": _HGB,
        "xgboost": _XGB,
        "lightgbm": _LGBM,
        "catboost": _CAT,
    },
}


def _group(task: str) -> str:
    return "regression" if task == "regression" else "classification"


def search_space(model_id: str, task: str = "classification") -> dict:
    """Default search space of a catalogue model.

    Parameters
    ----------
    model_id : str
        Model identifier (for example ``"rf"``).
    task : {"classification", "binary", "multiclass", "regression"}
        Type of problem.

    Returns
    -------
    dict
        Hyperparameter -> ``(min, max)``, ``(min, max, "log")`` or list of values.
        It can be copied, modified and passed to ``optimize_model(params=...)``.
    """
    spaces = _SPACES[_group(task)]
    if model_id not in spaces:
        if model_id == "lr":
            raise ValueError("Unpenalized linear/logistic regression has no hyperparameters to "
                             "tune; use ridge, lasso or enet.")
        raise ValueError(f"There is no default search space for {model_id!r}: set it with params=.")
    return {k: (list(v) if isinstance(v, list) else v) for k, v in spaces[model_id].items()}


def list_search_spaces(task: str = "classification") -> pd.DataFrame:
    """Table with the default search spaces of the catalogue.

    Parameters
    ----------
    task : {"classification", "regression"}
        Type of problem.

    Returns
    -------
    pandas.DataFrame
        One row per model and hyperparameter: type, interval (or list of
        values) explored by the search, and scale.
    """
    rows = []
    for mid, space in _SPACES[_group(task)].items():
        for p, spec in space.items():
            kind, lo, hi, log, values = _parse(p, spec)
            rows.append({"ID": mid, "Hyperparameter": p, "Type": kind,
                         "Range": values if kind == "cat" else f"[{lo}, {hi}]",
                         "Scale": "log" if log else ("" if kind == "cat" else "linear")})
    return pd.DataFrame(rows).set_index("ID")


# =========================================================================== espacios
def _parse(name, spec):
    """Return (type, min, max, log, values) of a hyperparameter."""
    if isinstance(spec, list):
        if not spec:
            raise ValueError(f"{name}: the list of values is empty.")
        return "cat", None, None, False, list(spec)
    if isinstance(spec, tuple) and len(spec) in (2, 3):
        lo, hi = spec[0], spec[1]
        log = len(spec) == 3 and spec[2] == LOG
        if len(spec) == 3 and not log:
            raise ValueError(f"{name}: the third element can only be 'log'.")
        if not (np.isscalar(lo) and np.isscalar(hi)) or lo >= hi:
            raise ValueError(f"{name}: the interval {spec} is not valid (min < max).")
        if log and lo <= 0:
            raise ValueError(f"{name}: the log scale needs min > 0.")
        is_int = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in (lo, hi))
        return ("int" if is_int else "float"), lo, hi, log, None
    if hasattr(spec, "rvs"):
        return "dist", None, None, False, spec
    raise ValueError(f"{name}: use (min, max), (min, max, 'log'), a list of values or a "
                     "scipy.stats distribution.")


def _distribution(name, spec):
    kind, lo, hi, log, values = _parse(name, spec)
    if kind in ("cat", "dist"):
        return values
    if kind == "int":
        return stats.randint(lo, hi + 1) if not log else sorted(
            {int(round(v)) for v in np.geomspace(lo, hi, 50)})
    return stats.loguniform(lo, hi) if log else stats.uniform(lo, hi - lo)


def _grid_values(name, spec, points=5):
    """Values of a hyperparameter in a grid: an interval gives ``points`` equally spaced values."""
    kind, lo, hi, log, values = _parse(name, spec)
    if kind == "cat":
        return values
    if kind == "dist":
        raise ValueError(f"{name}: grid search needs lists or intervals, not distributions.")
    v = np.geomspace(lo, hi, points) if log else np.linspace(lo, hi, points)
    return list(dict.fromkeys(int(round(x)) for x in v)) if kind == "int" else [float(x) for x in v]


_MAX_GRID = 1000  # combinations of a default space


def _suggest(trial, name, spec):
    kind, lo, hi, log, values = _parse(name, spec)
    if kind == "cat":
        return trial.suggest_categorical(name, values)
    if kind == "int":
        return trial.suggest_int(name, int(lo), int(hi), log=log)
    if kind == "float":
        return trial.suggest_float(name, float(lo), float(hi), log=log)
    raise ValueError(f"{name}: Bayesian search needs intervals or lists, not distributions.")


# =========================================================================== resultado
@dataclass
class OptimizationResult:
    """Result of ``optimize_model``.

    Attributes
    ----------
    table : pandas.DataFrame
        Cross-validation comparison of the untuned and the optimised model:
        mean, SD and confidence interval of the metric.
    params : dict
        Optimal hyperparameters (scikit-learn names, without prefix). They can be
        passed to ``model_train(..., params=params)`` to train the optimised model.
    hyperparameters : pandas.DataFrame
        Value of each optimised hyperparameter in the starting model and in the optimum.
    model : TrainedModel
        Optimised model, trained on the whole training sample.
    base : TrainedModel
        Starting model.
    search : pandas.DataFrame
        Combinations tried, in search order, with their cross-validation mean
        of the metric (sorted from best to worst in ``search_table()``).
    metric : str
        Optimised metric.
    method : str
        Search method.
    folds : pandas.DataFrame
        Value of the metric in each fold for both models.
    improved : bool
        Whether the optimised model improves the mean of the starting model.
    search_time : float
        Duration of the search in seconds.
    """

    table: pd.DataFrame
    params: dict
    hyperparameters: pd.DataFrame
    model: TrainedModel
    base: TrainedModel
    search: pd.DataFrame
    metric: str
    method: str
    folds: pd.DataFrame
    improved: bool
    search_time: float = 0.0
    greater_is_better: bool = True
    confidence: float = 0.95

    def search_table(self, n: int | None = None) -> pd.DataFrame:
        """Table of the combinations tried, from best to worst.

        Parameters
        ----------
        n : int, optional
            Number of rows (the ``n`` best). All by default.

        Returns
        -------
        pandas.DataFrame
            One row per combination with the model, the mean and SD of the metric
            in cross-validation and the hyperparameter values. Sorted from best
            to worst (largest to smallest if higher is better, like Recall;
            smallest to largest if it is an error, like SMAPE). In successive
            halving, the combinations evaluated with more data come first.
        """
        return _search_table(self.search, self.base.name, self.metric, self.greater_is_better, n)

    def plot(self, row: str | None = None, column: str | None = None, ax=None):
        """Heat map of the search for two hyperparameters (one curve if there is only one).

        Each cell is the best cross-validation mean among the combinations with
        those values; the box marks the best one. It is meant for a grid search
        (``method="grid"``) or for lists of values: with random values, up to 12
        intervals per hyperparameter are used.

        Parameters
        ----------
        row, column : str, optional
            Hyperparameters of the rows and of the columns. By default, the first two.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        names = [c for c in self.search.columns if c not in ("Mean", "SD", "Samples", "Round")]
        for n in (row, column):
            if n is not None and n not in names:
                raise ValueError(f"{n!r} is not an optimised hyperparameter: {names}.")
        d = self.search
        if "Round" in d:
            d = d[d["Round"] == d["Round"].max()]
        d = d.dropna(subset=["Mean"])
        best = "max" if self.greater_is_better else "min"
        if len(names) == 1 or (row is not None and row == column):
            c = row or names[0]
            s = d.groupby(c)["Mean"].agg(best)
            if ax is None:
                _, ax = plt.subplots(figsize=(6.6, 3.8))
            x = s.index.to_numpy() if pd.api.types.is_numeric_dtype(s.index) else np.arange(len(s))
            ax.plot(x, s.to_numpy(), "o-", color="#08519c")
            b = int(np.argmax(s.to_numpy()) if self.greater_is_better else np.argmin(s.to_numpy()))
            ax.scatter(x[b], s.iloc[b], s=130, facecolor="none", edgecolor="#dc2626", lw=2, zorder=5,
                       label=f"best: {c} = {_fmt(_py(s.index[b]))}")
            if not pd.api.types.is_numeric_dtype(s.index):
                ax.set_xticks(x, [str(v) for v in s.index])
            elif len(x) > 2 and x.min() > 0 and x.max() / x.min() > 50:
                ax.set_xscale("log")
            ax.set_xlabel(c)
            ax.set_ylabel(f"{self.metric} (CV mean)")
            ax.set_title(f"Search: {self.base.name}")
            ax.legend(fontsize=9)
            ax.figure.tight_layout()
            return ax.figure
        row = row or next(n for n in names if n != column)
        column = column or next(n for n in names if n != row)

        def binned(s):
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 12:
                positive = s.min() > 0 and s.max() / s.min() > 50
                edges = (np.geomspace if positive else np.linspace)(s.min(), s.max(), 13)
                k = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, 11)
                return (np.sqrt(edges[k] * edges[k + 1]) if positive else (edges[k] + edges[k + 1]) / 2)
            return s.to_numpy()

        t = pd.DataFrame({"r": binned(d[row]), "c": binned(d[column]), "v": d["Mean"].to_numpy()})
        T = t.dropna().pivot_table(index="r", columns="c", values="v", aggfunc=best)
        M = T.to_numpy(dtype=float)
        if ax is None:
            _, ax = plt.subplots(figsize=(min(0.72 * T.shape[1] + 2.6, 12), min(0.45 * T.shape[0] + 1.8, 9)))
        im = ax.imshow(M, cmap="Blues" if self.greater_is_better else "Blues_r", aspect="auto")
        lo, hi = np.nanmin(M), np.nanmax(M)
        if M.size <= 150:
            for i, j in np.argwhere(np.isfinite(M)):
                dark = (M[i, j] - lo) / (hi - lo if hi > lo else 1)
                dark = dark if self.greater_is_better else 1 - dark
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=8,
                        color="white" if dark > 0.6 else "#08306b")
        i, j = np.unravel_index(np.nanargmax(M) if self.greater_is_better else np.nanargmin(M), M.shape)
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#dc2626", lw=3))
        ax.set_xticks(range(T.shape[1]), [str(_fmt(_py(v))) for v in T.columns],
                      rotation=45 if T.shape[1] > 6 else 0)
        ax.set_yticks(range(T.shape[0]), [str(_fmt(_py(v))) for v in T.index])
        ax.set_xlabel(column)
        ax.set_ylabel(row)
        ax.set_title(f"Search: {self.metric}, CV mean (red box = best)", fontsize=10.5)
        ax.figure.colorbar(im, ax=ax, label=self.metric)
        ax.figure.tight_layout()
        return ax.figure

    def __repr__(self) -> str:
        return f"OptimizationResult({self.metric!r}, method={self.method!r})\n{self.table!r}"

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


# =========================================================================== optimize_model
def _scorer(ctx, metric, sign):
    def score(estimator, X, y):
        v = ctx.score(estimator, X, y, [metric])[metric]
        return np.nan if v is None or np.isnan(v) else sign * v
    return score


def optimize_model(
    model: TrainedModel,
    X: pd.DataFrame,
    y,
    method: str = "random",
    metric: str | None = None,
    params: dict | list[dict] | None = None,
    n_iter: int = 50,
    folds: int = 10,
    seed: int | None = None,
    confidence: float = 0.95,
    n_jobs: int | None = None,
    timeout: float | None = None,
    show: bool = True,
    show_top: int = 10,
) -> OptimizationResult:
    """Optimise the hyperparameters of a trained model by cross-validation.

    The search uses the same data the model was trained with (``X``, ``y``), the
    same preprocessing, the same class weights and the same folds for every
    combination. At the end the starting and the optimised model are evaluated
    on those folds and the optimised one is trained on the whole sample.

    Parameters
    ----------
    model : TrainedModel
        Model from ``model_train`` (or ``model_ensemble``, giving ``params``).
    X : pandas.DataFrame
        Predictors the model was trained with (unpreprocessed if the model
        carries its own preprocessing).
    y : array-like
        Training response.
    method : {"random", "grid", "halving", "bayes"}
        Search method (``SEARCH_METHODS``). ``"random"`` by default.
    metric : str, optional
        Metric to optimise. By default, that of ``cv_models``: Recall for
        binary, Balanced Accuracy for multiclass and SMAPE for regression.
    params : dict or list of dict, optional
        Search space: hyperparameter -> ``(min, max)``, ``(min, max, "log")``
        or list of values (with ``method="random"`` also ``scipy.stats``
        distributions). Names are scikit-learn's, without prefix. By default,
        ``search_space(model.id)``. A list of dictionaries searches several
        spaces, for hyperparameters that only make sense with some values of
        another one, for example ``[{"solver": ["svd"]}, {"solver": ["lsqr"],
        "shrinkage": [0.1, 0.5, 0.9]}]``; the hyperparameters missing in a space
        keep the value of the starting model. With ``method="grid"`` every
        combination is tried, and an interval gives 5 equally spaced values.
    n_iter : int
        Combinations tried with ``"random"`` and ``"bayes"`` (and initial
        candidates with ``"halving"``). Not used with ``"grid"``.
    folds : int
        Cross-validation folds (10 by default, like ``cv_models``).
    seed : int, optional
        Seed of the folds, of the search (random, halving and Bayesian) and of
        the model if it had none. By default, the model's seed (42 if it had
        none), so that results are reproducible.
    confidence : float
        Level of the confidence intervals.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    timeout : float, optional
        ``"bayes"`` only: maximum search time in seconds.
    show : bool
        Show the tables.
    show_top : int
        Combinations shown in the search table (the best ones).

    Returns
    -------
    OptimizationResult
        With ``table`` (comparison), ``params`` (optimal hyperparameters),
        ``hyperparameters`` (before and after), ``model`` (trained optimised
        model), ``search`` (combinations tried) and ``search_table()``
        (combinations sorted from best to worst) and ``plot()`` (heat map of the
        search for two hyperparameters).
    """
    if not isinstance(model, TrainedModel):
        raise ValueError("model must be the result of model_train or model_ensemble.")
    if method not in SEARCH_METHODS:
        raise ValueError(f"method must be one of {list(SEARCH_METHODS)}.")
    if int(folds) < 2:
        raise ValueError("folds must be at least 2.")
    folds = int(folds)
    seed = (model.seed if model.seed is not None else 42) if seed is None else seed

    if params is None:
        base_id = model.base_id or model.id
        if base_id in ("custom", "voting", "stacking", "bagging"):
            raise ValueError("This model is not in the catalogue: set the search space with params=.")
        params = search_space(base_id, model.task)
        if method == "grid":
            n_comb = int(np.prod([len(_grid_values(k, v)) for k, v in params.items()]))
            if n_comb > _MAX_GRID:
                raise ValueError(f"The default space of {model.name} gives {n_comb} combinations in a grid: set "
                                 "fewer values with params=, or use method='random'.")
    spaces = list(params) if isinstance(params, (list, tuple)) else [params]
    if not spaces or not all(isinstance(s, dict) and s for s in spaces):
        raise ValueError("params is empty.")
    params = list(dict.fromkeys(k for s in spaces for k in s))  # names of all the hyperparameters
    pipe0 = model.unfitted()
    # fixed seed in the model itself (and in those of a combination) for reproducibility
    for key, val in pipe0.named_steps["model"].get_params(deep=True).items():
        if key.split("__")[-1] in ("random_state", "random_seed") and val is None:
            pipe0.set_params(**{f"model__{key}": seed})
    valid = pipe0.named_steps["model"].get_params(deep=True)
    unknown = [p for p in params if p not in valid]
    if unknown:
        raise ValueError(f"Unknown hyperparameters for {model.name}: {unknown}. "
                         f"Disponibles: {sorted(valid)[:30]}")

    ctx = _context(X, y, "regression" if model.task == "regression" else "classification",
                   model.pos_label, True if model.has_preprocessor else None,
                   _class_weight_arg(model), folds)
    if model.task != ctx.kind:
        raise ValueError(f"{model.name} was trained for a {model.task} problem; these data are {ctx.kind}.")
    if model.classes and list(model.classes) != list(ctx.classes):
        raise ValueError("The classes of y do not match those of the model: use the same training data.")
    metric = ctx.resolve(metric or ctx.default_metric())
    spec = ctx.spec(metric)
    sign = 1 if spec.greater_is_better else -1
    sw = ctx.sw_all if model.weighting == "sample_weight" else None
    fit_params = {"model__sample_weight": sw} if sw is not None else {}
    from sklearn.model_selection import KFold, StratifiedKFold

    cv = (KFold if ctx.kind == "regression" else StratifiedKFold)(n_splits=folds, shuffle=True,
                                                                     random_state=seed)
    splits = list(cv.split(ctx.X, ctx.y))
    scorer = _scorer(ctx, metric, sign)

    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "bayes":
            search = _bayes(pipe0, ctx, spaces, splits, sw, metric, sign, n_iter, seed, n_jobs, timeout)
        else:
            from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

            common = {"scoring": scorer, "n_jobs": n_jobs, "refit": False, "error_score": np.nan}
            if method == "grid":
                grid = [{f"model__{k}": _grid_values(k, v) for k, v in s.items()} for s in spaces]
                srch = GridSearchCV(pipe0, grid, cv=splits, **common)
            else:
                dist = [{f"model__{k}": _distribution(k, v) for k, v in s.items()} for s in spaces]
                if method == "random":
                    srch = RandomizedSearchCV(pipe0, dist, n_iter=n_iter, cv=splits, random_state=seed, **common)
                else:
                    from sklearn.experimental import enable_halving_search_cv  # noqa: F401
                    from sklearn.model_selection import HalvingRandomSearchCV

                    srch = HalvingRandomSearchCV(pipe0, dist, n_candidates=n_iter, cv=cv, min_resources="exhaust",
                                                 random_state=seed, **common)
            srch.fit(ctx.X, ctx.y, **fit_params)
            res = pd.DataFrame(srch.cv_results_)
            tried = [{k.removeprefix("model__"): v for k, v in p.items()} for p in res["params"]]
            search = pd.DataFrame({
                **{k: _column([p.get(k, _MISSING) for p in tried]) for k in params},
                "Mean": sign * res["mean_test_score"].to_numpy(),
                # sample SD (n - 1), as in cv_models and in the comparison table
                "SD": res["std_test_score"].to_numpy() * np.sqrt(folds / (folds - 1)),
            })
            if method == "halving":
                search["Samples"] = res["n_resources"].to_numpy()
                search["Round"] = res["iter"].to_numpy()
    search_time = time.perf_counter() - start
    search[["Mean", "SD"]] = search[["Mean", "SD"]].astype(float).round(4)
    if search["Mean"].isna().all():
        raise RuntimeError(f"No combination gave a value of {metric}: check that the model "
                           "can compute it (for example, AUC needs probabilities).")

    # best combination (in halving, among those evaluated with the most data)
    cand = search
    if method == "halving":
        cand = search[search["Round"] == search["Round"].max()]
    best_i = cand["Mean"].idxmax() if sign == 1 else cand["Mean"].idxmin()
    best = {k: _py(search.loc[best_i, k]) for k in params if search.loc[best_i, k] is not _MISSING}
    search = search.replace({_MISSING: None}) if len(spaces) > 1 else search
    search.index = pd.RangeIndex(1, len(search) + 1, name="Combination")

    # comparison with the same folds
    tuned_pipe = clone(pipe0).set_params(**{f"model__{k}": v for k, v in best.items()})
    from joblib import Parallel, delayed

    vals, times = {}, {}
    for key, pipe in (("base", pipe0), ("optimized", tuned_pipe)):
        t0 = time.perf_counter()
        vals[key] = Parallel(n_jobs=n_jobs)(
            delayed(_cv_fold)(pipe, ctx.X, ctx.y, tr, te, sw, metric, ctx) for tr, te in splits)
        times[key] = round(time.perf_counter() - t0, 2)
    folds_df = pd.DataFrame(vals, index=[f"Fold {i}" for i in range(1, folds + 1)]).T
    folds_df.index.name = "ID"
    mean, sd, k = folds_df.mean(axis=1), folds_df.std(axis=1, ddof=1), folds_df.count(axis=1)
    half = stats.t.ppf(0.5 + confidence / 2, np.maximum(k - 1, 1)) * sd / np.sqrt(k)
    lower, upper = mean - half, mean + half
    if spec.bounds is not None:
        lower, upper = lower.clip(*spec.bounds), upper.clip(*spec.bounds)
    names = {"base": f"{model.name} (base)", "optimized": f"{model.name} (optimized)"}
    table = pd.DataFrame({"Model": [names[i] for i in folds_df.index], "Mean": mean, "SD": sd,
                          "Lower": lower, "Upper": upper, "Folds": k, "Time (s)": pd.Series(times)})
    table.index.name = "ID"
    table = table.round(4)
    folds_df = folds_df.round(4)
    improved = bool(sign * (mean["optimized"] - mean["base"]) > 0)

    cur = pipe0.named_steps["model"].get_params()
    hyper = pd.DataFrame({"Base": pd.Series({p: _fmt(cur.get(p)) for p in params}, dtype=object),
                          "Optimized": pd.Series({p: _fmt(best.get(p, cur.get(p))) for p in params}, dtype=object)})
    hyper.index.name = "Hyperparameter"

    # optimised model trained with the whole sample
    t0 = time.perf_counter()
    fitted = _fit(tuned_pipe, ctx.X, ctx.y, sw)
    elapsed = time.perf_counter() - t0
    row = ctx.score(fitted, ctx.X, ctx.y, list(model.metrics.columns.drop(["Model", "Time (s)"],
                                                                          errors="ignore")))
    mtable = pd.DataFrame([{"ID": model.id, "Model": names["optimized"], **row,
                            "Time (s)": round(elapsed, 2)}]).set_index("ID").round(4)
    tuned = replace(model, name=names["optimized"], pipeline=fitted, metrics=mtable, seed=seed)

    result = OptimizationResult(
        table=table, params=best, hyperparameters=hyper, model=tuned, base=model, search=search,
        metric=metric, method=method, folds=folds_df, improved=improved,
        search_time=round(search_time, 1),
        greater_is_better=spec.greater_is_better, confidence=confidence,
    )
    if show:
        from .eda import _show_table

        cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
        ctx.header(metric, f"{cvname} on the training sample (n = {len(ctx.y)})", model.weighting, model.balance)
        label = {"random": "random search", "grid": "grid search", "halving": "successive halving",
                 "bayes": "Bayesian optimization (Optuna TPE)"}[method]
        print(f"Search: {label}, {len(search)} evaluations in {search_time:.1f} s")
        _show_table(table, f"{metric}: base vs optimized model ({confidence:.0%} CI over {folds} folds)")
        _show_table(hyper, "Hyperparameters")
        if show_top:
            top = result.search_table(show_top)
            _show_table(top, f"Search: best {len(top)} of {len(search)} combinations "
                             f"({'highest' if spec.greater_is_better else 'lowest'} {metric} first)")
        if not improved:
            print(f"\nThe search did not improve the base model in {metric}: keep the base model "
                  "or widen the search space (params=, n_iter=).")
    return result


def _search_table(search, name, metric, greater, n=None):
    params = [c for c in search.columns if c not in ("Mean", "SD", "Samples", "Round")]
    df = search.copy()
    df["Model"] = [f"{name} #{i}" for i in df.index]
    df["Hyperparameters"] = [", ".join(f"{p}={_fmt(_py(r[p]))}" for p in params if not _absent(r[p])) for _, r in df.iterrows()]
    df["_order"] = np.arange(len(df))  # ties: in search order (as in choosing the best)
    keys, asc = ["Mean", "_order"], [not greater, True]
    if "Samples" in df:
        keys, asc = ["Samples"] + keys, [False] + asc
    df = df.sort_values(keys, ascending=asc, na_position="last")
    cols = ["Model", "Mean", "SD"] + (["Samples"] if "Samples" in df else []) + ["Hyperparameters"]
    out = df[cols].rename(columns={"Mean": metric}).reset_index(drop=True)
    out.index = pd.RangeIndex(1, len(out) + 1, name="Rank")
    return out if n is None else out.head(n)


class _Missing:
    """Mark of a hyperparameter that a combination does not set."""

    def __repr__(self):
        return ""


_MISSING = _Missing()


def _absent(v):
    return v is _MISSING or v is None or (isinstance(v, float) and np.isnan(v))


def _column(values):
    if any(v is _MISSING for v in values):
        out = np.empty(len(values), dtype=object)
        out[:] = values
        return out
    return pd.Series(values).to_numpy() if not any(isinstance(v, (list, tuple, dict)) for v in values) else values


def _py(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def _fmt(v):
    if isinstance(v, float):
        return float(f"{v:.4g}")
    return v


def _bayes(pipe0, ctx, spaces, splits, sw, metric, sign, n_iter, seed, n_jobs, timeout):
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover
        raise ImportError("method='bayes' needs Optuna: pip install ml4legos[tuning]") from exc
    from joblib import Parallel, delayed

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []
    names = list(dict.fromkeys(k for s in spaces for k in s))

    def objective(trial):
        if len(spaces) == 1:
            values = {k: _suggest(trial, k, v) for k, v in spaces[0].items()}
        else:  # first the space and then its hyperparameters
            i = trial.suggest_categorical("space", list(range(len(spaces))))
            values = {k: _suggest(trial, f"{i}:{k}", v) for k, v in spaces[i].items()}
        pipe = clone(pipe0).set_params(**{f"model__{k}": v for k, v in values.items()})
        try:
            scores = Parallel(n_jobs=n_jobs)(
                delayed(_cv_fold)(pipe, ctx.X, ctx.y, tr, te, sw, metric, ctx) for tr, te in splits)
            m, s = float(np.nanmean(scores)), float(np.nanstd(scores, ddof=1))
        except Exception:  # noqa: BLE001
            m, s = np.nan, np.nan
        rows.append({**{k: values.get(k, _MISSING) for k in names}, "Mean": m, "SD": s})
        return -np.inf * sign if np.isnan(m) else m

    study = optuna.create_study(direction="maximize" if sign == 1 else "minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_iter, timeout=timeout)
    return pd.DataFrame(rows)
