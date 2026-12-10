"""Optimización de hiperparámetros de un modelo entrenado.

``optimize_model`` toma un modelo de ``model_train`` (o ``model_ensemble``), busca
los hiperparámetros que mejoran la métrica elegida por validación cruzada con
la misma muestra de entrenamiento y devuelve una tabla que compara el modelo
sin optimizar con el optimizado, los hiperparámetros encontrados y el modelo
optimizado ya entrenado.

Métodos de búsqueda (``method=``):

* ``"grid"``: rejilla completa (``GridSearchCV``). Prueba todas las
  combinaciones; el número crece de forma exponencial con los hiperparámetros.
* ``"random"``: búsqueda aleatoria (``RandomizedSearchCV``), ``n_iter``
  combinaciones al azar del espacio. Método por defecto.
* ``"halving"``: búsqueda aleatoria por mitades sucesivas
  (``HalvingRandomSearchCV``). Muchas combinaciones con pocos datos y solo las
  mejores con todos.
* ``"bayes"``: optimización bayesiana con Optuna (muestreador TPE): cada
  combinación se elige a partir de los resultados de las anteriores. Requiere
  ``pip install ml4legos[tuning]``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone

from .binary import _context, _cv_fold, _fit
from .training import TrainedModel, _show

__all__ = [
    "SEARCH_METHODS",
    "OptimizationResult",
    "list_search_spaces",
    "optimize_model",
    "search_space",
]

SEARCH_METHODS = {
    "grid": "Rejilla completa (GridSearchCV): todas las combinaciones de una rejilla de valores",
    "random": "Búsqueda aleatoria (RandomizedSearchCV): n_iter combinaciones al azar",
    "halving": "Búsqueda aleatoria por mitades sucesivas (HalvingRandomSearchCV)",
    "bayes": "Optimización bayesiana con Optuna (TPE): n_iter combinaciones elegidas según las anteriores",
}
"""Métodos de búsqueda disponibles en ``optimize_model``."""

LOG = "log"

# Espacios por defecto. Formato de cada hiperparámetro:
#   (mín, máx)          intervalo uniforme (entero si los dos extremos son enteros)
#   (mín, máx, "log")   intervalo en escala logarítmica
#   [v1, v2, ...]       valores concretos (categórico)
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
    """Espacio de búsqueda por defecto de un modelo del catálogo.

    Parameters
    ----------
    model_id : str
        Identificador del modelo (por ejemplo ``"rf"``).
    task : {"classification", "binary", "multiclass", "regression"}
        Tipo de problema.

    Returns
    -------
    dict
        Hiperparámetro -> ``(mín, máx)``, ``(mín, máx, "log")`` o lista de valores.
        Se puede copiar, modificar y pasar a ``optimize_model(params=...)``.
    """
    spaces = _SPACES[_group(task)]
    if model_id not in spaces:
        if model_id == "lr":
            raise ValueError("La regresión lineal/logística sin penalizar no tiene hiperparámetros que "
                             "optimizar; usa ridge, lasso o enet.")
        raise ValueError(f"No hay espacio de búsqueda por defecto para {model_id!r}: indícalo con params=.")
    return {k: (list(v) if isinstance(v, list) else v) for k, v in spaces[model_id].items()}


def list_search_spaces(task: str = "classification", grid_points: int = 5) -> pd.DataFrame:
    """Tabla con los espacios de búsqueda por defecto del catálogo.

    Parameters
    ----------
    task : {"classification", "regression"}
        Tipo de problema.
    grid_points : int
        Valores de cada intervalo numérico en la búsqueda en rejilla (como en
        ``optimize_model``).

    Returns
    -------
    pandas.DataFrame
        Una fila por modelo e hiperparámetro: tipo, intervalo (o valores) que
        recorren las búsquedas aleatoria, por mitades y bayesiana, escala y
        valores concretos de la rejilla (``method="grid"``).
    """
    rows = []
    for mid, space in _SPACES[_group(task)].items():
        for p, spec in space.items():
            kind, lo, hi, log, values = _parse(p, spec)
            grid = _grid_values(p, spec, grid_points)
            rows.append({"ID": mid, "Hyperparameter": p, "Type": kind,
                         "Range": "values" if kind == "cat" else f"[{lo}, {hi}]",
                         "Scale": "log" if log else ("" if kind == "cat" else "linear"),
                         "Grid values": grid, "n": len(grid)})
    return pd.DataFrame(rows).set_index("ID")


# =========================================================================== espacios
def _parse(name, spec):
    """Devuelve (tipo, mín, máx, log, valores) de un hiperparámetro."""
    if isinstance(spec, list):
        if not spec:
            raise ValueError(f"{name}: la lista de valores está vacía.")
        return "cat", None, None, False, list(spec)
    if isinstance(spec, tuple) and len(spec) in (2, 3):
        lo, hi = spec[0], spec[1]
        log = len(spec) == 3 and spec[2] == LOG
        if len(spec) == 3 and not log:
            raise ValueError(f"{name}: el tercer elemento solo puede ser 'log'.")
        if not (np.isscalar(lo) and np.isscalar(hi)) or lo >= hi:
            raise ValueError(f"{name}: el intervalo {spec} no es válido (mín < máx).")
        if log and lo <= 0:
            raise ValueError(f"{name}: la escala logarítmica necesita mín > 0.")
        is_int = all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in (lo, hi))
        return ("int" if is_int else "float"), lo, hi, log, None
    if hasattr(spec, "rvs"):
        return "dist", None, None, False, spec
    raise ValueError(f"{name}: usa (mín, máx), (mín, máx, 'log'), una lista de valores o una "
                     "distribución de scipy.stats.")


def _grid_values(name, spec, points):
    kind, lo, hi, log, values = _parse(name, spec)
    if kind == "cat":
        return values
    if kind == "dist":
        raise ValueError(f"{name}: la búsqueda en rejilla necesita valores o intervalos, no distribuciones.")
    vals = np.geomspace(lo, hi, points) if log else np.linspace(lo, hi, points)
    if kind == "int":
        return sorted({int(round(v)) for v in vals})
    return [float(f"{v:.4g}") for v in vals]


def _distribution(name, spec):
    kind, lo, hi, log, values = _parse(name, spec)
    if kind in ("cat", "dist"):
        return values
    if kind == "int":
        return stats.randint(lo, hi + 1) if not log else sorted(
            {int(round(v)) for v in np.geomspace(lo, hi, 50)})
    return stats.loguniform(lo, hi) if log else stats.uniform(lo, hi - lo)


def _suggest(trial, name, spec):
    kind, lo, hi, log, values = _parse(name, spec)
    if kind == "cat":
        return trial.suggest_categorical(name, values)
    if kind == "int":
        return trial.suggest_int(name, int(lo), int(hi), log=log)
    if kind == "float":
        return trial.suggest_float(name, float(lo), float(hi), log=log)
    raise ValueError(f"{name}: la búsqueda bayesiana necesita intervalos o listas, no distribuciones.")


# =========================================================================== resultado
@dataclass
class OptimizationResult:
    """Resultado de ``optimize_model``.

    Attributes
    ----------
    table : pandas.DataFrame
        Comparación por validación cruzada del modelo sin optimizar y el
        optimizado: media, SD e intervalo de confianza de la métrica.
    params : dict
        Hiperparámetros óptimos (nombres de scikit-learn, sin prefijo). Se pueden
        pasar a ``model_train(..., params=params)`` para entrenar el modelo optimizado.
    hyperparameters : pandas.DataFrame
        Valor de cada hiperparámetro optimizado en el modelo de partida y en el óptimo.
    model : TrainedModel
        Modelo optimizado, entrenado con toda la muestra de entrenamiento.
    base : TrainedModel
        Modelo de partida.
    search : pandas.DataFrame
        Combinaciones probadas, en el orden de la búsqueda, con su media de la
        métrica por validación cruzada (ordenadas de mejor a peor en ``search_table()``).
    metric : str
        Métrica optimizada.
    method : str
        Método de búsqueda.
    folds : pandas.DataFrame
        Valor de la métrica en cada pliegue para los dos modelos.
    improved : bool
        Si el modelo optimizado mejora la media del modelo de partida.
    search_time : float
        Segundos que ha durado la búsqueda.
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
        """Tabla de las combinaciones probadas, de la mejor a la peor.

        Parameters
        ----------
        n : int, optional
            Número de filas (las ``n`` mejores). Por defecto, todas.

        Returns
        -------
        pandas.DataFrame
            Una fila por combinación con el modelo, la media y la SD de la métrica
            en la validación cruzada y los valores de los hiperparámetros. Está
            ordenada de mejor a peor (de mayor a menor si la métrica es mejor cuanto
            mayor, como Recall; de menor a mayor si es un error, como SMAPE). En la
            búsqueda por mitades, primero las combinaciones evaluadas con más datos.
        """
        return _search_table(self.search, self.base.name, self.metric, self.greater_is_better, n)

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
    params: dict | None = None,
    n_iter: int = 50,
    grid_points: int = 5,
    folds: int = 10,
    seed: int | None = None,
    confidence: float = 0.95,
    n_jobs: int | None = None,
    timeout: float | None = None,
    show: bool = True,
    show_top: int = 10,
) -> OptimizationResult:
    """Optimiza los hiperparámetros de un modelo entrenado por validación cruzada.

    La búsqueda usa los mismos datos con los que se entrenó el modelo (``X``,
    ``y``), el mismo preprocesado, los mismos pesos de clase y los mismos
    pliegues para todas las combinaciones. Al final se evalúan el modelo de
    partida y el optimizado con esos pliegues y se entrena el optimizado con
    toda la muestra.

    Parameters
    ----------
    model : TrainedModel
        Modelo de ``model_train`` (o ``model_ensemble``, indicando ``params``).
    X : pandas.DataFrame
        Predictoras con las que se entrenó el modelo (sin preprocesar si el
        modelo lleva su propio preprocesado).
    y : array-like
        Respuesta de entrenamiento.
    method : {"random", "grid", "halving", "bayes"}
        Método de búsqueda (``SEARCH_METHODS``). ``"random"`` por defecto.
    metric : str, optional
        Métrica que se optimiza. Por defecto, la de ``cv_models``: Recall en
        binaria, Balanced Accuracy en multiclase y SMAPE en regresión.
    params : dict, optional
        Espacio de búsqueda: hiperparámetro -> ``(mín, máx)``,
        ``(mín, máx, "log")`` o lista de valores (con ``method="random"`` también
        distribuciones de ``scipy.stats``). Los nombres son los de scikit-learn,
        sin prefijo. Por defecto, ``search_space(model.id)``.
    n_iter : int
        Combinaciones que se prueban con ``"random"`` y ``"bayes"`` (y candidatos
        iniciales con ``"halving"``).
    grid_points : int
        Con ``"grid"``: valores de cada intervalo numérico.
    folds : int
        Pliegues de la validación cruzada (10 por defecto, como ``cv_models``).
    seed : int, optional
        Semilla de los pliegues, de la búsqueda (aleatoria, por mitades y
        bayesiana) y del modelo si no tenía. Por defecto, la del modelo (42 si
        no tenía), para que los resultados sean reproducibles.
    confidence : float
        Nivel de los intervalos de confianza.
    n_jobs : int, optional
        Procesos en paralelo (``-1`` = todos los núcleos).
    timeout : float, optional
        Solo ``"bayes"``: tiempo máximo de búsqueda en segundos.
    show : bool
        Mostrar las tablas.
    show_top : int
        Combinaciones que se muestran en la tabla de la búsqueda (las mejores).

    Returns
    -------
    OptimizationResult
        Con ``table`` (comparación), ``params`` (hiperparámetros óptimos),
        ``hyperparameters`` (antes y después), ``model`` (modelo optimizado
        entrenado), ``search`` (combinaciones probadas) y ``search_table()``
        (combinaciones ordenadas de mejor a peor).
    """
    if not isinstance(model, TrainedModel):
        raise ValueError("model debe ser el resultado de model_train o model_ensemble.")
    if method not in SEARCH_METHODS:
        raise ValueError(f"method debe ser uno de {list(SEARCH_METHODS)}.")
    if int(folds) < 2:
        raise ValueError("folds debe ser al menos 2.")
    folds = int(folds)
    seed = (model.seed if model.seed is not None else 42) if seed is None else seed

    if params is None:
        if model.id in ("custom", "voting", "stacking"):
            raise ValueError("Este modelo no es del catálogo: indica el espacio de búsqueda con params=.")
        params = search_space(model.id, model.task)
    if not params:
        raise ValueError("params está vacío.")
    pipe0 = model.unfitted()
    # semilla fija en el propio modelo (y en los de una combinación) para que sea reproducible
    for key, val in pipe0.named_steps["model"].get_params(deep=True).items():
        if key.split("__")[-1] in ("random_state", "random_seed") and val is None:
            pipe0.set_params(**{f"model__{key}": seed})
    valid = pipe0.named_steps["model"].get_params(deep=True)
    unknown = [p for p in params if p not in valid]
    if unknown:
        raise ValueError(f"Hiperparámetros desconocidos para {model.name}: {unknown}. "
                         f"Disponibles: {sorted(valid)[:30]}")

    ctx = _context(X, y, "regression" if model.task == "regression" else "classification",
                   model.pos_label, True if model.has_preprocessor else None,
                   bool(model.class_weights) if model.task == "binary" else None, folds)
    if model.task != ctx.kind:
        raise ValueError(f"{model.name} se entrenó para un problema {model.task}; estos datos son {ctx.kind}.")
    if model.classes and list(model.classes) != list(ctx.classes):
        raise ValueError("Las clases de y no coinciden con las del modelo: usa los mismos datos de entrenamiento.")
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
    pref = {f"model__{k}": v for k, v in params.items()}

    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if method == "bayes":
            search = _bayes(pipe0, ctx, params, splits, sw, metric, sign, n_iter, seed, n_jobs, timeout)
        else:
            from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

            if method == "grid":
                grid = {k: _grid_values(k, v, grid_points) for k, v in pref.items()}
                n_comb = int(np.prod([len(v) for v in grid.values()]))
                if show:
                    print(f"[ml4legos] grid with {n_comb} combinations x {folds} folds = "
                          f"{n_comb * folds} fits")
                srch = GridSearchCV(pipe0, grid, scoring=scorer, cv=splits, n_jobs=n_jobs, refit=False,
                                    error_score=np.nan)
            elif method == "random":
                dist = {k: _distribution(k, v) for k, v in pref.items()}
                srch = RandomizedSearchCV(pipe0, dist, n_iter=n_iter, scoring=scorer, cv=splits,
                                          n_jobs=n_jobs, refit=False, random_state=seed,
                                          error_score=np.nan)
            else:
                from sklearn.experimental import enable_halving_search_cv  # noqa: F401
                from sklearn.model_selection import HalvingRandomSearchCV

                dist = {k: _distribution(k, v) for k, v in pref.items()}
                srch = HalvingRandomSearchCV(pipe0, dist, n_candidates=n_iter, scoring=scorer, cv=cv,
                                             min_resources="exhaust",
                                             n_jobs=n_jobs, refit=False, random_state=seed,
                                             error_score=np.nan)
            srch.fit(ctx.X, ctx.y, **fit_params)
            res = pd.DataFrame(srch.cv_results_)
            search = pd.DataFrame({
                **{k: res[f"param_model__{k}"].to_numpy() for k in params},
                "Mean": sign * res["mean_test_score"].to_numpy(),
                # SD muestral (n - 1), como en cv_models y en la tabla comparativa
                "SD": res["std_test_score"].to_numpy() * np.sqrt(folds / (folds - 1)),
            })
            if method == "halving":
                search["Samples"] = res["n_resources"].to_numpy()
                search["Round"] = res["iter"].to_numpy()
    search_time = time.perf_counter() - start
    search[["Mean", "SD"]] = search[["Mean", "SD"]].astype(float).round(4)
    if search["Mean"].isna().all():
        raise RuntimeError(f"Ninguna combinación ha dado un valor de {metric}: comprueba que el modelo "
                           "la puede calcular (por ejemplo, AUC necesita probabilidades).")

    # mejor combinación (en halving, entre las evaluadas con más datos)
    cand = search
    if method == "halving":
        cand = search[search["Round"] == search["Round"].max()]
    best_i = cand["Mean"].idxmax() if sign == 1 else cand["Mean"].idxmin()
    best = {k: _py(search.loc[best_i, k]) for k in params}
    search.index = pd.RangeIndex(1, len(search) + 1, name="Combination")

    # comparación con los mismos pliegues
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
                          "Optimized": pd.Series({p: _fmt(best[p]) for p in params}, dtype=object)})
    hyper.index.name = "Hyperparameter"

    # modelo optimizado entrenado con toda la muestra
    t0 = time.perf_counter()
    fitted = _fit(tuned_pipe, ctx.X, ctx.y, sw)
    elapsed = time.perf_counter() - t0
    row = ctx.score(fitted, ctx.X, ctx.y, list(model.metrics.columns.drop(["Model", "Time (s)"],
                                                                          errors="ignore")))
    mtable = pd.DataFrame([{"ID": model.id, "Model": names["optimized"], **row,
                            "Time (s)": round(elapsed, 2)}]).set_index("ID").round(4)
    tuned = TrainedModel(
        id=model.id, name=names["optimized"], task=model.task, pipeline=fitted, metrics=mtable,
        classes=model.classes, pos_label=model.pos_label, class_weights=model.class_weights,
        weighting=model.weighting, seed=seed, members=model.members, _w01=model._w01,
    )

    result = OptimizationResult(
        table=table, params=best, hyperparameters=hyper, model=tuned, base=model, search=search,
        metric=metric, method=method, folds=folds_df, improved=improved,
        search_time=round(search_time, 1),
        greater_is_better=spec.greater_is_better, confidence=confidence,
    )
    if show:
        from .eda import _show_table

        cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
        ctx.header(metric, f"{cvname} on the training sample (n = {len(ctx.y)})")
        label = {"grid": "grid search", "random": "random search", "halving": "successive halving",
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
    df["Hyperparameters"] = [", ".join(f"{p}={_fmt(_py(r[p]))}" for p in params) for _, r in df.iterrows()]
    keys, asc = ["Mean"], [not greater]
    if "Samples" in df:
        keys, asc = ["Samples", "Mean"], [False, not greater]
    df = df.sort_values(keys, ascending=asc, na_position="last")
    cols = ["Model", "Mean", "SD"] + (["Samples"] if "Samples" in df else []) + ["Hyperparameters"]
    out = df[cols].rename(columns={"Mean": metric}).reset_index(drop=True)
    out.index = pd.RangeIndex(1, len(out) + 1, name="Rank")
    return out if n is None else out.head(n)


def _py(v):
    if isinstance(v, np.generic):
        return v.item()
    return v


def _fmt(v):
    if isinstance(v, float):
        return float(f"{v:.4g}")
    return v


def _bayes(pipe0, ctx, params, splits, sw, metric, sign, n_iter, seed, n_jobs, timeout):
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover
        raise ImportError("method='bayes' necesita Optuna: pip install ml4legos[tuning]") from exc
    from joblib import Parallel, delayed

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    rows = []

    def objective(trial):
        values = {k: _suggest(trial, k, v) for k, v in params.items()}
        pipe = clone(pipe0).set_params(**{f"model__{k}": v for k, v in values.items()})
        try:
            scores = Parallel(n_jobs=n_jobs)(
                delayed(_cv_fold)(pipe, ctx.X, ctx.y, tr, te, sw, metric, ctx) for tr, te in splits)
            m, s = float(np.nanmean(scores)), float(np.nanstd(scores, ddof=1))
        except Exception:  # noqa: BLE001
            m, s = np.nan, np.nan
        rows.append({**values, "Mean": m, "SD": s})
        return -np.inf * sign if np.isnan(m) else m

    study = optuna.create_study(direction="maximize" if sign == 1 else "minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_iter, timeout=timeout)
    return pd.DataFrame(rows)
