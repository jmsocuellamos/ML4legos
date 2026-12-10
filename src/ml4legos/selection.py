"""Selección de predictoras por eliminación recursiva (RFE).

``variable_selection`` parte de un modelo entrenado con ``model_train`` (o
del modelo optimizado de ``optimize_model``) y elimina, una a una, la
predictora menos importante para el modelo, volviendo a entrenarlo cada vez.
La importancia de cada predictora sale del propio modelo:

* valor absoluto de los coeficientes (``coef_``) en los modelos lineales;
* importancia de las variables (``feature_importances_``) en los árboles y
  sus combinaciones (bosques, *boosting*).

Por eso el método solo está disponible en los modelos que dan una de las dos
cosas (``list_selection_models``). No se aplica a combinaciones de varios
modelos (votación o *stacking*).

La eliminación trabaja con las predictoras **originales**: cuando el modelo
lleva el preprocesado dentro, la importancia de un factor es la suma de la de
sus columnas *dummy*, y el factor entra o sale entero.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from .binary import _context, _fit
from .training import TrainedModel

__all__ = ["SELECTION_RULES", "SelectionResult", "list_selection_models", "variable_selection"]

SELECTION_RULES = {
    "best": "El número de predictoras con la mejor media de la métrica en la validación cruzada",
    "one_se": "El menor número de predictoras cuya media está a menos de un error estándar de la mejor",
}
"""Reglas para elegir el número de predictoras en ``variable_selection``."""

_ENSEMBLES = ("voting", "stacking")


# =========================================================================== utilidades
class _SelectColumns(TransformerMixin, BaseEstimator):
    """Primer paso del modelo con predictoras seleccionadas: se queda con esas columnas.

    Así el modelo admite el conjunto de datos completo (con todas las
    predictoras) y usa solo las seleccionadas.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(self.columns, dtype=object)
        self.n_features_in_ = len(self.columns)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise ValueError("El modelo con predictoras seleccionadas necesita un DataFrame con nombres de columna.")
        missing = [c for c in self.columns if c not in X.columns]
        if missing:
            raise ValueError(f"Faltan predictoras seleccionadas: {missing}.")
        return X[list(self.columns)]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def _importance_kind(est) -> str | None:
    """Qué importancia da un estimador ya entrenado (None si ninguna)."""
    for obj in (est, getattr(est, "estimator_", None)):  # RANSAC guarda el modelo en estimator_
        if obj is None:
            continue
        try:
            if getattr(obj, "feature_importances_", None) is not None:
                return "feature_importances_"
        except Exception:  # noqa: BLE001 - algunos modelos lanzan error en vez de no tener el atributo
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
        raise ValueError(f"{type(est).__name__} no da coeficientes ni importancias de las variables.")
    coef = np.asarray(est.coef_ if kind == "coef_" else est.estimator_.coef_, dtype=float)
    if hasattr(coef, "toarray"):
        coef = coef.toarray()
    coef = np.abs(np.atleast_2d(coef))
    return coef.sum(axis=0)  # multiclase: suma sobre las clases


def _transformed_names(pipe: Pipeline, X: pd.DataFrame, n_out: int) -> list[str]:
    """Nombres de las columnas que recibe el modelo."""
    steps = pipe[:-1]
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
    raise ValueError("No se pueden relacionar las columnas preprocesadas con las predictoras originales.")


def _group(names: list[str], variables: list[str]) -> np.ndarray:
    """Para cada columna preprocesada, la posición de su predictora original."""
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
            raise ValueError(f"La columna preprocesada '{n}' no corresponde a ninguna predictora original.")
        idx.append(hit)
    return np.asarray(idx)


def _variable_importance(pipe: Pipeline, X: pd.DataFrame, variables: list[str]) -> np.ndarray:
    raw = _raw_importance(pipe[-1])
    names = _transformed_names(pipe, X, len(raw))
    groups = _group(names, variables)
    imp = np.zeros(len(variables))
    np.add.at(imp, groups, raw)
    return imp


def _subset_preprocessor(prep, keep: list[str]):
    """Copia sin entrenar del preprocesado que solo usa las columnas ``keep``."""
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
            raise ValueError("El preprocesado se queda sin columnas.")
        ct.set_params(transformers=new)

    if isinstance(prep, ColumnTransformer):
        fix(prep)
        return prep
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
    return Pipeline([("select", _SelectColumns(list(keep)))] + steps)


def _eliminate(base, X, y, sw, variables, min_features, test=None, ctx=None, metric=None):
    """Eliminación recursiva. Devuelve el orden de eliminación y, si hay ``test``, la métrica por tamaño."""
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
        worst = int(np.flatnonzero(imp == imp.min())[-1])  # empate: la última
        removed.append(current.pop(worst))
    return removed, current, scores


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


# =========================================================================== catálogo
_SUPPORT_CACHE: dict[str, pd.DataFrame] = {}


def list_selection_models(task: str = "classification") -> pd.DataFrame:
    """Modelos del catálogo en los que se puede usar ``variable_selection`` (RFE).

    El método necesita que el modelo dé una importancia de cada predictora:
    los coeficientes (modelos lineales) o la importancia de las variables
    (árboles, bosques y *boosting*). Los modelos que no dan ninguna de las dos
    (vecinos más próximos, SVM con núcleo radial, QDA, Naive Bayes, *boosting*
    por histogramas...) no admiten la selección por RFE.

    Parameters
    ----------
    task : {"classification", "regression"}
        Tipo de problema.

    Returns
    -------
    pandas.DataFrame
        Una fila por modelo con ``Model``, ``RFE`` (Yes/No) e ``Importance``
        (qué medida de importancia se usa).
    """
    if task not in ("classification", "regression"):
        raise ValueError("task debe ser 'classification' o 'regression'.")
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
    """Resultado de ``variable_selection``.

    Attributes
    ----------
    selected : list of str
        Predictoras seleccionadas, de más a menos relevante.
    model : TrainedModel
        Modelo entrenado con toda la muestra de entrenamiento y solo las
        predictoras seleccionadas. Admite el conjunto de datos completo (se
        queda con las seleccionadas), así que sirve directamente en
        ``predict_model``, ``evaluate_predict``, ``cv_models`` y ``optimize_model``.
    table : pandas.DataFrame
        Evolución de la métrica al ir incluyendo las predictoras por orden de
        relevancia: ``Predictor`` (la que se añade), ``N`` (número de
        predictoras), ``Mean``, ``Best so far`` (mejor media hasta ese paso),
        ``SD``, ``Lower``, ``Upper`` y ``Selected``.
    comparison : pandas.DataFrame
        Métrica por validación cruzada (mismos pliegues) del modelo con todas
        las predictoras y con las seleccionadas.
    metrics : pandas.DataFrame
        Todas las métricas sobre la muestra de entrenamiento de los dos modelos.
    ranking : pandas.Series
        Posición de cada predictora (1 = la más relevante, la última en eliminarse).
    importance : pandas.Series
        Importancia de cada predictora en el modelo con todas ellas
        (normalizada para que sume 1).
    folds : pandas.DataFrame
        Valor de la métrica en cada pliegue para cada número de predictoras.
    metric : str
        Métrica usada.
    rule : str
        Regla de elección del número de predictoras.
    importance_type : str
        Medida de importancia del modelo.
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

    @property
    def n_selected(self) -> int:
        """Número de predictoras seleccionadas."""
        return len(self.selected)

    def plot(self, ax=None):
        """Evolución de la métrica al ir añadiendo las predictoras por orden de relevancia.

        Los puntos claros son la media por validación cruzada con las
        predictoras de cada paso; pueden bajar al añadir una predictora que no
        aporta a datos nuevos. La línea escalonada es la **mejor media
        alcanzada hasta ese paso** (columna ``Best so far`` de ``table``), que
        nunca empeora. La línea horizontal punteada marca un error estándar
        por debajo (o por encima, en los errores) de la mejor media: los pasos
        que quedan dentro son prácticamente equivalentes al mejor. La línea
        vertical marca el número de predictoras elegido. Los intervalos de
        confianza están en ``table``.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Ejes donde dibujar.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        t = self.table
        if ax is None:
            _, ax = plt.subplots(figsize=(max(7, 0.55 * len(t) + 3), 4.6))
        x = t["N"].to_numpy()
        ax.plot(x, t["Mean"], "-o", color="#9ecae1", lw=1, markersize=5, zorder=2,
                label="CV mean with these predictors")
        ax.step(x, t["Best so far"], where="post", color="#08519c", lw=2.2, zorder=3,
                label="Best mean so far")
        best = t["Mean"].idxmax() if self.greater_is_better else t["Mean"].idxmin()
        se = t.loc[best, "SD"] / np.sqrt(len(self.folds.columns))
        ref = t.loc[best, "Mean"] - se if self.greater_is_better else t.loc[best, "Mean"] + se
        ax.axhline(ref, color="#6baed6", ls=":", lw=1.4, zorder=1,
                   label="One SE from the best mean")
        ax.axvline(self.n_selected, color="#3182bd", ls="--", lw=1.4, zorder=2,
                   label=f"Selected: {self.n_selected} predictors")
        ax.set_xticks(x, [f"+ {p}" for p in t["Predictor"]], rotation=45, ha="right")
        ax.set_xlabel("Predictors added in order of relevance")
        ax.set_ylabel(self.metric)
        ax.set_title(f"{self.metric} by number of predictors (RFE, {self.base.name if self.base else ''})")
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
) -> SelectionResult:
    """Selecciona las predictoras por eliminación recursiva (RFE) con validación cruzada.

    Con un modelo simple (``model_train``) u optimizado (``optimize_model``),
    nunca con una combinación de modelos, y siempre con la muestra de
    entrenamiento:

    1. En cada pliegue de la validación cruzada se entrena el modelo con todas
       las predictoras, se elimina la menos importante, se vuelve a entrenar y
       así hasta quedarse con ``min_features``; cada modelo se evalúa con la
       parte del pliegue que se ha dejado fuera.
    2. La media de la métrica en los pliegues para cada número de predictoras
       decide cuántas se seleccionan (``rule``).
    3. La misma eliminación con toda la muestra de entrenamiento da el orden de
       relevancia de las predictoras: se seleccionan las más relevantes.
    4. Se comparan, con los mismos pliegues, el modelo con todas las predictoras
       y el modelo con las seleccionadas, y se entrena este último con toda la
       muestra.

    La importancia de cada predictora es el valor absoluto de sus coeficientes
    o su importancia en el modelo (ver ``list_selection_models``); en un factor
    con varias columnas *dummy* se suman, y el factor entra o sale entero.

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Modelo de ``model_train`` o resultado de ``optimize_model`` (se usa el
        modelo optimizado). Debe dar coeficientes o importancias.
    X : pandas.DataFrame
        Predictoras de entrenamiento con las que se entrenó el modelo (sin
        preprocesar si el modelo lleva su propio preprocesado).
    y : array-like
        Respuesta de entrenamiento.
    metric : str, optional
        Métrica que decide el número de predictoras. Por defecto Recall en
        binaria, Balanced Accuracy en multiclase y SMAPE en regresión.
    rule : {"best", "one_se"}
        ``"best"``: el número de predictoras con la mejor media.
        ``"one_se"``: el menor número cuya media está a menos de un error
        estándar de la mejor (un modelo más sencillo, casi igual de bueno).
    min_features : int
        Número mínimo de predictoras.
    folds : int
        Pliegues de la validación cruzada.
    seed : int, optional
        Semilla de los pliegues. Por defecto, la del modelo (42 si no tenía).
    confidence : float
        Nivel de los intervalos de confianza.
    n_jobs : int, optional
        Procesos en paralelo (``-1`` = todos los núcleos).
    show : bool
        Mostrar las tablas y el gráfico.

    Returns
    -------
    SelectionResult
        Con ``selected`` (predictoras seleccionadas), ``model`` (modelo entrenado
        con ellas), ``table`` (evolución de la métrica), ``comparison`` y
        ``metrics`` (todas las predictoras frente a las seleccionadas),
        ``ranking``, ``importance`` y ``plot()``.
    """
    from .tuning import OptimizationResult

    if isinstance(model, OptimizationResult):
        model = model.model
    if not isinstance(model, TrainedModel):
        raise ValueError("model debe ser el resultado de model_train u optimize_model.")
    task = "regression" if model.task == "regression" else "classification"
    if model.members or model.id in _ENSEMBLES:
        raise ValueError(
            "La selección de predictoras no se aplica a combinaciones de modelos (votación o stacking): "
            "usa un modelo simple de model_train o el optimizado de optimize_model.")
    kind = _importance_kind(model.estimator)
    if kind is None:
        avail = list_selection_models(task)
        yes = list(avail.index[avail["RFE"] == "Yes"])
        raise ValueError(
            f"{model.name} no da coeficientes ni importancias de las variables, así que no admite RFE. "
            f"Modelos que sí lo admiten: {yes}.")
    if rule not in SELECTION_RULES:
        raise ValueError(f"rule debe ser uno de {list(SELECTION_RULES)}.")
    if int(folds) < 2:
        raise ValueError("folds debe ser al menos 2.")
    if not 0 < confidence < 1:
        raise ValueError("confidence debe estar entre 0 y 1.")
    folds = int(folds)
    seed = (model.seed if model.seed is not None else 42) if seed is None else seed

    if not isinstance(X, pd.DataFrame):
        raise ValueError("X debe ser un DataFrame con los nombres de las predictoras.")
    # predictoras: las que usó el modelo (si ya era un modelo con selección, las de partida)
    base = model.unfitted()
    if "select" in base.named_steps:
        variables = list(base.named_steps["select"].columns)
    else:
        variables = list(X.columns)
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"Faltan en X predictoras del modelo: {missing}.")
    if not 1 <= int(min_features) < len(variables):
        raise ValueError(f"min_features debe estar entre 1 y {len(variables) - 1}.")
    min_features = int(min_features)

    ctx = _context(X[variables], y, task, model.pos_label, True if model.has_preprocessor else None,
                   bool(model.class_weights) if model.task == "binary" else None, folds)
    if model.task != ctx.kind:
        raise ValueError(f"{model.name} se entrenó para un problema {model.task}; estos datos son {ctx.kind}.")
    if model.classes and list(model.classes) != list(ctx.classes):
        raise ValueError("Las clases de y no coinciden con las del modelo: usa los mismos datos de entrenamiento.")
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
    # 1. eliminación recursiva dentro de cada pliegue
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

    # 2. número de predictoras
    if mean.isna().all():
        raise RuntimeError(f"No se ha podido calcular {metric} con este modelo.")
    best_n = int(mean.idxmax() if greater else mean.idxmin())
    if rule == "one_se":
        se = sd[best_n] / np.sqrt(k[best_n])
        ok = mean >= mean[best_n] - se if greater else mean <= mean[best_n] + se
        n_sel = int(min(ok[ok].index))
    else:
        n_sel = best_n

    # 3. orden de relevancia con toda la muestra
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        removed, last, _ = _eliminate(base, Xc, yc, sw, variables, min_features)
        full_pipe = _fit(_subset_pipeline(base, variables), Xc, yc, sw)
        imp_all = _variable_importance(full_pipe, Xc[variables], variables)
    if len(last) > 1:  # las que quedan al final, ordenadas por su importancia
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p_last = _fit(_subset_pipeline(base, last), Xc, yc, sw)
            imp_last = _variable_importance(p_last, Xc[last], last)
        last = [last[i] for i in np.argsort(-imp_last, kind="stable")]
    order = last + removed[::-1]  # de más a menos relevante
    selected = order[:n_sel]
    ranking = pd.Series(range(1, len(order) + 1), index=pd.Index(order, name="Predictor"), name="Rank")
    total = imp_all.sum()
    importance = pd.Series(imp_all / total if total > 0 else imp_all, index=pd.Index(variables, name="Predictor"),
                           name="Importance").loc[order].round(4)

    # tabla: predictoras añadidas por orden de relevancia
    rows = []
    for n in sizes:
        added = order[n - 1] if n > min_features else ", ".join(map(str, order[:min_features]))
        rows.append({"Predictor": added, "N": n, "Mean": mean[n], "SD": sd[n], "Lower": lower[n],
                     "Upper": upper[n], "Selected": "*" if n == n_sel else ""})
    best_so_far = mean.cummax() if greater else mean.cummin()  # nunca empeora
    table = pd.DataFrame(rows, index=pd.Index(range(1, len(rows) + 1), name="Step"))
    table.insert(table.columns.get_loc("SD"), "Best so far", best_so_far.to_numpy())
    table = table.round(4)
    path_time = time.perf_counter() - start

    # 4. comparación con los mismos pliegues y modelo final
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
    sel_model = TrainedModel(
        id=model.id, name=names["selected"], task=model.task, pipeline=fitted_sel, metrics=mtable,
        classes=model.classes, pos_label=model.pos_label, class_weights=model.class_weights,
        weighting=model.weighting, seed=seed, _w01=model._w01,
    )
    result = SelectionResult(
        selected=selected, model=sel_model, table=table, comparison=comparison, metrics=metrics,
        ranking=ranking, importance=importance, folds=folds_df.round(4), metric=metric, rule=rule,
        importance_type=_KIND_LABEL[kind], base=model, confidence=confidence, greater_is_better=greater,
    )
    if show:
        _show_selection(result, ctx, folds, path_time, task)
    return result


def _show_selection(res: SelectionResult, ctx, folds, path_time, task):
    from .eda import _show_figure, _show_table

    cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
    ctx.header(res.metric, f"{cvname} on the training sample (n = {len(ctx.y)})")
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
    print(f"Elimination path computed in {path_time:.1f} s; rule: {rule}")
    _show_table(res.table, f"{res.metric} as predictors are added in order of relevance "
                           f"({res.confidence:.0%} CI over {folds} folds; * = selected)")
    print(f"\nSelected predictors ({res.n_selected} of {len(res.ranking)}): {', '.join(map(str, res.selected))}")
    _show_table(res.comparison, f"{res.metric}: all predictors vs selected predictors "
                                f"(same {folds} folds, {res.confidence:.0%} CI)")
    _show_table(res.metrics, "All metrics on the training sample")
    _show_figure(res.plot(), True)
