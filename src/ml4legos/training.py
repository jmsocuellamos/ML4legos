"""Entrenamiento de un modelo concreto y combinación de modelos.

* ``model_train`` entrena el modelo que elige el usuario (un identificador del
  catálogo o cualquier estimador de scikit-learn) con la muestra de
  entrenamiento y devuelve un ``TrainedModel`` que sirve para predecir y como
  punto de partida del ajuste de hiperparámetros.
* ``model_ensemble`` combina varios modelos con los métodos de scikit-learn
  (votación o *stacking*), lo entrena con la muestra de entrenamiento y da las
  métricas de la combinación junto a las de cada modelo.

Las dos funciones sirven para clasificación binaria, multiclase y regresión,
con los mismos pesos de clase, métricas y preprocesado que ``compare_models``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if

from .binary import _context, _fit, _model_ids

__all__ = ["ENSEMBLE_METHODS", "TrainedModel", "model_ensemble", "model_train"]

ENSEMBLE_METHODS = {
    "voting": "Votación: media de las probabilidades (soft) o voto mayoritario (hard); "
              "en regresión, media de las predicciones",
    "stacking": "Stacking: un modelo final aprende a combinar las predicciones de los modelos, "
                "obtenidas por validación cruzada",
}
"""Métodos de combinación disponibles en ``model_ensemble``."""


# =========================================================================== resultado
@dataclass
class TrainedModel:
    """Modelo entrenado por ``model_train`` o ``model_ensemble``.

    Attributes
    ----------
    id : str
        Identificador del modelo (del catálogo, ``"custom"`` o el método de combinación).
    name : str
        Nombre del modelo.
    task : str
        ``"binary"``, ``"multiclass"`` o ``"regression"``.
    pipeline : sklearn.pipeline.Pipeline
        Pipeline entrenado (preprocesado, si lo hay, y modelo).
    metrics : pandas.DataFrame
        Métricas sobre la muestra de entrenamiento (una fila; en las
        combinaciones, una fila por modelo y otra para la combinación).
    classes : list
        Etiquetas originales; el pipeline predice sus posiciones (con dos
        clases, 1 = ``pos_label``).
    pos_label
        Clase positiva en clasificación binaria.
    class_weights : dict or None
        Pesos de clase usados.
    weighting : str
        Cómo se aplican los pesos en el modelo.
    seed : int or None
        Semilla usada.
    members : list
        En las combinaciones, los ``TrainedModel`` combinados.
    """

    id: str
    name: str
    task: str
    pipeline: Pipeline
    metrics: pd.DataFrame
    classes: list = field(default_factory=list)
    pos_label: object = None
    class_weights: dict | None = None
    weighting: str = "none"
    seed: int | None = None
    members: list = field(default_factory=list)
    _w01: dict | None = field(default=None, repr=False)

    @property
    def estimator(self):
        """Estimador final ya entrenado (el último paso del pipeline)."""
        return self.pipeline[-1]

    def predict(self, X) -> np.ndarray:
        """Predicciones para ``X`` con las etiquetas originales (o valores, en regresión).

        Parameters
        ----------
        X : pandas.DataFrame
            Predictoras con las mismas columnas que en el entrenamiento.

        Returns
        -------
        numpy.ndarray
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pred = self.pipeline.predict(X)
        if self.task == "regression":
            return np.asarray(pred, dtype=float).ravel()
        return np.asarray(self.classes, dtype=object)[np.asarray(pred).astype(int)]

    def predict_proba(self, X) -> pd.DataFrame:
        """Probabilidad de cada clase para ``X`` (solo clasificación).

        Parameters
        ----------
        X : pandas.DataFrame
            Predictoras con las mismas columnas que en el entrenamiento.

        Returns
        -------
        pandas.DataFrame
            Una columna por clase, con su etiqueta original.
        """
        if self.task == "regression":
            raise ValueError("predict_proba solo existe en clasificación.")
        if not hasattr(self.pipeline, "predict_proba"):
            raise ValueError(f"{self.name} no calcula probabilidades.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = self.pipeline.predict_proba(X)
        cols = [self.classes[int(c)] for c in self.pipeline.classes_]
        return pd.DataFrame(P, columns=cols, index=getattr(X, "index", None))

    @property
    def has_preprocessor(self) -> bool:
        """True si el modelo (o todos los de la combinación) lleva su propio preprocesado."""
        if "preprocessor" in self.pipeline.named_steps:
            return True
        return bool(self.members) and all(m.has_preprocessor for m in self.members)

    def unfitted(self) -> Pipeline:
        """Copia del pipeline sin entrenar, con la misma configuración (para volver a entrenarlo)."""
        return clone(self.pipeline)

    def get_params(self) -> dict:
        """Hiperparámetros del modelo (sin el preprocesado), con sus valores actuales.

        En el pipeline se llaman ``model__<nombre>``, que es como se indican en
        una búsqueda de hiperparámetros de scikit-learn.
        """
        step = self.pipeline.named_steps["model"]
        return step.get_params(deep=False)

    def __repr__(self) -> str:
        return f"TrainedModel({self.name!r}, task={self.task!r})\n{self.metrics!r}"

    def _repr_html_(self) -> str:
        return f"<p><b>{self.name}</b> ({self.task})</p>" + self.metrics._repr_html_()


class _SampleWeighted(ClassifierMixin, BaseEstimator):
    """Envuelve un pipeline que recibe los pesos de clase como ``sample_weight``.

    Así, dentro de una combinación, cada modelo aplica sus propios pesos sin que
    la combinación tenga que repartir ``sample_weight``.
    """

    def __init__(self, estimator=None, weights=None):
        self.estimator = estimator
        self.weights = weights

    def fit(self, X, y):
        sw = np.array([self.weights[int(c)] for c in y])
        self.estimator_ = _fit(self.estimator, X, y, sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)


def _show(ctx, title, table, extra):
    from .eda import _show_table

    ctx.header("all available", extra)
    _show_table(table, title)
    nan_cols = [c for c in table.columns if c != "Time (s)" and table[c].isna().any()]
    if nan_cols:
        why = ("not defined for these values" if ctx.kind == "regression"
               else "the model does not provide probabilities")
        print(f"\nNaN ({why}): {nan_cols}.")


def _metric_names(ctx, metrics):
    return list(ctx.store) if metrics is None else list(dict.fromkeys(ctx.resolve(m) for m in metrics))


# =========================================================================== model_train
def model_train(
    X: pd.DataFrame,
    y,
    model,
    preprocessor=None,
    seed: int | None = None,
    class_weight: bool | None = None,
    pos_label=None,
    task: str | None = None,
    metrics: list[str] | None = None,
    params: dict | None = None,
    show: bool = True,
) -> TrainedModel:
    """Entrena el modelo indicado con la muestra de entrenamiento.

    El modelo se entrena con los hiperparámetros por defecto (o los que traiga
    el estimador que se pase) y con los mismos pesos de clase que en
    ``compare_models``. El resultado sirve para predecir (``predict``,
    ``predict_proba``) y como punto de partida del ajuste de hiperparámetros
    (``unfitted()`` y ``get_params()``).

    Parameters
    ----------
    X : pandas.DataFrame
        Predictoras de entrenamiento: ya preprocesadas o, si se indica
        ``preprocessor``, sin preprocesar.
    y : array-like
        Respuesta de entrenamiento.
    model : str or estimator
        Identificador de un modelo del catálogo (``list_binary_models`` o
        ``list_regression_models``, por ejemplo ``"rf"``) o un estimador de
        scikit-learn sin entrenar, con los hiperparámetros que se quieran
        (por ejemplo ``RandomForestClassifier(n_estimators=500)``).
    preprocessor : transformer, optional
        Preprocesado que se coloca delante del modelo (por ejemplo
        ``preproces_df(...).pipeline``; se clona y se vuelve a ajustar con ``X``).
        Así el modelo entrenado recibe directamente datos sin preprocesar.
    seed : int, optional
        Semilla de los modelos aleatorios del catálogo.
    class_weight : bool, optional
        Solo en clasificación binaria: aplicar los pesos de clase (por defecto
        sí, con los modelos del catálogo). Con un estimador propio no se
        añaden pesos: se usa tal como se pasa.
    pos_label : optional
        Solo en clasificación binaria: clase positiva (por defecto, la minoritaria).
    task : {"classification", "regression"}, optional
        Tipo de problema; por defecto se deduce de ``y``.
    metrics : list of str, optional
        Métricas que se calculan sobre la muestra de entrenamiento. Por defecto, todas.
    params : dict, optional
        Hiperparámetros que cambian los valores por defecto (nombres de
        scikit-learn, sin prefijo), por ejemplo los de ``optimize_model(...).params``.
    show : bool
        Mostrar las métricas.

    Returns
    -------
    TrainedModel
        Con ``pipeline`` entrenado, ``metrics``, ``predict``, ``predict_proba``,
        ``unfitted()`` y ``get_params()``.
    """
    ctx = _context(X, y, task, pos_label, preprocessor, class_weight)
    if isinstance(model, str):
        registry = ctx.models()
        mid = _model_ids([model], None, registry)[0]
        pipe, how = ctx.pipeline(mid, seed, preprocessor)
        name = registry[0][mid].name
    elif hasattr(model, "fit"):
        mid, name, how = "custom", type(model).__name__, "none"
        steps = [("model", clone(model))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
    else:
        raise ValueError("model debe ser un identificador del catálogo o un estimador de scikit-learn.")
    if params:
        valid = pipe.named_steps["model"].get_params(deep=True)
        unknown = [p for p in params if p not in valid]
        if unknown:
            raise ValueError(f"Hiperparámetros desconocidos para {name}: {unknown}.")
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})

    start = time.perf_counter()
    fitted = _fit(pipe, ctx.X, ctx.y, ctx.sw_all if how == "sample_weight" else None)
    elapsed = time.perf_counter() - start
    names = _metric_names(ctx, metrics)
    row = ctx.score(fitted, ctx.X, ctx.y, names)
    table = pd.DataFrame([{"ID": mid, "Model": name, **row, "Time (s)": round(elapsed, 2)}]
                         ).set_index("ID").round(4)
    result = TrainedModel(
        id=mid, name=name, task=ctx.kind, pipeline=fitted, metrics=table, classes=ctx.classes,
        pos_label=ctx.pos_label,
        class_weights=ctx.weights if ctx.class_weight and mid != "custom" else None,
        weighting=how, seed=seed, _w01=ctx.w01,
    )
    if show:
        _show(ctx, f"{name}: metrics on the training sample", table,
              f"training sample (n = {len(ctx.y)})")
    return result


# =========================================================================== model_ensemble
def _as_member(m, X, y, preprocessor, seed, class_weight, pos_label, task):
    if isinstance(m, TrainedModel):
        return m
    return model_train(X, y, m, preprocessor=preprocessor, seed=seed, class_weight=class_weight,
                       pos_label=pos_label, task=task, show=False)


def _member_estimator(m: TrainedModel):
    pipe = m.unfitted()
    if m.weighting == "sample_weight":
        return _SampleWeighted(pipe, m._w01)
    return pipe


def model_ensemble(
    models: list,
    X: pd.DataFrame,
    y,
    method: str = "voting",
    voting: str | None = None,
    weights: list[float] | None = None,
    final_estimator=None,
    folds: int = 5,
    preprocessor=None,
    seed: int | None = None,
    class_weight: bool | None = None,
    pos_label=None,
    task: str | None = None,
    metrics: list[str] | None = None,
    name: str | None = None,
    n_jobs: int | None = None,
    show: bool = True,
) -> TrainedModel:
    """Combina varios modelos con los métodos de scikit-learn y entrena la combinación.

    Métodos (``ENSEMBLE_METHODS``):

    * ``"voting"``: ``VotingClassifier`` / ``VotingRegressor``. En
      clasificación, ``voting="soft"`` promedia las probabilidades de los
      modelos y ``"hard"`` toma la clase más votada; en regresión se promedian
      las predicciones. ``weights`` da más peso a unos modelos que a otros.
    * ``"stacking"``: ``StackingClassifier`` / ``StackingRegressor``. Un modelo
      final (por defecto regresión logística en clasificación, con los mismos
      pesos de clase en binaria, y ``RidgeCV`` en regresión) aprende a combinar las predicciones de los modelos, que se
      obtienen por validación cruzada con ``folds`` pliegues para no sobreajustar.

    Cada modelo conserva su configuración (preprocesado, hiperparámetros y pesos
    de clase) y se vuelve a entrenar dentro de la combinación con ``X`` e ``y``.
    La tabla de resultados da las métricas sobre la muestra de entrenamiento de
    cada modelo y de la combinación; para compararlos con datos no vistos,
    pasa el resultado a ``cv_models``.

    Parameters
    ----------
    models : list
        Al menos dos modelos: ``TrainedModel`` de ``model_train`` o
        identificadores del catálogo (se entrenan con ``model_train``).
    X : pandas.DataFrame
        Predictoras de entrenamiento (sin preprocesar si los modelos llevan
        preprocesado; si no, ya preprocesadas).
    y : array-like
        Respuesta de entrenamiento.
    method : {"voting", "stacking"}
        Método de combinación.
    voting : {"soft", "hard"}, optional
        Solo clasificación con ``method="voting"``. Por defecto ``"soft"`` si
        todos los modelos calculan probabilidades y ``"hard"`` si alguno no.
    weights : list of float, optional
        Solo ``method="voting"``: peso de cada modelo en la votación.
    final_estimator : estimator, optional
        Solo ``method="stacking"``: modelo que combina las predicciones.
    folds : int
        Solo ``method="stacking"``: pliegues para obtener las predicciones de los modelos.
    preprocessor : transformer, optional
        Preprocesado para los modelos que se indican por identificador.
    seed : int, optional
        Semilla de los modelos indicados por identificador y de los pliegues.
    class_weight : bool, optional
        Pesos de clase para los modelos indicados por identificador (binaria).
    pos_label : optional
        Clase positiva en clasificación binaria.
    task : {"classification", "regression"}, optional
        Tipo de problema; por defecto se deduce de ``y``.
    metrics : list of str, optional
        Métricas de la tabla. Por defecto, todas.
    name : str, optional
        Nombre de la combinación en la tabla (por defecto, el método y los modelos).
    n_jobs : int, optional
        Modelos que se entrenan en paralelo.
    show : bool
        Mostrar la tabla de métricas.

    Returns
    -------
    TrainedModel
        La combinación entrenada. ``metrics`` tiene una fila por modelo y una
        última fila con la combinación; ``members`` guarda los modelos.
    """
    if method not in ENSEMBLE_METHODS:
        raise ValueError(f"method debe ser uno de {list(ENSEMBLE_METHODS)}.")
    if not isinstance(models, (list, tuple)) or len(models) < 2:
        raise ValueError("Hacen falta al menos dos modelos para combinarlos.")
    own_prep = all(isinstance(m, TrainedModel) and m.has_preprocessor for m in models)
    ctx = _context(X, y, task, pos_label, preprocessor if preprocessor is not None or not own_prep else True,
                   class_weight)
    task_arg = "regression" if ctx.kind == "regression" else "classification"
    members = [_as_member(m, X, y, preprocessor, seed, class_weight, pos_label, task_arg)
               for m in models]
    for m in members:
        if m.task != ctx.kind or (ctx.kind != "regression" and list(m.classes) != list(ctx.classes)):
            raise ValueError(
                f"El modelo {m.name} se entrenó para otro problema ({m.task}, clases {m.classes}); "
                f"estos datos son {ctx.kind}" + (f" con clases {ctx.classes}." if ctx.classes else ".")
            )
    ids, seen = [], {}
    for m in members:  # identificadores únicos
        seen[m.id] = seen.get(m.id, 0) + 1
        ids.append(m.id if seen[m.id] == 1 else f"{m.id}_{seen[m.id]}")
    estimators = [(i, _member_estimator(m)) for i, m in zip(ids, members)]
    if weights is not None and len(weights) != len(members):
        raise ValueError(f"weights debe tener {len(members)} valores, uno por modelo.")

    regression = ctx.kind == "regression"
    if method == "voting":
        if regression:
            if voting is not None:
                raise ValueError("voting solo se usa en clasificación.")
            ens, label = VotingRegressor(estimators, weights=weights, n_jobs=n_jobs), "Voting"
        else:
            all_proba = all(hasattr(e, "predict_proba") for _, e in estimators)
            if voting is None:
                voting = "soft" if all_proba else "hard"
            if voting == "soft" and not all_proba:
                lacking = [m.name for (_, e), m in zip(estimators, members) if not hasattr(e, "predict_proba")]
                raise ValueError(f"voting='soft' necesita probabilidades y no las calculan: {lacking}. "
                                 "Usa voting='hard' o quita esos modelos.")
            ens = VotingClassifier(estimators, voting=voting, weights=weights, n_jobs=n_jobs)
            label = f"Voting ({voting})"
    else:
        if weights is not None or voting is not None:
            raise ValueError("weights y voting solo se usan con method='voting'.")
        if regression:
            cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
            ens = StackingRegressor(estimators, final_estimator=final_estimator or RidgeCV(),
                                    cv=cv, n_jobs=n_jobs)
        else:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            if final_estimator is None:
                # En binaria con pesos, el modelo final también los usa; si no, ignoraría la clase minoritaria.
                cw = dict(ctx.w01) if ctx.kind == "binary" and ctx.class_weight else None
                final_estimator = LogisticRegression(max_iter=1000, class_weight=cw)
            ens = StackingClassifier(estimators, final_estimator=final_estimator, cv=cv, n_jobs=n_jobs)
        final = type(ens.final_estimator).__name__
        label = f"Stacking ({final})"
    ens_name = name or f"{label}: {' + '.join(ids)}"

    pipe = Pipeline([("model", ens)])
    start = time.perf_counter()
    fitted = _fit(pipe, ctx.X, ctx.y, None)
    elapsed = time.perf_counter() - start

    names = _metric_names(ctx, metrics)
    rows = []
    for i, m in zip(ids, members):
        est = fitted[-1].named_estimators_[i]
        rows.append({"ID": i, "Model": m.name, **ctx.score(est, ctx.X, ctx.y, names)})
    rows.append({"ID": method, "Model": ens_name, **ctx.score(fitted, ctx.X, ctx.y, names),
                 "Time (s)": round(elapsed, 2)})
    table = pd.DataFrame(rows).set_index("ID").round(4).drop(columns="Time (s)")

    result = TrainedModel(
        id=method, name=ens_name, task=ctx.kind, pipeline=fitted, metrics=table,
        classes=ctx.classes, pos_label=ctx.pos_label,
        class_weights=ctx.weights if ctx.class_weight else None, weighting="per model",
        seed=seed, members=members, _w01=ctx.w01,
    )
    if show:
        _show(ctx, f"{ens_name}: metrics on the training sample (last row = combination)", table,
              f"training sample (n = {len(ctx.y)})")
    return result
