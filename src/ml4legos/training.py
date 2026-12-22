"""Training of a specific model and combination of models.

* ``model_train`` trains the model chosen by the user (a catalogue identifier
  or any scikit-learn estimator) on the training sample and returns a
  ``TrainedModel`` that can be used for prediction and as the starting point
  for hyperparameter tuning.
* ``model_ensemble`` combines several models with scikit-learn's methods
  (voting, bagging or *stacking*), trains it on the training sample and gives the
  metrics of the ensemble alongside those of each model.

Both functions work for binary classification, multiclass classification and
regression, with the same class weights, metrics and preprocessing as
``compare_models``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (
    BaggingClassifier,
    BaggingRegressor,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.metaestimators import available_if

from ._pipes import final_estimator
from .binary import _WEIGHTED, _context, _fit, _model_ids

__all__ = ["ENSEMBLE_METHODS", "TrainedModel", "model_ensemble", "model_train"]

ENSEMBLE_METHODS = {
    "voting": "Voting: mean of the probabilities (soft) or majority vote (hard); "
              "in regression, mean of the predictions",
    "bagging": "Bagging: copies of one model, each trained with a random sample of the cases",
    "stacking": "Stacking: a final model learns to combine the predictions of the models, "
                "obtained by cross-validation",
}
"""Métodos de combinación disponibles en ``model_ensemble``."""


# =========================================================================== resultado
@dataclass
class TrainedModel:
    """Model trained by ``model_train`` or ``model_ensemble``.

    Attributes
    ----------
    id : str
        Model identifier (from the catalogue, ``"custom"`` or the ensemble method).
    name : str
        Model name.
    task : str
        ``"binary"``, ``"multiclass"`` or ``"regression"``.
    pipeline : sklearn.pipeline.Pipeline
        Trained pipeline (preprocessing, if any, and model).
    metrics : pandas.DataFrame
        Metrics on the training sample (one row; for ensembles, one row per
        model and another for the ensemble).
    classes : list
        Original labels; the pipeline predicts their positions (with two
        classes, 1 = ``pos_label``).
    pos_label
        Positive class in binary classification.
    class_weights : dict or None
        Class weights used.
    weighting : str
        How the weights are applied in the model.
    classes_ : numpy.ndarray
        The same labels as ``classes``, as in scikit-learn.
    seed : int or None
        Seed used.
    balance : str or None
        Resampling method that balances the training sample, if any.
    members : list
        For ensembles, the combined ``TrainedModel`` objects.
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
    balance: str | None = None
    base_id: str | None = None

    @property
    def estimator(self):
        """Final estimator, already trained (the last step of the pipeline).

        Inside the pipeline the classes are the codes ``0, ..., K-1``: their
        original labels, in that order, are in ``classes``.
        """
        return final_estimator(self.pipeline)

    @property
    def classes_(self) -> np.ndarray:
        """Original labels, in the order of the columns of ``predict_proba``."""
        return np.asarray(self.classes, dtype=object)

    def rename(self, name: str, id: str | None = None) -> "TrainedModel":
        """Copy of the model with another name (the one shown in tables and plots).

        Parameters
        ----------
        name : str
            New name.
        id : str, optional
            New identifier in the tables.

        Returns
        -------
        TrainedModel
            The original model does not change.
        """
        metrics = self.metrics.copy()
        old = self.id if self.id in metrics.index else metrics.index[-1]
        metrics.loc[old, "Model"] = name
        if id is not None:
            metrics = metrics.rename(index={old: id})
        return replace(self, name=name, id=id or self.id, metrics=metrics, base_id=self.base_id or self.id)

    def predict(self, X) -> np.ndarray:
        """Predictions for ``X`` with the original labels (or values, in regression).

        Parameters
        ----------
        X : pandas.DataFrame
            Predictors with the same columns as in training.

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
        """Probability of each class for ``X`` (classification only).

        Parameters
        ----------
        X : pandas.DataFrame
            Predictors with the same columns as in training.

        Returns
        -------
        pandas.DataFrame
            One column per class, labelled with its original label.
        """
        if self.task == "regression":
            raise ValueError("predict_proba only exists in classification.")
        if not hasattr(self.pipeline, "predict_proba"):
            raise ValueError(f"{self.name} does not compute probabilities.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P = self.pipeline.predict_proba(X)
        cols = [self.classes[int(c)] for c in self.pipeline.classes_]
        return pd.DataFrame(P, columns=cols, index=getattr(X, "index", None))

    @property
    def has_preprocessor(self) -> bool:
        """True if the model (or every model in the ensemble) carries its own preprocessing."""
        if "preprocessor" in self.pipeline.named_steps:
            return True
        return bool(self.members) and all(m.has_preprocessor for m in self.members)

    def unfitted(self) -> Pipeline:
        """Untrained copy of the pipeline, with the same configuration (to retrain it)."""
        return clone(self.pipeline)

    def get_params(self) -> dict:
        """Hyperparameters of the model (without the preprocessing), with their current values.

        In the pipeline they are called ``model__<name>``, which is how they are
        given in a scikit-learn hyperparameter search.
        """
        step = self.pipeline.named_steps["model"]
        return step.get_params(deep=False)

    def __repr__(self) -> str:
        return f"TrainedModel({self.name!r}, task={self.task!r})\n{self.metrics!r}"

    def _repr_html_(self) -> str:
        return f"<p><b>{self.name}</b> ({self.task})</p>" + self.metrics._repr_html_()


class _SampleWeighted(ClassifierMixin, BaseEstimator):
    """Wrap a pipeline that receives the class weights as ``sample_weight``.

    In this way, inside an ensemble, each model applies its own weights without
    the ensemble having to distribute ``sample_weight``.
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


def _show(ctx, title, table, extra, weighting=None, balance=None):
    from .eda import _show_table

    ctx.header("all available", extra, weighting, balance)
    _show_table(table, title)
    nan_cols = [c for c in table.columns if c != "Time (s)" and table[c].isna().any()]
    if nan_cols:
        why = ("not defined for these values" if ctx.kind == "regression"
               else "the model does not provide probabilities")
        print(f"\nNaN ({why}): {nan_cols}.")


def _class_weight_arg(model: TrainedModel):
    """Value of ``class_weight`` with which a trained model is analysed again."""
    if model.task == "regression":
        return None
    if model.task == "multiclass":
        return "balanced" if model.class_weights else None
    return bool(model.class_weights)


def _metric_names(ctx, metrics):
    return list(ctx.store) if metrics is None else list(dict.fromkeys(ctx.resolve(m) for m in metrics))


# =========================================================================== model_train
def model_train(
    X: pd.DataFrame,
    y,
    model,
    preprocessor=None,
    seed: int | None = 42,
    class_weight: bool | str | None = None,
    pos_label=None,
    task: str | None = None,
    metrics: list[str] | None = None,
    params: dict | None = None,
    show: bool = True,
    balance=None,
    name: str | None = None,
) -> TrainedModel:
    """Train the given model on the training sample.

    The model is trained with the default hyperparameters (or those carried by
    the estimator passed) and with the same class weights as in
    ``compare_models``. The result can be used for prediction (``predict``,
    ``predict_proba``) and as the starting point for hyperparameter tuning
    (``unfitted()`` and ``get_params()``).

    Parameters
    ----------
    X : pandas.DataFrame
        Training predictors: already preprocessed or, if ``preprocessor`` is
        given, unpreprocessed.
    y : array-like
        Training response.
    model : str or estimator
        Identifier of a catalogue model (``list_binary_models`` or
        ``list_regression_models``, for example ``"rf"``) or an untrained
        scikit-learn estimator, with the desired hyperparameters
        (for example ``RandomForestClassifier(n_estimators=500)``).
    preprocessor : transformer, optional
        Preprocessing placed in front of the model (for example
        ``preproces_df(...).pipeline``; it is cloned and refitted with ``X``).
        In this way the trained model receives unpreprocessed data directly.
    seed : int, default 42
        Seed of the random catalogue models.
    class_weight : bool or "balanced", optional
        Class weights of the catalogue models. In binary classification they
        are applied by default (``True``); in multiclass, only with
        ``"balanced"``. ``"balanced"`` also gives equal prior probabilities to
        LDA, QDA, RDA and Naive Bayes, which do not support weights and
        otherwise use the share of each class. With a custom estimator no
        weights are added: it is used as passed.
    pos_label : optional
        Binary classification only: positive class (by default, the minority one).
    task : {"classification", "regression"}, optional
        Type of problem; by default it is inferred from ``y``.
    metrics : list of str, optional
        Metrics computed on the training sample. All by default.
    params : dict, optional
        Hyperparameters that change the default values (scikit-learn names,
        without prefix), for example those of ``optimize_model(...).params``.
    show : bool
        Show the metrics.
    balance : str or sampler, optional
        Resampling method that balances the classes of the training sample
        (``list_balance_methods``: ``"smote"``, ``"ros"``, ``"rus"``,
        ``"nearmiss"``...) or an imbalanced-learn sampler with its own
        parameters. It is a step of the pipeline between the preprocessing and
        the model that only acts while training, and it replaces the class
        weights. The metrics are computed on the original sample. Requires
        ``pip install "ml4legos[balance]"``.
    name : str, optional
        Name of the model in tables and plots (that of the catalogue by default).

    Returns
    -------
    TrainedModel
        With the trained ``pipeline``, ``metrics``, ``predict``, ``predict_proba``,
        ``unfitted()`` and ``get_params()``.
    """
    from .balancing import _add_balance, _balance_weights, _sampler

    ctx = _context(X, y, task, pos_label, preprocessor, _balance_weights(balance, class_weight))
    _balance_weights(balance, None, ctx.kind)
    if isinstance(model, str):
        registry = ctx.models()
        mid = _model_ids([model], None, registry)[0]
        pipe, how = ctx.pipeline(mid, seed, preprocessor)
        label = registry[0][mid].name
    elif hasattr(model, "fit"):
        last = final_estimator(model)
        own = getattr(last, "get_params", dict)().get("class_weight") is not None
        mid, label, how = "custom", type(last).__name__, "estimator" if own else "none"
        steps = [("model", clone(model))]
        if preprocessor is not None:
            steps.insert(0, ("preprocessor", clone(preprocessor)))
        pipe = Pipeline(steps)
    else:
        raise ValueError("model must be a catalogue identifier or a scikit-learn estimator.")
    if params:
        valid = pipe.named_steps["model"].get_params(deep=True)
        unknown = [p for p in params if p not in valid]
        if unknown:
            raise ValueError(f"Unknown hyperparameters for {label}: {unknown}.")
        pipe.set_params(**{f"model__{k}": v for k, v in params.items()})
    base_id, balance_name = mid, None
    if balance is not None:
        key, balance_name, _ = _sampler(balance, seed)
        pipe = _add_balance(pipe, balance, seed)
        mid, label = f"{mid}+{key}", f"{label} + {balance_name}"
    name = name or label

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
        class_weights=ctx.weights if ctx.class_weight and how in _WEIGHTED else None,
        weighting=how, seed=seed, _w01=ctx.w01, balance=balance_name, base_id=base_id,
    )
    if show:
        _show(ctx, f"{name}: metrics on the training sample", table,
              f"training sample (n = {len(ctx.y)})", how, balance_name)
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
    seed: int | None = 42,
    class_weight: bool | None = None,
    pos_label=None,
    task: str | None = None,
    metrics: list[str] | None = None,
    name: str | None = None,
    n_jobs: int | None = None,
    show: bool = True,
    n_estimators: int = 50,
    max_samples: float = 1.0,
    max_features: float = 1.0,
) -> TrainedModel:
    """Combine several models with scikit-learn's methods and train the ensemble.

    Methods (``ENSEMBLE_METHODS``):

    * ``"voting"``: ``VotingClassifier`` / ``VotingRegressor``. In
      classification, ``voting="soft"`` averages the probabilities of the
      models and ``"hard"`` takes the most voted class; in regression the
      predictions are averaged. ``weights`` gives more weight to some models.
    * ``"stacking"``: ``StackingClassifier`` / ``StackingRegressor``. A final
      model (by default logistic regression in classification, with the same
      class weights in binary, and ``RidgeCV`` in regression) learns to combine
      the predictions of the models, which are obtained by cross-validation
      with ``folds`` folds to avoid overfitting.
    * ``"bagging"``: ``BaggingClassifier`` / ``BaggingRegressor``. Only **one**
      model, of which ``n_estimators`` copies are trained, each with a bootstrap
      sample of the cases; their predictions are averaged. It reduces the
      variance of unstable models, such as trees. The cases left out of each
      sample give the out-of-bag (OOB) estimate, without cross-validation.

    Each model keeps its configuration (preprocessing, hyperparameters and class
    weights) and is retrained inside the ensemble with ``X`` and ``y``. The
    results table gives the metrics on the training sample for each model and
    for the ensemble; to compare them on unseen data, pass the result to
    ``cv_models``.

    Parameters
    ----------
    models : list
        At least two models (only one with ``"bagging"``): ``TrainedModel`` objects from ``model_train`` or
        catalogue identifiers (trained with ``model_train``).
    X : pandas.DataFrame
        Training predictors (unpreprocessed if the models carry preprocessing;
        otherwise, already preprocessed).
    y : array-like
        Training response.
    method : {"voting", "bagging", "stacking"}
        Combination method.
    voting : {"soft", "hard"}, optional
        Classification with ``method="voting"`` only. ``"soft"`` by default if
        every model computes probabilities and ``"hard"`` if any does not.
    weights : list of float, optional
        ``method="voting"`` only: weight of each model in the vote.
    final_estimator : estimator, optional
        ``method="stacking"`` only: model that combines the predictions.
    folds : int
        ``method="stacking"`` only: folds used to obtain the models' predictions.
    preprocessor : transformer, optional
        Preprocessing for the models given by identifier.
    seed : int, default 42
        Seed of the models given by identifier and of the folds.
    class_weight : bool, optional
        Class weights for the models given by identifier (binary).
    pos_label : optional
        Positive class in binary classification.
    task : {"classification", "regression"}, optional
        Type of problem; by default it is inferred from ``y``.
    metrics : list of str, optional
        Metrics in the table. All by default.
    name : str, optional
        Name of the ensemble in the table (by default, the method and the models).
    n_jobs : int, optional
        Models trained in parallel.
    show : bool
        Show the metrics table.
    n_estimators : int
        ``"bagging"`` only: number of copies of the model.
    max_samples, max_features : float
        ``"bagging"`` only: share of the cases and of the model columns that
        each copy uses.

    Returns
    -------
    TrainedModel
        The trained ensemble. ``metrics`` has one row per model and a last row
        with the ensemble; ``members`` stores the models.
    """
    if method not in ENSEMBLE_METHODS:
        raise ValueError(f"method must be one of {list(ENSEMBLE_METHODS)}.")
    if method == "bagging":
        if isinstance(models, (str, TrainedModel)) or hasattr(models, "fit"):
            models = [models]
        if len(models) != 1:
            raise ValueError("Bagging uses copies of only one model: pass a list with one model.")
        if weights is not None or voting is not None:
            raise ValueError("weights and voting are only used with method='voting'.")
        return _bagging(models[0], X, y, n_estimators, max_samples, max_features, preprocessor, seed,
                        class_weight, pos_label, task, metrics, name, n_jobs, show)
    if not isinstance(models, (list, tuple)) or len(models) < 2:
        raise ValueError("At least two models are needed to combine them.")
    own_prep = all(isinstance(m, TrainedModel) and m.has_preprocessor for m in models)
    ctx = _context(X, y, task, pos_label, preprocessor if preprocessor is not None or not own_prep else True,
                   class_weight)
    task_arg = "regression" if ctx.kind == "regression" else "classification"
    members = [_as_member(m, X, y, preprocessor, seed, class_weight, pos_label, task_arg)
               for m in models]
    for m in members:
        if m.task != ctx.kind or (ctx.kind != "regression" and list(m.classes) != list(ctx.classes)):
            raise ValueError(
                f"Model {m.name} was trained for another problem ({m.task}, classes {m.classes}); "
                f"these data are {ctx.kind}" + (f" with classes {ctx.classes}." if ctx.classes else ".")
            )
    ids, seen = [], {}
    for m in members:  # unique identifiers
        seen[m.id] = seen.get(m.id, 0) + 1
        ids.append(m.id if seen[m.id] == 1 else f"{m.id}_{seen[m.id]}")
    estimators = [(i, _member_estimator(m)) for i, m in zip(ids, members)]
    if weights is not None and len(weights) != len(members):
        raise ValueError(f"weights must have {len(members)} values, one per model.")

    regression = ctx.kind == "regression"
    if method == "voting":
        if regression:
            if voting is not None:
                raise ValueError("voting is only used in classification.")
            ens, label = VotingRegressor(estimators, weights=weights, n_jobs=n_jobs), "Voting"
        else:
            all_proba = all(hasattr(e, "predict_proba") for _, e in estimators)
            if voting is None:
                voting = "soft" if all_proba else "hard"
            if voting == "soft" and not all_proba:
                lacking = [m.name for (_, e), m in zip(estimators, members) if not hasattr(e, "predict_proba")]
                raise ValueError(f"voting='soft' needs probabilities and these do not compute them: {lacking}. "
                                 "Use voting='hard' or remove those models.")
            ens = VotingClassifier(estimators, voting=voting, weights=weights, n_jobs=n_jobs)
            label = f"Voting ({voting})"
    else:
        if weights is not None or voting is not None:
            raise ValueError("weights and voting are only used with method='voting'.")
        if regression:
            cv = KFold(n_splits=folds, shuffle=True, random_state=seed)
            ens = StackingRegressor(estimators, final_estimator=final_estimator or RidgeCV(),
                                    cv=cv, n_jobs=n_jobs)
        else:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
            if final_estimator is None:
                # In binary with weights, the final model uses them too; otherwise it would ignore the minority class.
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


def _bagging(model, X, y, n_estimators, max_samples, max_features, preprocessor, seed, class_weight, pos_label,
             task, metrics, name, n_jobs, show) -> TrainedModel:
    """Bagging of one model. The preprocessing is fitted once, before the resampling."""
    ctx = _context(X, y, task, pos_label,
                   True if isinstance(model, TrainedModel) and model.has_preprocessor else preprocessor, class_weight)
    regression = ctx.kind == "regression"
    member = _as_member(model, X, y, preprocessor, seed, class_weight, pos_label,
                        "regression" if regression else "classification")
    if member.task != ctx.kind or (not regression and list(member.classes) != list(ctx.classes)):
        raise ValueError(f"Model {member.name} was trained for another problem ({member.task}).")
    pipe = member.unfitted()
    outer = [(n, s) for n, s in pipe.steps if n in ("select", "preprocessor")]
    inner = type(pipe)([(n, s) for n, s in pipe.steps if n not in ("select", "preprocessor")])
    if member.weighting == "sample_weight":
        inner = _SampleWeighted(inner, member._w01)
    elif len(inner.steps) == 1:
        inner = inner[-1]
    kw = {"n_estimators": n_estimators, "max_samples": max_samples, "max_features": max_features,
          "oob_score": True, "random_state": seed, "n_jobs": n_jobs}
    est = BaggingRegressor(inner, **kw) if regression else BaggingClassifier(inner, **kw)
    pipe = Pipeline(outer + [("model", est)])
    start = time.perf_counter()
    fitted = _fit(pipe, ctx.X, ctx.y, None)
    elapsed = time.perf_counter() - start
    names = _metric_names(ctx, metrics)
    name = name or f"Bagging: {n_estimators} x {member.name}"
    rows = [{"ID": member.id, "Model": member.name, **ctx.score(member.pipeline, ctx.X, ctx.y, names)},
            {"ID": "bagging", "Model": name, **ctx.score(fitted, ctx.X, ctx.y, names)}]
    table = pd.DataFrame(rows).set_index("ID").round(4)
    result = TrainedModel(
        id="bagging", name=name, task=ctx.kind, pipeline=fitted, metrics=table, classes=ctx.classes,
        pos_label=ctx.pos_label, class_weights=member.class_weights, weighting="per model", seed=seed,
        members=[member], _w01=ctx.w01, base_id="bagging",
    )
    if show:
        _show(ctx, f"{name}: metrics on the training sample (last row = bagging)", table,
              f"training sample (n = {len(ctx.y)})", member.weighting, member.balance)
        print(f"Out-of-bag {'R2' if regression else 'accuracy'}: {fitted[-1].oob_score_:.4f} "
              f"(trained in {elapsed:.1f} s)")
    return result
