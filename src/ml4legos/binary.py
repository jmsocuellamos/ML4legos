"""Training and comparison of classification models (binary and multiclass).

The functions detect the number of classes of the response: with two they use
the binary metrics (``list_binary_metrics``, positive class = minority) and with
more than two the multiclass ones (``list_multiclass_metrics``, *macro*
averages), with Balanced Accuracy as the default metric.

Two steps:

* ``compare_models`` trains every model in the catalogue (or those given), with
  their default hyperparameters, on the whole training sample, without folds,
  and returns a table with the models in rows and the metrics in columns,
  sorted by the chosen metric (Recall by default).
* ``cv_models`` evaluates a single metric with stratified cross-validation (10
  folds by default), with the preprocessing fitted within each fold, and returns
  the mean, standard deviation and confidence interval of each model, with its
  plot.

Class weights
-------------
In binary classification, by default the majority class gets weight 1 and the
minority class ``a = n_majority / n_minority``. In multiclass no weights are used
unless ``class_weight="balanced"``, which gives each class ``k`` the weight
``n_largest / n_k``.
Depending on the model, the weight is applied as follows:

* ``class_weight`` (or ``class_weights`` in CatBoost) when the model supports it.
* ``sample_weight`` in ``fit`` when the model has no ``class_weight``
  (Gradient Boosting, AdaBoost, XGBoost and CatBoost, whose ``class_weights``
  cannot be cloned with scikit-learn).
* LDA, QDA, RDA and Naive Bayes do not support weights: they use the proportion of
  each class in the training sample as prior probabilities. With
  ``class_weight="balanced"`` they use the same prior probability for every
  class, which has the same effect as the weights in the other models.
* K neighbours does not support class weights: it is trained without them.
"""

from __future__ import annotations

import inspect
import re
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, clone
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as skm
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ._rda import RegularizedDiscriminantAnalysis

__all__ = [
    "BINARY_WEIGHTING",
    "CVResult",
    "ModelComparison",
    "binary_class_weights",
    "class_weights",
    "list_multiclass_metrics",
    "register_multiclass_metric",
    "compare_models",
    "cv_models",
    "list_binary_metrics",
    "list_binary_models",
    "register_binary_metric",
    "register_binary_model",
]

BINARY_WEIGHTING = {
    "class_weight": "class_weight (1 for the majority class, a for the minority class)",
    "sample_weight": "sample_weight in fit (1 for the majority class, a for the minority class)",
    "priors": "prior probabilities = share of each class (equal with class_weight='balanced')",
    "equal_priors": "the same prior probability for every class",
    "none": "no weights (the model does not support them)",
}
"""Formas de aplicar los pesos de clase según el modelo."""


# =========================================================================== models
@dataclass
class BinaryModelSpec:
    id: str
    name: str
    family: str
    factory: Callable[[int | None], BaseEstimator]
    weighting: str = "class_weight"
    weight_param: str = "class_weight"
    requires: str | None = None


_MODELS: dict[str, BinaryModelSpec] = {}


def register_binary_model(
    id: str,
    name: str,
    factory: Callable[[int | None], BaseEstimator],
    family: str = "Other",
    weighting: str = "class_weight",
    weight_param: str = "class_weight",
    overwrite: bool = False,
) -> None:
    """Add a model to the binary classification catalogue.

    Parameters
    ----------
    id : str
        Short identifier used in ``models=`` (for example ``"mine"``).
    name : str
        Name shown in the table and in the plot.
    factory : callable
        Function ``factory(seed)`` that returns the untrained estimator.
    family : str
        Model family (informative only: shown in ``list_binary_models``).
    weighting : {"class_weight", "sample_weight", "priors", "equal_priors", "none"}
        How the class weights are applied (see ``BINARY_WEIGHTING``).
    weight_param : str
        Name of the estimator parameter that receives the weights when
        ``weighting="class_weight"`` (``"class_weight"`` almost always).
    overwrite : bool
        Replace an existing model with the same ``id``.
    """
    if weighting not in BINARY_WEIGHTING:
        raise ValueError(
            f"weighting must be one of {list(BINARY_WEIGHTING)}; got {weighting!r}."
        )
    if id in _MODELS and not overwrite:
        raise ValueError(f"Model '{id}' already exists. Use overwrite=True to replace it.")
    _MODELS[id] = BinaryModelSpec(id, name, family, factory, weighting, weight_param)


def _logistic(kind: str, seed):
    """Logistic regression compatible with scikit-learn 1.7 to 1.9.

    Since version 1.8 ``penalty`` is deprecated: the penalty is given with
    ``l1_ratio`` and ``C=np.inf`` is equivalent to no penalty.
    """
    _pen = inspect.signature(LogisticRegression).parameters.get("penalty")
    new_api = _pen is None or _pen.default == "deprecated"  # 1.10 ya no tiene penalty
    if kind == "none":
        kw = {"C": np.inf} if new_api else {"penalty": None}
    elif kind == "l2":
        kw = {}
    elif kind == "l1":
        kw = {"l1_ratio": 1.0, "solver": "liblinear"} if new_api else {"penalty": "l1", "solver": "liblinear"}
    else:  # elastic-net
        kw = {"l1_ratio": 0.5, "solver": "saga"}
        if not new_api:
            kw["penalty"] = "elasticnet"
    return LogisticRegression(random_state=seed, **kw)


def _register_defaults() -> None:
    reg = register_binary_model
    reg("lr", "Logistic Regression", lambda s: _logistic("none", s), "Linear")
    reg("ridge", "Logistic Regression (Ridge, L2)", lambda s: _logistic("l2", s), "Linear")
    reg("lasso", "Logistic Regression (Lasso, L1)", lambda s: _logistic("l1", s), "Linear")
    reg("enet", "Logistic Regression (Elastic-Net)", lambda s: _logistic("enet", s), "Linear")
    reg("lda", "Linear Discriminant Analysis", lambda s: LinearDiscriminantAnalysis(),
        "Discriminant", weighting="priors")
    reg("qda", "Quadratic Discriminant Analysis", lambda s: QuadraticDiscriminantAnalysis(),
        "Discriminant", weighting="priors")
    reg("rda", "Regularized Discriminant Analysis",
        lambda s: RegularizedDiscriminantAnalysis(lam=0.5), "Discriminant", weighting="priors")
    reg("nb", "Naive Bayes (Gaussian)", lambda s: GaussianNB(), "Naive Bayes", weighting="priors")
    reg("knn", "K Neighbors", lambda s: KNeighborsClassifier(), "Neighbors", weighting="none")
    reg("svm_linear", "SVM (linear)", lambda s: LinearSVC(random_state=s), "SVM")
    reg("svm_rbf", "SVM (RBF kernel)", lambda s: SVC(kernel="rbf", random_state=s), "SVM")
    reg("dt", "Decision Tree", lambda s: DecisionTreeClassifier(random_state=s), "Tree")
    reg("bag", "Bagging (trees)", lambda s: BaggingClassifier(n_estimators=100, random_state=s),
        "Ensemble (bagging)", weighting="sample_weight")
    reg("rf", "Random Forest", lambda s: RandomForestClassifier(random_state=s), "Ensemble (bagging)")
    reg("et", "Extra Trees", lambda s: ExtraTreesClassifier(random_state=s), "Ensemble (bagging)")
    reg("ada", "AdaBoost", lambda s: AdaBoostClassifier(random_state=s), "Boosting",
        weighting="sample_weight")
    reg("gbc", "Gradient Boosting", lambda s: GradientBoostingClassifier(random_state=s), "Boosting",
        weighting="sample_weight")
    reg("hgb", "Histogram Gradient Boosting",
        lambda s: HistGradientBoostingClassifier(random_state=s), "Boosting")

    # Optional: registered if installed (pip install "ml4legos[boosting]").
    try:
        from xgboost import XGBClassifier

        reg("xgboost", "XGBoost", lambda s: XGBClassifier(random_state=s, verbosity=0, n_jobs=1),
            "Boosting", weighting="sample_weight")
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        reg("lightgbm", "LightGBM", lambda s: LGBMClassifier(random_state=s, verbose=-1, n_jobs=1),
            "Boosting")
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier

        reg("catboost", "CatBoost",
            lambda s: CatBoostClassifier(random_seed=s, verbose=0, allow_writing_files=False,
                                         thread_count=1),
            "Boosting", weighting="sample_weight")
    except ImportError:
        pass


_OPTIONAL = {"xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}


def list_binary_models() -> pd.DataFrame:
    """Table of the models available for binary classification.

    Returns
    -------
    pandas.DataFrame
        One row per model (index ``ID``) with its name, family, the scikit-learn
        estimator used and how the class weights are applied. Models from
        optional libraries that are not installed are listed with instructions
        on how to install them.
    """
    rows = []
    for spec in _MODELS.values():
        est = spec.factory(0)
        rows.append({
            "ID": spec.id, "Model": spec.name, "Family": spec.family,
            "Estimator": type(est).__name__,
            "Class weights": BINARY_WEIGHTING[spec.weighting],
        })
    for mid, pkg in _OPTIONAL.items():
        if mid not in _MODELS:
            rows.append({"ID": mid, "Model": pkg, "Family": "Boosting", "Estimator": "-",
                         "Class weights": f'not installed: pip install "ml4legos[boosting]"'})
    return pd.DataFrame(rows).set_index("ID")


# =========================================================================== metrics
@dataclass
class BinaryMetricSpec:
    name: str
    func: Callable
    needs: str  # "pred", "score" or "proba"
    greater_is_better: bool = True
    description: str = ""
    bounds: tuple | None = (0.0, 1.0)


_METRICS: dict[str, BinaryMetricSpec] = {}
_ALIASES: dict[str, str] = {}
_MULTI_METRICS: dict[str, BinaryMetricSpec] = {}
_MULTI_ALIASES: dict[str, str] = {}


def _registry(multi: bool):
    return (_MULTI_METRICS, _MULTI_ALIASES) if multi else (_METRICS, _ALIASES)


def _key(name: str) -> str:
    return re.sub(r"[\s_\-()]", "", name.lower())


def register_binary_metric(
    name: str,
    func: Callable,
    needs: str = "pred",
    greater_is_better: bool = True,
    description: str = "",
    aliases: tuple[str, ...] = (),
    bounds: tuple | None = (0.0, 1.0),
    overwrite: bool = False,
) -> None:
    """Add a metric for binary classification.

    Parameters
    ----------
    name : str
        Column name in the results table.
    func : callable
        Function ``func(y_true, y)`` where ``y_true`` is 0/1 (1 = positive class)
        and ``y`` is whatever ``needs`` indicates.
    needs : {"pred", "score", "proba"}
        ``"pred"``: predicted classes (0/1). ``"score"``: score of the positive
        class (probability or, if the model does not give it,
        ``decision_function``). ``"proba"``: probability of the positive class;
        if the model does not compute it, the metric is NaN.
    greater_is_better : bool
        Whether higher values mean a better model.
    description : str
        Text shown in ``list_binary_metrics``.
    aliases : tuple of str
        Other names the metric can be requested by.
    bounds : tuple or None
        Possible range of the metric; confidence intervals are clipped to that
        range. ``None`` if unbounded.
    overwrite : bool
        Replace an existing metric with the same name.
    """
    _add_metric(False, name, func, needs, greater_is_better, description, aliases, bounds, overwrite)


def _add_metric(multi, name, func, needs, greater_is_better, description, aliases, bounds, overwrite):
    store, alias_map = _registry(multi)
    if needs not in ("pred", "score", "proba"):
        raise ValueError("needs must be 'pred', 'score' or 'proba'.")
    if name in store and not overwrite:
        raise ValueError(f"Metric '{name}' already exists. Use overwrite=True to replace it.")
    store[name] = BinaryMetricSpec(name, func, needs, greater_is_better, description, bounds)
    for alias in (name, *aliases):
        alias_map[_key(alias)] = name


def register_multiclass_metric(
    name: str,
    func: Callable,
    needs: str = "pred",
    greater_is_better: bool = True,
    description: str = "",
    aliases: tuple[str, ...] = (),
    bounds: tuple | None = (0.0, 1.0),
    overwrite: bool = False,
) -> None:
    """Add a metric for multiclass classification (more than two levels).

    Parameters
    ----------
    name : str
        Column name in the results table.
    func : callable
        Function ``func(y_true, y)`` where ``y_true`` are the class codes
        ``0, ..., K-1`` (in the order of ``classes``) and ``y`` is whatever
        ``needs`` indicates.
    needs : {"pred", "proba"}
        ``"pred"``: codes of the predicted classes. ``"proba"``: probability
        matrix ``(n, K)``; if the model does not compute it, the metric is NaN.
    greater_is_better : bool
        Whether higher values mean a better model.
    description : str
        Text shown in ``list_multiclass_metrics``.
    aliases : tuple of str
        Other names the metric can be requested by.
    bounds : tuple or None
        Possible range of the metric (to clip the intervals).
    overwrite : bool
        Replace an existing metric with the same name.
    """
    if needs == "score":
        needs = "proba"
    _add_metric(True, name, func, needs, greater_is_better, description, aliases, bounds, overwrite)


def _confusion(y, p):
    tn, fp, fn, tp = skm.confusion_matrix(y, p, labels=[0, 1]).ravel()
    return tn, fp, fn, tp


def _ratio(a, b):
    return float(a / b) if b else 0.0


def _specificity(y, p):
    tn, fp, _, _ = _confusion(y, p)
    return _ratio(tn, tn + fp)


def _npv(y, p):
    tn, _, fn, _ = _confusion(y, p)
    return _ratio(tn, tn + fn)


def _register_default_metrics() -> None:
    reg = register_binary_metric
    reg("Accuracy", skm.accuracy_score, description="Share of correct predictions")
    reg("Balanced Accuracy", skm.balanced_accuracy_score,
        description="Mean of sensitivity and specificity", aliases=("balanced_accuracy", "bacc"))
    reg("Recall", lambda y, p: skm.recall_score(y, p, zero_division=0),
        description="Sensitivity: positives detected among the actual positives",
        aliases=("sensitivity", "tpr", "sensibilidad"))
    reg("Specificity", _specificity,
        description="Specificity: negatives correctly identified among the actual negatives",
        aliases=("tnr", "especificidad"))
    reg("Precision", lambda y, p: skm.precision_score(y, p, zero_division=0),
        description="Positive predictive value: correct among the predicted positives",
        aliases=("ppv", "precision"))
    reg("NPV", _npv, description="Negative predictive value: correct among the predicted negatives",
        aliases=("vpn",))
    reg("F1", lambda y, p: skm.f1_score(y, p, zero_division=0),
        description="Harmonic mean of precision and sensitivity", aliases=("f1_score",))
    reg("Kappa", skm.cohen_kappa_score, description="Cohen's kappa", bounds=(-1.0, 1.0), aliases=("cohen_kappa",))
    reg("AUC", skm.roc_auc_score, needs="score", description="Area under the ROC curve",
        aliases=("roc_auc", "auc_roc"))
    reg("PR-AUC", skm.average_precision_score, needs="score",
        description="Area under the precision-recall curve (average precision)",
        aliases=("average_precision", "ap", "auprc"))
    reg("Brier", skm.brier_score_loss, needs="proba", greater_is_better=False,
        description="Mean squared error of the probability (lower is better)",
        aliases=("brier_score", "brier_score_loss"))
    reg("Log-loss", lambda y, p: skm.log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1]),
        needs="proba", greater_is_better=False, bounds=(0.0, None),
        description="Logarithmic loss (cross-entropy) of the probability (lower is better)",
        aliases=("log_loss", "neg_log_loss", "cross_entropy"))


def _multi_confusion(y, p, k):
    cm = skm.confusion_matrix(y, p, labels=list(range(k)))
    tp = np.diag(cm).astype(float)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    tn = cm.sum() - tp - fp - fn
    return tn, fp, fn, tp


def _macro(num, den):
    den = np.asarray(den, dtype=float)
    return float(np.mean(np.divide(num, den, out=np.zeros_like(den), where=den > 0)))


def _k(y, p):
    return int(max(np.max(y), np.max(p) if np.ndim(p) == 1 else np.shape(p)[1] - 1)) + 1


def _m_specificity(y, p):
    tn, fp, _, _ = _multi_confusion(y, p, _k(y, p))
    return _macro(tn, tn + fp)


def _m_npv(y, p):
    tn, _, fn, _ = _multi_confusion(y, p, _k(y, p))
    return _macro(tn, tn + fn)


def _onehot(y, k):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), np.asarray(y, dtype=int)] = 1
    return out


def _m_auc(y, P):
    return skm.roc_auc_score(y, P, multi_class="ovr", average="macro", labels=list(range(P.shape[1])))


def _m_ap(y, P):
    return skm.average_precision_score(_onehot(y, P.shape[1]), P, average="macro")


def _m_brier(y, P):
    return float(np.mean(np.sum((P - _onehot(y, P.shape[1])) ** 2, axis=1)))


def _m_log_loss(y, P):
    P = np.clip(P, 1e-15, 1)
    return float(-np.mean(np.log(P[np.arange(len(y)), np.asarray(y, dtype=int)] / P.sum(axis=1))))


def _register_default_multiclass_metrics() -> None:
    def reg(name, func, needs="pred", greater=True, description="", aliases=(), bounds=(0.0, 1.0)):
        _add_metric(True, name, func, needs, greater, description, aliases, bounds, False)

    reg("Accuracy", skm.accuracy_score, description="Share of correct predictions")
    reg("Balanced Accuracy", skm.balanced_accuracy_score,
        description="Mean of the sensitivity of each class (equal to macro Recall)",
        aliases=("balanced_accuracy", "bacc"))
    reg("Recall", lambda y, p: skm.recall_score(y, p, average="macro", zero_division=0),
        description="Mean sensitivity over the classes (macro)",
        aliases=("sensitivity", "recall_macro", "sensibilidad"))
    reg("Specificity", _m_specificity, description="Mean specificity over the classes (macro)",
        aliases=("especificidad", "tnr"))
    reg("Precision", lambda y, p: skm.precision_score(y, p, average="macro", zero_division=0),
        description="Mean precision over the classes (macro)", aliases=("precision_macro", "ppv"))
    reg("NPV", _m_npv, description="Mean negative predictive value over the classes (macro)",
        aliases=("vpn",))
    reg("F1", lambda y, p: skm.f1_score(y, p, average="macro", zero_division=0),
        description="Mean F1 over the classes (macro)", aliases=("f1_macro", "f1_score"))
    reg("Kappa", skm.cohen_kappa_score, description="Cohen's kappa", aliases=("cohen_kappa",),
        bounds=(-1.0, 1.0))
    reg("AUC", _m_auc, needs="proba", description="Area under the ROC curve, one-vs-rest (macro)",
        aliases=("roc_auc", "roc_auc_ovr", "auc_roc"))
    reg("PR-AUC", _m_ap, needs="proba",
        description="Area under the precision-recall curve, one-vs-rest (macro)",
        aliases=("average_precision", "ap", "auprc"))
    reg("Brier", _m_brier, needs="proba", greater=False,
        description="Sum of squared errors of the probabilities (lower is better)",
        aliases=("brier_score", "brier_score_loss"), bounds=(0.0, 2.0))
    reg("Log-loss", _m_log_loss, needs="proba", greater=False,
        description="Logarithmic loss (cross-entropy) of the probabilities (lower is better)",
        aliases=("log_loss", "neg_log_loss", "cross_entropy"), bounds=(0.0, None))


def _metrics_table(store) -> pd.DataFrame:
    needs = {"pred": "predicted class", "score": "score / probability", "proba": "probability"}
    return pd.DataFrame([
        {"Metric": m.name, "Description": m.description, "Uses": needs[m.needs],
         "Greater is better": m.greater_is_better,
         "Range": "unbounded" if m.bounds is None else f"[{m.bounds[0]:g}, {'inf' if m.bounds[1] is None else format(m.bounds[1], 'g')}]"}
        for m in store.values()
    ]).set_index("Metric")


def list_multiclass_metrics() -> pd.DataFrame:
    """Table of the metrics available for multiclass classification.

    Per-class metrics (Recall, Precision, F1, Specificity, NPV, AUC, PR-AUC)
    are computed for each class against the rest and averaged without weighting
    (*macro*), so that all classes count equally.

    Returns
    -------
    pandas.DataFrame
        One row per metric with its description, what it needs from the model
        and whether higher is better.
    """
    return _metrics_table(_MULTI_METRICS)


def list_binary_metrics() -> pd.DataFrame:
    """Table of the metrics available for binary classification.

    Returns
    -------
    pandas.DataFrame
        One row per metric with its description, what it needs from the model
        (classes, score or probability) and whether higher is better.
    """
    return _metrics_table(_METRICS)


def _resolve_metric(name: str, multi: bool = False) -> str:
    store, alias_map = _registry(multi)
    key = _key(name)
    if key not in alias_map:
        lister = "list_multiclass_metrics()" if multi else "list_binary_metrics()"
        raise ValueError(f"Unknown metric: {name!r}. Available: {list(store)} (see {lister}).")
    return alias_map[key]


def _spec(name: str, multi: bool) -> BinaryMetricSpec:
    return _registry(multi)[0][name]


_register_defaults()
_register_default_metrics()
_register_default_multiclass_metrics()


# =========================================================================== pesos
def class_weights(y) -> dict:
    """Class weights: 1 for the majority class and ``n_majority / n_k`` for each class ``k``.

    With two classes it is the weight ``a = n_majority / n_minority`` of the
    minority class; with more classes each one weighs more the fewer cases it
    has, so that they all add up to the same as the majority class.

    Parameters
    ----------
    y : array-like
        Response variable with two or more levels.

    Returns
    -------
    dict
        ``{label: weight}`` with the original labels of ``y``, from the most to
        the least frequent class.
    """
    counts = pd.Series(y).value_counts()
    if len(counts) < 2:
        raise ValueError("The response must have at least two levels.")
    return {lab: float(counts.iloc[0] / n) for lab, n in counts.items()}


def binary_class_weights(y, pos_label=None) -> dict:
    """Class weights: 1 for the majority class and ``n_majority / n_minority`` for the other.

    Parameters
    ----------
    y : array-like
        Response variable with exactly two levels.
    pos_label : optional
        Does not change the weights; accepted to validate that it exists in ``y``.

    Returns
    -------
    dict
        ``{label: weight}`` with the original labels of ``y``.
    """
    counts = pd.Series(y).value_counts()
    if len(counts) != 2:
        raise ValueError(
            f"The response must have exactly two levels; it has {len(counts)}: {list(counts.index)}."
        )
    if pos_label is not None and pos_label not in counts.index:
        raise ValueError(f"pos_label={pos_label!r} does not appear in y. Levels: {list(counts.index)}.")
    majority, minority = counts.index[0], counts.index[1]
    return {majority: 1.0, minority: float(counts.iloc[0] / counts.iloc[1])}


# =========================================================================== utilidades
def _positive_scores(model, X, proba_only: bool):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except Exception:  # noqa: BLE001  (e.g. SVC without probability=True)
            pass
    if proba_only:
        return None
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X)).ravel()
    return None


def _proba_matrix(model, X, k):
    if not hasattr(model, "predict_proba"):
        return None
    try:
        P = np.asarray(model.predict_proba(X))
    except Exception:  # noqa: BLE001
        return None
    if P.shape[1] != k:  # some class was not in the fold's training data
        classes = list(model.classes_)
        full = np.zeros((P.shape[0], k))
        full[:, classes] = P
        P = full
    return P


def _score_model(model, X, y01, metrics, multi=False, k=2) -> dict:
    """Compute the metrics of an already trained model on (X, y01)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred = np.asarray(model.predict(X)).astype(int)
        needs = {_spec(m, multi).needs for m in metrics}
        if multi:
            score = None
            proba = _proba_matrix(model, X, k) if needs & {"score", "proba"} else None
        else:
            score = _positive_scores(model, X, proba_only=False) if "score" in needs else None
            proba = _positive_scores(model, X, proba_only=True) if "proba" in needs else None
    row = {}
    for name in metrics:
        spec = _spec(name, multi)
        arg = {"pred": pred, "score": proba if multi else score, "proba": proba}[spec.needs]
        if arg is None:
            row[name] = np.nan
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                row[name] = float(spec.func(y01, arg))
            except ValueError:
                row[name] = np.nan
    return row


def _fit(pipe, X, y01, sw):
    params = {"model__sample_weight": sw} if sw is not None else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return clone(pipe).fit(X, y01, **params)


def _check_numeric_X(X, preprocessor):
    if preprocessor is None:
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        if bad or X.isna().any().any():
            raise ValueError(
                "X has non-numeric columns or missing values "
                f"({bad[:5] or 'missing'}). Pass preprocessed data (preproces_df) or "
                "set preprocessor= so that they are preprocessed during training."
            )


def _prepare(X, y, pos_label, preprocessor, min_per_class=1, check_continuous=True):
    X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    y = pd.Series(y).reset_index(drop=True)
    if len(X) != len(y):
        raise ValueError(f"X has {len(X)} rows and y has {len(y)}.")
    if y.isna().any():
        raise ValueError("The response has missing values; remove them before training.")
    if y.nunique() < 2:
        raise ValueError("The response must have at least two levels.")
    if check_continuous and pd.api.types.is_float_dtype(y) and y.nunique() > 20:
        raise ValueError(
            "The response looks continuous (more than 20 distinct values): compare_models and cv_models "
            "are for classification. For regression use compare_task_models."
        )
    X = X.reset_index(drop=True)
    _check_numeric_X(X, preprocessor)
    counts = y.value_counts()
    if counts.min() < min_per_class:
        raise ValueError(
            f"The least frequent class has {counts.min()} cases; at least {min_per_class} are needed."
        )
    weights = class_weights(y)
    if len(counts) == 2:
        binary_class_weights(y, pos_label)  # valida pos_label
        if pos_label is None:
            pos_label = counts.index[-1]  # minoritaria
        y01 = (y == pos_label).astype(int).to_numpy()
        classes = [lab for lab in counts.index if lab != pos_label] + [pos_label]
    else:
        if pos_label is not None:
            raise ValueError("pos_label only makes sense with two classes.")
        cat = y.astype("category")
        classes = list(cat.cat.categories)
        y01 = cat.cat.codes.to_numpy().astype(int)
    w01 = {classes.index(lab): w for lab, w in weights.items()}
    sw_all = np.array([w01[c] for c in y01])
    classes = [c.item() if isinstance(c, np.generic) else c for c in classes]
    if isinstance(pos_label, np.generic):
        pos_label = pos_label.item()
    return X, y01, pos_label, weights, w01, sw_all, classes


def _model_ids(models, exclude=None, registry=None) -> list[str]:
    _MODELS_, _OPTIONAL_ = registry or (_MODELS, _OPTIONAL)
    if isinstance(models, (ModelComparison, CVResult)):
        models = list(models.table.index)
    if models is None:
        ids = list(_MODELS_)
    else:
        if isinstance(models, str):
            models = [models]
        unknown = [m for m in models if m not in _MODELS_]
        if unknown:
            missing_opt = [m for m in unknown if m in _OPTIONAL_]
            hint = (f' {missing_opt} need pip install "ml4legos[boosting]".' if missing_opt else "")
            raise ValueError(f"Unknown models: {unknown}. Available: {list(_MODELS_)}.{hint}")
        ids = list(dict.fromkeys(models))
    ids = [m for m in ids if m not in set(exclude or [])]
    if not ids:
        raise ValueError("The list of models is empty.")
    return ids


def _pipeline(mid, seed, class_weight, w01, preprocessor):
    spec = _MODELS[mid]
    est = spec.factory(seed)
    how = spec.weighting if class_weight else "none"
    if how == "class_weight":
        est.set_params(**{spec.weight_param: dict(w01)})
    elif how == "equal_priors" or (how == "priors" and class_weight == "balanced"):
        if "priors" in est.get_params():
            est.set_params(priors=[1 / len(w01)] * len(w01))
            how = "equal_priors"
    if len(w01) > 2 and getattr(est, "solver", None) == "liblinear":
        est.set_params(solver="saga")  # liblinear does not support more than two classes
    # "priors": LDA, QDA, RDA and Naive Bayes use the proportion of each class by default.
    steps = [("model", est)]
    if preprocessor is not None:
        steps.insert(0, ("preprocessor", clone(preprocessor)))
    return Pipeline(steps), how


def _defaults(multi, class_weight, chosen_metric):
    """Default weights and metric according to the number of classes."""
    if isinstance(class_weight, str) and class_weight != "balanced":
        raise ValueError(f"class_weight must be True, False or 'balanced'; got {class_weight!r}.")
    if multi:
        if class_weight and class_weight != "balanced":
            raise ValueError(
                "In multiclass classification no class weights are used by default: the default metric, "
                "Balanced Accuracy, already gives the same weight to every class. "
                "To weight the classes use class_weight='balanced'."
            )
        return class_weight or False, chosen_metric or "Balanced Accuracy"
    if class_weight is None:
        return True, chosen_metric or "Recall"
    return (class_weight if class_weight == "balanced" else bool(class_weight)), chosen_metric or "Recall"


def _is_regression(y: pd.Series, task: str | None) -> bool:
    if task is not None:
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification', 'regression' or None (automatic).")
        return task == "regression"
    if isinstance(y.dtype, pd.CategoricalDtype) or pd.api.types.is_bool_dtype(y):
        return False
    return pd.api.types.is_numeric_dtype(y) and y.nunique() > 20


@dataclass
class _Ctx:
    """Everything that depends on the type of problem (binary, multiclass or regression)."""

    kind: str
    X: pd.DataFrame
    y: np.ndarray
    classes: list
    pos_label: object = None
    weights: dict | None = None
    w01: dict | None = None
    sw_all: np.ndarray | None = None
    class_weight: bool | str = False

    @property
    def multi(self):
        return self.kind == "multiclass"

    @property
    def store(self):
        if self.kind == "regression":
            from .regression import _REG_METRICS
            return _REG_METRICS
        return _registry(self.multi)[0]

    def resolve(self, name):
        if self.kind == "regression":
            from .regression import resolve_metric
            return resolve_metric(name)
        return _resolve_metric(name, self.multi)

    def spec(self, name):
        return self.store[name]

    def default_metric(self):
        return {"binary": "Recall", "multiclass": "Balanced Accuracy", "regression": "SMAPE"}[self.kind]

    def models(self):
        if self.kind == "regression":
            from .regression import _OPTIONAL as opt, _REG_MODELS
            return _REG_MODELS, opt
        return _MODELS, _OPTIONAL

    def pipeline(self, mid, seed, preprocessor, balance=None):
        if balance is not None:
            from .balancing import _add_balance

            pipe, how = self.pipeline(mid, seed, preprocessor)
            return _add_balance(pipe, balance, seed), how
        if self.kind == "regression":
            steps = [("model", self.models()[0][mid].factory(seed))]
            if preprocessor is not None:
                steps.insert(0, ("preprocessor", clone(preprocessor)))
            return Pipeline(steps), "none"
        return _pipeline(mid, seed, self.class_weight, self.w01, preprocessor)

    def score(self, model, X, y, metrics):
        if self.kind == "regression":
            from .regression import score
            return score(model, X, y, metrics)
        return _score_model(model, X, y, metrics, self.multi, len(self.classes))

    def splitter(self, folds, seed):
        from sklearn.model_selection import KFold

        cls = KFold if self.kind == "regression" else StratifiedKFold
        return list(cls(n_splits=folds, shuffle=True, random_state=seed).split(self.X, self.y))

    def header(self, metric, extra, weighting=None, balance=None):
        print(f"Metric: {metric}")
        if self.kind == "regression":
            print(f"Regression (n = {len(self.y)}) | {extra}")
        else:
            _header(self.pos_label, self.weights, self.class_weight, extra, self.classes, weighting, balance)


def _context(X, y, task, pos_label, preprocessor, class_weight, min_per_class=1) -> _Ctx:
    ys = pd.Series(y).reset_index(drop=True)
    if _is_regression(ys, task):
        Xd = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if len(Xd) != len(ys):
            raise ValueError(f"X has {len(Xd)} rows and y has {len(ys)}.")
        if ys.isna().any():
            raise ValueError("The response has missing values; remove them before training.")
        if not pd.api.types.is_numeric_dtype(ys):
            raise ValueError("In regression the response must be numeric.")
        if class_weight:
            raise ValueError("There are no class weights in regression. Remove class_weight=True.")
        if pos_label is not None:
            raise ValueError("pos_label only makes sense in binary classification.")
        Xd = Xd.reset_index(drop=True)
        _check_numeric_X(Xd, preprocessor)
        return _Ctx("regression", Xd, ys.to_numpy(dtype=float), [])
    if task == "classification" and pd.api.types.is_float_dtype(ys) and ys.nunique() > 20:
        pass  # the user forces classification
    Xp, y01, pos_label, weights, w01, sw_all, classes = _prepare(
        X, ys, pos_label, preprocessor, min_per_class, check_continuous=False)
    kind = "multiclass" if len(classes) > 2 else "binary"
    cw, _ = _defaults(kind == "multiclass", class_weight, "x")
    return _Ctx(kind, Xp, y01, classes, pos_label, weights, w01, sw_all, cw)


_WEIGHTED = ("class_weight", "sample_weight", "equal_priors", "per model")


def _weights_text(weights, class_weight, weighting=None):
    """What the header says about the weights: only those that the models really apply.

    ``weighting`` is how each model applies them: a text or a dictionary ``{model: how}``.
    """
    hows = weighting if isinstance(weighting, dict) else {} if weighting is None else {"": weighting}
    if hows and all(h == "estimator" for h in hows.values()):
        return "class weights set in the estimator"
    if not class_weight:
        return "no class weights"
    text = "class weights {" + ", ".join(f"{k}: {v:.4g}" for k, v in weights.items()) + "}"
    if not hows:
        return text
    if all(h == "equal_priors" for h in hows.values()):
        return "equal prior probabilities"
    if not any(h in _WEIGHTED for h in hows.values()):
        if all(h == "priors" for h in hows.values()):
            return "no class weights (prior probabilities = share of each class)"
        return "no class weights"
    without = [k for k, h in hows.items() if h not in _WEIGHTED and h != "estimator"]
    return text + (f" (not applied in: {', '.join(without)})" if without else "")


def _header(pos_label, weights, class_weight, extra, classes=None, weighting=None, balance=None):
    first = (f"Positive class: {pos_label}" if classes is None or len(classes) == 2
             else f"{len(classes)} classes (macro averages)")
    text = f"training sample balanced with {balance}" if balance else _weights_text(weights, class_weight, weighting)
    print(f"{first} | {text} | {extra}")


def _report_failures(failures):
    if failures:
        print("\nModels that failed:")
        for k, v in failures.items():
            print(f"  {k}: {v}")


# =========================================================================== compare_models
@dataclass
class ModelComparison:
    """Result of ``compare_models``.

    Attributes
    ----------
    table : pandas.DataFrame
        Metrics of each model (rows) computed on the training sample, sorted by
        ``sort``, with the training time.
    sort : str
        Sorting metric.
    metrics : list of str
        Metrics computed.
    pos_label
        Label treated as the positive class.
    class_weights : dict or None
        Weights used ``{label: weight}``; ``None`` if not used.
    weighting : pandas.Series
        How the weight was applied in each model.
    models : dict
        Pipelines trained on the whole sample, by identifier. They predict class
        codes: with two classes 1 = ``pos_label`` and 0 = the other; with more,
        the position of the class in ``classes``.
    errors : dict
        Models that failed and the error message.
    classes : list
        Original labels in the order of the codes the models predict.
    """

    table: pd.DataFrame
    sort: str
    metrics: list[str]
    pos_label: object
    class_weights: dict | None
    weighting: pd.Series
    models: dict[str, Pipeline]
    errors: dict[str, str] = field(default_factory=dict)
    classes: list = field(default_factory=list)
    task: str = "binary"

    def top(self, n: int = 5) -> list[str]:
        """Identifiers of the first ``n`` models in the table (for ``cv_models``)."""
        return list(self.table.index[:n])

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def compare_models(
    X: pd.DataFrame,
    y,
    models: list[str] | None = None,
    exclude: list[str] | None = None,
    sort: str | None = None,
    metrics: list[str] | None = None,
    seed: int | None = 42,
    class_weight: bool | None = None,
    pos_label=None,
    preprocessor=None,
    task: str | None = None,
    show: bool = True,
    errors: str = "ignore",
    verbose: bool = False,
    balance=None,
) -> ModelComparison:
    """Train the classification or regression models on the whole training sample.

    Initial comparison, without folds: each model is trained with its default
    hyperparameters on the full ``X`` and ``y`` (for example, the 80 % training
    part from ``split_sample``) and the metrics are computed on that same sample.
    They are goodness-of-fit measures, optimistic for models that adapt closely
    to the data (trees, neighbours...); to estimate the behaviour on new data use
    ``cv_models`` afterwards.

    With two classes, unless ``class_weight=False``, the majority class gets
    weight 1 and the minority class ``a = n_majority / n_minority`` (see
    ``list_binary_models`` for how it is applied in each model), the metrics of
    ``list_binary_metrics`` are used and the table is sorted by Recall.

    With more than two classes no weights are used by default, the metrics of
    ``list_multiclass_metrics`` (*macro* averages) are used and the table is
    sorted by Balanced Accuracy, which gives the same weight to every class.

    In regression (continuous numeric response) the models of
    ``list_regression_models`` and the metrics of ``list_regression_metrics``
    are used, and the table is sorted by SMAPE.

    Parameters
    ----------
    X : pandas.DataFrame
        Training predictors, already preprocessed (``preproces_df``) or
        unpreprocessed if ``preprocessor`` is given.
    y : array-like
        Response with two or more levels.
    models : list of str, optional
        Identifiers of the models to train (see ``list_binary_models``).
        All available ones by default.
    exclude : list of str, optional
        Models removed from the list.
    sort : str
        Metric used to sort the table (see ``list_binary_metrics``,
        ``list_multiclass_metrics`` or ``list_regression_metrics``). By default
        ``"Recall"`` with two classes, ``"Balanced Accuracy"`` with more than two
        and ``"SMAPE"`` in regression. scikit-learn names such as ``"roc_auc"``
        are accepted.
    metrics : list of str, optional
        Metrics shown in the table. All by default.
    seed : int, default 42
        Seed of the random models.
    class_weight : bool or "balanced", optional
        With two classes, apply the class weights (``True`` by default). With
        more than two, no weights are used by default. ``"balanced"`` works
        with any number of classes and also gives equal prior probabilities to
        the models that have them instead of weights (LDA, QDA, RDA and Naive
        Bayes); K neighbours is never weighted.
    pos_label : optional
        Two classes only: label of the positive class (the one measured by
        Recall, Precision...). By default, the minority class.
    preprocessor : transformer, optional
        Preprocessing placed in front of each model (for example
        ``preproces_df(...).pipeline``; it is cloned without what it learned).
    task : {"classification", "regression"}, optional
        Type of problem. By default it is inferred from ``y``: regression if it
        is numeric with more than 20 distinct values; classification if it is a
        factor, text, boolean or numeric with few values.
    show : bool
        Show the table (in Jupyter, as an HTML table).
    errors : {"ignore", "raise"}
        ``"ignore"`` skips the models that fail (they remain in ``errors``);
        ``"raise"`` stops execution.
    verbose : bool
        Print the progress model by model.
    balance : str or sampler, optional
        Resampling method that balances the classes of the training sample
        (``list_balance_methods``: ``"smote"``, ``"ros"``, ``"rus"``,
        ``"nearmiss"``...) or an imbalanced-learn sampler. It replaces the class
        weights. Requires
        ``pip install "ml4legos[balance]"``.

    Returns
    -------
    ModelComparison
        With ``table`` (metrics per model), ``models`` (trained pipelines) and
        ``top(n)``.
    """
    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    from .balancing import _balance_weights, _sampler

    ctx = _context(X, y, task, pos_label, preprocessor, _balance_weights(balance, class_weight))
    _balance_weights(balance, None, ctx.kind)
    balance_name = None if balance is None else _sampler(balance, seed)[1]
    X, y01 = ctx.X, ctx.y
    registry = ctx.models()
    ids = _model_ids(models, exclude, registry)
    sort = ctx.resolve(sort or ctx.default_metric())
    chosen = list(ctx.store) if metrics is None else [ctx.resolve(m) for m in metrics]
    chosen = list(dict.fromkeys(chosen))
    if sort not in chosen:
        chosen.insert(0, sort)

    rows, fitted, failures, weighting = [], {}, {}, {}
    for mid in ids:
        pipe, how = ctx.pipeline(mid, seed, preprocessor, balance)
        weighting[mid] = how
        start = time.perf_counter()
        try:
            model = _fit(pipe, X, y01, ctx.sw_all if how == "sample_weight" else None)
            row = ctx.score(model, X, y01, chosen)
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[mid] = f"{type(exc).__name__}: {exc}"
            continue
        row = {"ID": mid, "Model": registry[0][mid].name, **row,
               "Time (s)": round(time.perf_counter() - start, 2)}
        rows.append(row)
        fitted[mid] = model
        if verbose:
            print(f"[ml4legos] {registry[0][mid].name}: {sort} = {row[sort]:.4f}")
    if not rows:
        raise RuntimeError(f"No model could be trained. Errors: {failures}")

    asc = not ctx.spec(sort).greater_is_better
    table = (pd.DataFrame(rows).set_index("ID")
             .sort_values(sort, ascending=asc, na_position="last").round(4))
    result = ModelComparison(
        table=table, sort=sort, metrics=chosen, pos_label=ctx.pos_label,
        class_weights=ctx.weights if ctx.class_weight else None,
        weighting=pd.Series(weighting, name="Class weights"), models=fitted, errors=failures,
        classes=ctx.classes, task=ctx.kind,
    )
    if show:
        from .eda import _show_table

        ctx.header(sort, f"training sample (n = {len(y01)}), no folds", weighting, balance_name)
        _show_table(table, f"Model comparison on the training sample, sorted by {sort}")
        _report_failures(failures)
        nan_cols = [c for c in chosen if table[c].isna().any()]
        if nan_cols:
            why = ("not defined for these values" if ctx.kind == "regression"
                   else "the model does not provide probabilities")
            print(f"\nNaN ({why}): {nan_cols}.")
    return result


# =========================================================================== cv_models
@dataclass
class CVResult:
    """Result of ``cv_models``.

    Attributes
    ----------
    table : pandas.DataFrame
        For each model: ``Model``, ``Mean``, ``SD``, ``Lower``, ``Upper``,
        ``Folds`` and ``Time (s)``, sorted from best to worst.
    folds : pandas.DataFrame
        Value of the metric in each fold (models in rows, folds in columns).
    metric : str
        Metric evaluated.
    confidence : float
        Confidence level of the intervals.
    pos_label
        Label treated as the positive class.
    class_weights : dict or None
        Weights used ``{label: weight}``; ``None`` if not used.
    weighting : pandas.Series
        How the weight was applied in each model.
    errors : dict
        Models that failed and the error message.
    figure : matplotlib.figure.Figure or None
        Confidence interval plot.
    classes : list
        Original labels in the order of the class codes.
    """

    table: pd.DataFrame
    folds: pd.DataFrame
    metric: str
    confidence: float
    pos_label: object
    class_weights: dict | None
    weighting: pd.Series
    errors: dict[str, str] = field(default_factory=dict)
    figure: object = None
    classes: list = field(default_factory=list)
    task: str = "binary"

    def plot(self, ax=None, show_folds: bool = True):
        """Sorted plot of the metric with the confidence interval of each model.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Axes to draw on.
        show_folds : bool
            Also draw the value of each fold as light points.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        s = self.table.dropna(subset=["Mean"]).iloc[::-1]  # best on top
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 0.42 * len(s) + 1.6))
        ypos = np.arange(len(s))
        if show_folds:
            for y0, mid in zip(ypos, s.index):
                vals = self.folds.loc[mid].dropna().values
                jitter = np.linspace(-0.15, 0.15, len(vals)) if len(vals) > 1 else [0]
                ax.scatter(vals, y0 + np.asarray(jitter), s=14, color="#9ecae1", zorder=2,
                           label="Fold value" if y0 == 0 else None)
        ax.errorbar(s["Mean"], ypos, xerr=[s["Mean"] - s["Lower"], s["Upper"] - s["Mean"]],
                    fmt="o", color="#08519c", ecolor="#3182bd", elinewidth=2, capsize=4,
                    markersize=6, zorder=3, label=f"Mean and {self.confidence:.0%} CI")
        ax.set_yticks(ypos, s["Model"])
        ax.set_xlabel(self.metric)
        ax.set_ylabel("Model")
        k = self.folds.shape[1]
        ax.set_title(f"{self.metric} by model ({k}-fold cross-validation, {self.confidence:.0%} CI)")
        ax.grid(axis="x", alpha=0.3)
        greater = _Ctx(self.task, None, None, self.classes).spec(self.metric).greater_is_better
        ax.legend(loc="lower right" if greater else "lower left",
                  fontsize=8)
        ax.figure.tight_layout()
        return ax.figure

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


def _cv_fold(pipe, X, y01, train, test, sw, metric, ctx):
    model = _fit(pipe, X.iloc[train], y01[train], None if sw is None else sw[train])
    return ctx.score(model, X.iloc[test], y01[test], [metric])[metric]


def cv_models(
    X: pd.DataFrame,
    y,
    models=None,
    metric: str | None = None,
    folds: int = 10,
    seed: int | None = 42,
    preprocessor=None,
    class_weight: bool | None = None,
    pos_label=None,
    confidence: float = 0.95,
    task: str | None = None,
    plot: bool = True,
    show: bool = True,
    n_jobs: int | None = None,
    errors: str = "ignore",
    verbose: bool = False,
    balance=None,
) -> CVResult:
    """Cross-validation of the models for one metric.

    In classification the folds are stratified; in regression, random
    (``KFold`` with shuffling). The default metric is Recall for binary,
    Balanced Accuracy for multiclass and SMAPE for regression.

    Each model is trained ``folds`` times with its default hyperparameters and
    the same class weights as in ``compare_models``, and only the given metric
    is evaluated on the held-out fold. If ``preprocessor`` is given, the
    preprocessing is fitted within each fold using only the fold's training
    data, without information leakage.

    For each model the mean, the standard deviation and the confidence interval
    ``mean ± t(k-1) · SD / sqrt(k)`` are computed from the ``k`` fold values,
    clipped to the range of the metric.

    Parameters
    ----------
    X : pandas.DataFrame
        Training predictors, unpreprocessed (with ``preprocessor``) or already
        preprocessed.
    y : array-like
        Response with two or more levels.
    models : list, dict or ModelComparison, optional
        Models to evaluate: a list of catalogue identifiers and/or already
        configured models (``TrainedModel`` from ``model_train`` or
        ``model_ensemble``, which keep their own preprocessing and
        hyperparameters), a dictionary ``{name: model}`` with the names shown in
        the table and in the plot, or the result of ``compare_models`` (its
        models are used). All catalogue models by default.
    metric : str
        Metric to evaluate (see ``list_binary_metrics``,
        ``list_multiclass_metrics`` or ``list_regression_metrics``). By default
        ``"Recall"`` with two classes, ``"Balanced Accuracy"`` with more than two
        and ``"SMAPE"`` in regression.
    folds : int
        Number of folds (10 by default).
    seed : int, default 42
        Seed of the folds and of the random models.
    preprocessor : transformer, optional
        Preprocessing fitted within each fold, for example
        ``preproces_df(...).pipeline`` (it is cloned without what it learned).
    class_weight : bool or "balanced", optional
        With two classes, apply the class weights (``True`` by default). With
        more than two, no weights are used by default. ``"balanced"`` works
        with any number of classes and also gives equal prior probabilities to
        the models that have them instead of weights (LDA, QDA, RDA and Naive
        Bayes); K neighbours is never weighted.
    pos_label : optional
        Two classes only: label of the positive class. By default, the minority
        class.
    confidence : float
        Confidence level of the intervals (0.95 by default).
    task : {"classification", "regression"}, optional
        Type of problem. By default it is inferred from ``y``: regression if it
        is numeric with more than 20 distinct values; classification if it is a
        factor, text, boolean or numeric with few values.
    plot : bool
        Create the confidence interval plot.
    show : bool
        Show the table and the plot.
    n_jobs : int, optional
        Folds trained in parallel (``-1`` = all cores).
    errors : {"ignore", "raise"}
        ``"ignore"`` skips the models that fail (they remain in ``errors``);
        ``"raise"`` stops execution.
    verbose : bool
        Print the progress model by model.
    balance : str or sampler, optional
        Resampling method that balances the classes of the training sample
        (``list_balance_methods``: ``"smote"``, ``"ros"``, ``"rus"``,
        ``"nearmiss"``...) or an imbalanced-learn sampler. It replaces the class
        weights and acts only on the training part of each fold. For
        catalogue models; the ``TrainedModel`` objects keep their own. Requires
        ``pip install "ml4legos[balance]"``.

    Returns
    -------
    CVResult
        With ``table`` (mean, SD and interval per model), ``folds`` (value in
        each fold), ``figure`` and ``plot()``.
    """
    from joblib import Parallel, delayed

    if errors not in ("ignore", "raise"):
        raise ValueError("errors must be 'ignore' or 'raise'.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1.")
    if int(folds) < 2:
        raise ValueError("folds must be at least 2.")
    folds = int(folds)
    from .balancing import _balance_weights, _sampler

    labels = None
    if isinstance(models, dict):
        if not models:
            raise ValueError("The list of models is empty.")
        labels, models = list(models), list(models.values())
    if isinstance(models, (list, tuple)):  # results of optimize_model, variable_selection...
        models = [m.model if hasattr(m, "model") and not hasattr(m, "unfitted") else m for m in models]
    own_prep = isinstance(models, (list, tuple)) and len(models) > 0 and all(
        getattr(m, "has_preprocessor", False) for m in models)
    ctx = _context(X, y, task, pos_label, preprocessor if preprocessor is not None or not own_prep else True,
                   _balance_weights(balance, class_weight), folds)
    _balance_weights(balance, None, ctx.kind)
    balance_name = None if balance is None else _sampler(balance, seed)[1]
    X, y01 = ctx.X, ctx.y
    registry = ctx.models()
    # Already configured models (TrainedModel from model_train or model_ensemble).
    objects = {}
    if isinstance(models, (list, tuple)):
        plain = []
        for m in models:
            if hasattr(m, "unfitted") and hasattr(m, "task"):
                if m.task != ctx.kind:
                    raise ValueError(f"{m.name} was trained for a {m.task} problem; these data are {ctx.kind}.")
                key = m.id if m.id not in objects else f"{m.id}_{len(objects) + 1}"
                objects[key] = m
                plain.append(key)
            else:
                plain.append(m)
        catalog_ids = [i for i in plain if i not in objects]
        if catalog_ids:
            _model_ids(catalog_ids, None, registry)  # check that they exist
        ids = list(dict.fromkeys(plain))
    else:
        ids = _model_ids(models, None, registry)
    names = {i: (objects[i].name if i in objects else registry[0][i].name) for i in ids}
    if labels is not None:
        if len(ids) != len(labels):
            raise ValueError("The dictionary repeats a catalogue model: train each one with model_train.")
        names = dict(zip(ids, map(str, labels)))
    metric = ctx.resolve(metric or ctx.default_metric())
    spec_m = ctx.spec(metric)
    splits = ctx.splitter(folds, seed)

    fold_values, times, failures, weighting = {}, {}, {}, {}
    for mid in ids:
        if mid in objects:
            pipe, how = objects[mid].unfitted(), objects[mid].weighting
        else:
            pipe, how = ctx.pipeline(mid, seed, preprocessor, balance)
        weighting[mid] = how
        sw = ctx.sw_all if how == "sample_weight" else None
        start = time.perf_counter()
        try:
            vals = Parallel(n_jobs=n_jobs)(
                delayed(_cv_fold)(pipe, X, y01, tr, te, sw, metric, ctx) for tr, te in splits
            )
        except Exception as exc:  # noqa: BLE001
            if errors == "raise":
                raise
            failures[mid] = f"{type(exc).__name__}: {exc}"
            continue
        fold_values[mid] = vals
        times[mid] = round(time.perf_counter() - start, 2)
        if verbose:
            print(f"[ml4legos] {names[mid]}: {metric} = {np.nanmean(vals):.4f}")
    if not fold_values:
        raise RuntimeError(f"No model could be evaluated. Errors: {failures}")

    folds_df = pd.DataFrame(fold_values, index=[f"Fold {i}" for i in range(1, folds + 1)]).T
    folds_df.index.name = "ID"
    mean, sd, k = folds_df.mean(axis=1), folds_df.std(axis=1, ddof=1), folds_df.count(axis=1)
    tq = stats.t.ppf(0.5 + confidence / 2, np.maximum(k - 1, 1))
    half = tq * sd / np.sqrt(k)
    lower, upper = mean - half, mean + half
    if spec_m.bounds is not None:
        lower, upper = lower.clip(*spec_m.bounds), upper.clip(*spec_m.bounds)
    table = pd.DataFrame({
        "Model": [names[m] for m in folds_df.index], "Mean": mean, "SD": sd,
        "Lower": lower, "Upper": upper, "Folds": k, "Time (s)": pd.Series(times),
    })
    table.index.name = "ID"
    table = table.sort_values("Mean", ascending=not spec_m.greater_is_better,
                              na_position="last").round(4)
    folds_df = folds_df.loc[table.index].round(4)

    result = CVResult(
        table=table, folds=folds_df, metric=metric, confidence=confidence, pos_label=ctx.pos_label,
        class_weights=(ctx.weights if ctx.class_weight and any(h in _WEIGHTED for h in weighting.values())
                       else None),
        weighting=pd.Series(weighting, name="Class weights"), errors=failures, classes=ctx.classes,
        task=ctx.kind,
    )
    if show:
        from .eda import _show_table

        prep = "preprocessing fitted in each fold" if preprocessor is not None or own_prep else "no preprocessing step"
        cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
        if objects and ctx.kind != "regression":  # the configured models carry their own weights
            ctx.class_weight = any(m.class_weights for m in objects.values()) or (
                len(objects) < len(ids) and ctx.class_weight)
        ctx.header(metric, f"{cvname}, {prep}", weighting, None if objects else balance_name)
        _show_table(table, f"{metric}: mean, SD and {confidence:.0%} CI over {folds} folds")
        _report_failures(failures)
        if table["Mean"].isna().any():
            why = ("not defined for these values" if ctx.kind == "regression"
                   else "the model does not provide probabilities")
            print(f"\nNaN ({why}): {metric}.")
    if plot:
        import matplotlib.pyplot as plt

        result.figure = result.plot()
        if show:
            plt.show()
        plt.close(result.figure)
    return result
