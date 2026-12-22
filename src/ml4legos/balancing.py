"""Class balancing: resampling the training sample and equal prior probabilities.

Three ways of dealing with classes of very different sizes:

* **Resampling** (``balance=`` in ``model_train``, ``compare_models`` and
  ``cv_models``): the training sample is balanced with imbalanced-learn before
  fitting the model. The resampling is a step of the pipeline, after the
  preprocessing, so in cross-validation only the training part of each fold is
  resampled and nothing is resampled when predicting.
* **Class weights** (``class_weight=``): each case weighs according to its class.
* **Equal prior probabilities** (``EqualPriorClassifier``): the model is
  trained as is and its probabilities are corrected as if all the classes had
  the same size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from ._pipes import NestedPipeline, is_sampler

__all__ = ["BALANCE_METHODS", "EqualPriorClassifier", "list_balance_methods"]

BALANCE_METHODS = {
    "ros": ("ROS", "over_sampling", "RandomOverSampler",
            "Random over-sampling: repeats random cases of the small classes"),
    "smote": ("SMOTE", "over_sampling", "SMOTE",
              "Synthetic cases of the small classes, between each case and its nearest neighbours"),
    "borderline": ("BorderlineSMOTE", "over_sampling", "BorderlineSMOTE",
                   "SMOTE only with the cases close to the border between classes"),
    "adasyn": ("ADASYN", "over_sampling", "ADASYN",
               "Synthetic cases, more of them where the small class is harder to learn"),
    "rus": ("RUS", "under_sampling", "RandomUnderSampler",
            "Random under-sampling: removes random cases of the large classes"),
    "nearmiss": ("NearMiss", "under_sampling", "NearMiss",
                 "Keeps the cases of the large classes closest to the small class (NearMiss-1)"),
    "tomek": ("TomekLinks", "under_sampling", "TomekLinks",
              "Removes the cases of the large class in pairs of neighbours of different class"),
    "smote_tomek": ("SMOTE+Tomek", "combine", "SMOTETomek", "SMOTE followed by Tomek links"),
    "smote_enn": ("SMOTE+ENN", "combine", "SMOTEENN",
                  "SMOTE followed by the removal of the cases misclassified by their neighbours"),
}
"""Resampling methods accepted by ``balance=``: identifier -> (short name, module, class, description)."""


def list_balance_methods() -> pd.DataFrame:
    """Table of the resampling methods accepted by ``balance=``.

    Returns
    -------
    pandas.DataFrame
        One row per method (index ``ID``) with its short name, the
        imbalanced-learn class and what it does.
    """
    return pd.DataFrame([{"ID": k, "Method": v[0], "Class": v[2], "Description": v[3]}
                         for k, v in BALANCE_METHODS.items()]).set_index("ID")


def _sampler(balance, seed):
    """Return (identifier, short name, untrained sampler) of ``balance``."""
    if isinstance(balance, str):
        key = balance.lower().replace("-", "_").replace(" ", "_")
        if key not in BALANCE_METHODS:
            raise ValueError(f"balance must be one of {list(BALANCE_METHODS)} or an imbalanced-learn sampler; "
                             f"got {balance!r}.")
        label, module, cls, _ = BALANCE_METHODS[key]
        try:
            from importlib import import_module

            sampler = getattr(import_module(f"imblearn.{module}"), cls)()
        except ImportError as exc:  # pragma: no cover
            raise ImportError('balance= needs imbalanced-learn: pip install "ml4legos[balance]"') from exc
    elif is_sampler(balance):
        sampler = clone(balance)
        key = label = type(balance).__name__
    else:
        raise ValueError(f"balance must be one of {list(BALANCE_METHODS)} or an imbalanced-learn sampler.")
    if "random_state" in sampler.get_params() and sampler.get_params()["random_state"] is None:
        sampler.set_params(random_state=seed)
    return key, label, sampler


def _add_balance(pipe, balance, seed):
    """Untrained pipeline with the resampling step just before the model."""
    from imblearn.pipeline import Pipeline as ImbPipeline

    _, _, sampler = _sampler(balance, seed)
    before = [(n, NestedPipeline(s) if hasattr(s, "steps") else s) for n, s in pipe.steps[:-1]]
    return ImbPipeline(before + [("balance", sampler), pipe.steps[-1]])


def _balance_weights(balance, class_weight, kind=None):
    """With ``balance`` no class weights are used (the classes would be corrected twice)."""
    if balance is None:
        return class_weight
    if kind == "regression":
        raise ValueError("balance is only used in classification.")
    if class_weight:
        raise ValueError("Use either balance or class_weight: with both, the classes would be corrected twice.")
    return False


class EqualPriorClassifier(ClassifierMixin, BaseEstimator):
    r"""Classifier that decides as if all the classes were equally frequent.

    It trains ``estimator`` as is and divides the probability of each class by
    its share in the training sample, :math:`q_k \propto p_k / \pi_k`
    (normalised to sum to 1). It is the equivalent, for any number of classes,
    of moving the threshold: in binary classification it is the same as
    predicting the positive class when its probability exceeds its share. It
    helps the small classes without changing the data or the fit, and it works
    with any model that gives probabilities, such as K neighbours, which does
    not accept class weights.

    Parameters
    ----------
    estimator : estimator
        Untrained scikit-learn classifier with ``predict_proba``. By default,
        logistic regression.

    Examples
    --------
    >>> model_train(X, y, EqualPriorClassifier(KNeighborsClassifier(15)))
    """

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        """Train the model and store the share of each class."""
        from sklearn.linear_model import LogisticRegression

        est = self.estimator if self.estimator is not None else LogisticRegression(max_iter=1000)
        self.estimator_ = clone(est).fit(X, y)
        self.classes_ = self.estimator_.classes_
        self.priors_ = np.array([np.mean(np.asarray(y) == c) for c in self.classes_])
        self.n_features_in_ = np.shape(X)[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict_proba(self, X):
        """Corrected probability of each class."""
        Q = np.asarray(self.estimator_.predict_proba(X)) / self.priors_
        return Q / Q.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Class with the highest corrected probability."""
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @property
    def coef_(self):
        """Coefficients of the model, if it has them."""
        return self.estimator_.coef_

    @property
    def feature_importances_(self):
        """Feature importances of the model, if it has them."""
        return self.estimator_.feature_importances_
