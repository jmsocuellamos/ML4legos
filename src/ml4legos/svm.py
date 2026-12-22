"""Support vector machines with probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.svm import SVC, LinearSVC
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted, validate_data

__all__ = ["SVMClassifier"]


def _platt(C, class_weight):
    kw = {"alpha": 1 / C} if "alpha" in LogisticRegression().get_params() else {"C": C}
    return LogisticRegression(class_weight=class_weight, max_iter=5000, **kw)


class SVMClassifier(ClassifierMixin, BaseEstimator):
    r"""Support vector machine, linear or with kernel, that gives probabilities.

    The SVM of scikit-learn gives a decision function :math:`f(x)`, not a
    probability. This class adds the probabilities with Platt's method: the
    values of :math:`f(x)` for the training sample are obtained by
    cross-validation and a logistic regression is fitted on them,
    :math:`P(1 \mid x) = 1 / (1 + e^{-(a f(x) + b)})` with two classes (a
    multinomial one with more). The class assigned is the one with the highest
    probability. In this way the metrics that need probabilities, soft voting,
    the threshold and the Shapley values are available.

    Parameters
    ----------
    kernel : {"linear", "rbf", "poly", "sigmoid"}
        Kernel. ``"linear"`` uses ``LinearSVC`` (fast, with coefficients) and
        the others, ``SVC``.
    C : float
        Cost of the violations of the margin: a low value regularizes more.
    gamma : {"scale", "auto"} or float
        Reach of each case in the ``"rbf"``, ``"poly"`` and ``"sigmoid"`` kernels.
    degree : int
        Degree of the ``"poly"`` kernel.
    coef0 : float
        Constant of the ``"poly"`` and ``"sigmoid"`` kernels.
    class_weight : dict or "balanced", optional
        Class weights, used by the SVM and by the logistic regression.
    probability : bool
        ``False`` does not compute probabilities (faster, for example to search
        for hyperparameters).
    random_state : int
        Seed of the folds.

    Attributes
    ----------
    svm_ : LinearSVC or SVC
        Trained SVM.
    platt_ : LogisticRegression
        Logistic regression that turns the decision function into probabilities.
    decision_cv_ : numpy.ndarray
        Decision function of the training cases by cross-validation.

    Examples
    --------
    >>> model_train(X, y, SVMClassifier(kernel="rbf", C=10), preprocessor=prep)
    """

    def __init__(self, kernel="rbf", C=1.0, gamma="scale", degree=3, coef0=0.0, class_weight=None,
                 probability=True, random_state=0):
        self.kernel = kernel
        self.C = C
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.class_weight = class_weight
        self.probability = probability
        self.random_state = random_state

    def _svm(self):
        if self.kernel == "linear":
            return LinearSVC(C=self.C, class_weight=self.class_weight, max_iter=20000,
                             random_state=self.random_state)
        return SVC(kernel=self.kernel, C=self.C, gamma=self.gamma, degree=self.degree, coef0=self.coef0,
                   class_weight=self.class_weight, decision_function_shape="ovr", cache_size=500)

    def fit(self, X, y):
        """Train the SVM and, if ``probability=True``, its probabilities."""
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, counts = np.unique(y, return_counts=True)
        self.svm_ = self._svm().fit(X, y)
        if self.probability:
            if counts.min() < 2:
                raise ValueError("The probabilities need at least two cases of each class: use probability=False.")
            cv = StratifiedKFold(min(5, int(counts.min())), shuffle=True, random_state=self.random_state)
            D = cross_val_predict(self._svm(), X, y, cv=cv, method="decision_function")
            self.decision_cv_ = np.asarray(D).reshape(len(y), -1)
            # with kernel, a stronger penalty avoids extreme probabilities when the classes are separated
            self.platt_ = _platt(100.0 if self.kernel == "linear" else 1.0, self.class_weight).fit(self.decision_cv_, y)
        return self

    def _check(self, X):
        check_is_fitted(self)
        return validate_data(self, X, dtype=float, reset=False)

    def decision_function(self, X):
        """Decision function of the SVM."""
        return self.svm_.decision_function(self._check(X))

    @available_if(lambda self: self.probability)
    def predict_proba(self, X):
        """Probability of each class (Platt's method)."""
        return self.platt_.predict_proba(np.asarray(self.decision_function(X)).reshape(len(X), -1))

    def predict(self, X):
        """Class with the highest probability (or that of the SVM if ``probability=False``)."""
        if not self.probability:
            return self.svm_.predict(self._check(X))
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    @property
    def coef_(self):
        """Coefficients of the linear SVM."""
        return self.svm_.coef_

    @property
    def intercept_(self):
        """Intercept of the SVM."""
        return self.svm_.intercept_
