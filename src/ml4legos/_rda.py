"""Regularized discriminant analysis (Friedman, 1989)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data


class RegularizedDiscriminantAnalysis(ClassifierMixin, BaseEstimator):
    r"""Regularized discriminant analysis (RDA) of Friedman (1989).

    It lies between QDA (one covariance matrix per class) and LDA (one common
    matrix). Each class uses the covariance

    .. math::

        S_k(\lambda) = (1 - \lambda) S_k + \lambda S_w, \qquad
        S_k(\lambda, \gamma) = (1 - \gamma) S_k(\lambda)
        + \gamma \frac{\mathrm{tr}\, S_k(\lambda)}{p} I,

    where :math:`S_k` is the covariance of the class and :math:`S_w` the common
    covariance within the classes.

    Parameters
    ----------
    lam : float, default 0.0
        Between 0 (QDA) and 1 (LDA): how much the covariance of each class
        shrinks towards the common one.
    gamma : float, default 0.0
        Between 0 and 1: how much it also shrinks towards a sphere (useful with
        many predictors).
    priors : array-like, optional
        Prior probability of each class. By default, its share in the training
        sample.

    Attributes
    ----------
    classes_ : numpy.ndarray
        Classes.
    priors_ : numpy.ndarray
        Prior probabilities.
    means_ : numpy.ndarray
        Mean of each class (rows).
    covariance_ : list of numpy.ndarray
        Regularized covariance of each class.
    """

    def __init__(self, lam=0.0, gamma=0.0, priors=None):
        self.lam = lam
        self.gamma = gamma
        self.priors = priors

    def fit(self, X, y):
        """Estimate the mean and the regularized covariance of each class."""
        for name in ("lam", "gamma"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1.")
        X, y = validate_data(self, X, y, dtype=float)
        self.classes_, counts = np.unique(y, return_counts=True)
        n, p, K = len(y), X.shape[1], len(self.classes_)
        if K < 2:
            raise ValueError("The response must have at least two classes.")
        if counts.min() < 2:
            raise ValueError("Each class needs at least two cases to estimate its covariance.")
        if self.priors is None:
            self.priors_ = counts / n
        else:
            self.priors_ = np.asarray(self.priors, dtype=float)
            if len(self.priors_) != K or self.priors_.min() < 0 or self.priors_.sum() <= 0:
                raise ValueError(f"priors must have {K} non-negative values, one per class.")
            self.priors_ = self.priors_ / self.priors_.sum()
        self.means_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        S = [np.cov(X[y == c], rowvar=False).reshape(p, p) for c in self.classes_]
        Sw = sum((m - 1) * Sk for m, Sk in zip(counts, S)) / (n - K)
        self.covariance_, self._precision, logdet = [], [], []
        for Sk in S:
            C = (1 - self.lam) * Sk + self.lam * Sw
            C = (1 - self.gamma) * C + self.gamma * np.trace(C) / p * np.eye(p)
            C = C + (1e-9 * np.trace(C) / p + 1e-12) * np.eye(p)  # avoids exactly singular matrices
            self.covariance_.append(C)
            self._precision.append(np.linalg.inv(C))
            logdet.append(np.linalg.slogdet(C)[1])
        self._logdet = np.array(logdet)
        return self

    def _scores(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=float, reset=False)
        with np.errstate(divide="ignore"):
            logp = np.log(self.priors_)
        return np.column_stack([
            logp[k] - 0.5 * self._logdet[k]
            - 0.5 * np.einsum("ij,jk,ik->i", X - m, P, X - m)
            for k, (m, P) in enumerate(zip(self.means_, self._precision))])

    def decision_function(self, X):
        """Discriminant function of each class (with two classes, their difference)."""
        D = self._scores(X)
        return D[:, 1] - D[:, 0] if D.shape[1] == 2 else D

    def predict_log_proba(self, X):
        """Logarithm of the probability of each class."""
        from scipy.special import log_softmax

        return log_softmax(self._scores(X), axis=1)

    def predict_proba(self, X):
        """Probability of each class."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        """Class with the largest discriminant function."""
        return self.classes_[np.argmax(self._scores(X), axis=1)]
