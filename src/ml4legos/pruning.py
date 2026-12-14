"""Cost-complexity pruning (post-pruning) of decision trees.

``prune_tree`` starts from a decision tree trained with ``model_train`` (or the
optimised one from ``optimize_model``), grows the full tree :math:`T_0` with the
whole training sample and computes the sequence of nested subtrees of
weakest-link pruning (the *effective alphas* of
``cost_complexity_pruning_path``). Each subtree is scored by cross-validation
and :math:`\\alpha` is chosen with two criteria:

* **optimum**: the :math:`\\alpha` with the best mean of the metric;
* **parsimonious (1-SE rule)**: the largest :math:`\\alpha` (smallest tree)
  whose mean is within one standard error of the best.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .binary import _context, _fit
from .training import TrainedModel

__all__ = ["PRUNING_RULES", "PruningResult", "prune_tree"]

PRUNING_RULES = {
    "best": "The alpha with the best mean of the metric in cross-validation (optimal criterion)",
    "one_se": "The largest alpha (smallest tree) whose mean is within one standard error of the best",
}
"""Criterios para elegir alpha en ``prune_tree``."""

# hiperparámetros de pre-poda que se anulan para dejar crecer el árbol completo
_PREPRUNING = {"max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_leaf_nodes": None,
               "min_impurity_decrease": 0.0, "min_weight_fraction_leaf": 0.0}

_BEST_COLOR, _ONESE_COLOR = "#08306b", "#e6550d"
_EPS = 1e-6


# =========================================================================== resultado
@dataclass
class PruningResult:
    """Result of ``prune_tree``.

    Attributes
    ----------
    table : pandas.DataFrame
        One subtree per row (largest to smallest): ``Alpha``, number of leaves
        (``Leaves``), depth (``Depth``) and the cross-validation metric
        (``Mean``, ``SD`` and ``SE`` = SD / square root of K); ``Criterion``
        marks the optimal (``best``) and the parsimonious (``1-SE``) tree.
    alpha_best, alpha_1se : float
        Alpha chosen with each criterion.
    model : TrainedModel
        Tree pruned with the ``rule`` criterion, trained on the whole training
        sample and ready for ``predict_model`` or ``evaluate_predict``.
    model_best, model_1se : TrainedModel
        Tree pruned with each criterion.
    comparison : pandas.DataFrame
        Cross-validation metric (same folds) of the starting tree, the full
        tree :math:`T_0` and the two pruned ones.
    metrics : pandas.DataFrame
        All the metrics on the training sample for those trees.
    path : pandas.DataFrame
        Full pruning sequence: effective ``Alpha`` and total leaf impurity
        (``Impurity``) of each subtree.
    folds : pandas.DataFrame
        Value of the metric in each fold (columns) for each alpha (rows).
    metric : str
        Metric used.
    rule : str
        Criterion used to choose ``model``.
    greater_is_better : bool
        Whether higher values of the metric are better.
    """

    table: pd.DataFrame
    alpha_best: float
    alpha_1se: float
    model: TrainedModel
    model_best: TrainedModel
    model_1se: TrainedModel
    comparison: pd.DataFrame
    metrics: pd.DataFrame
    path: pd.DataFrame
    folds: pd.DataFrame
    metric: str
    rule: str
    greater_is_better: bool
    base: TrainedModel | None = None

    def plot(self):
        """Curve of the metric (mean ± SE) against alpha, with both criteria marked.

        The horizontal axis is symmetric-logarithmic so that small alphas (large
        trees) and large alphas (small trees) can be seen at the same time.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        t = self.table
        a, m, se = t["Alpha"].to_numpy(float), t["Mean"].to_numpy(float), t["SE"].to_numpy(float)
        fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
        ax.fill_between(a, m - se, m + se, color="#9ecae1", alpha=0.45, lw=0, label="Mean ± SE")
        ax.plot(a, m, "-o", color="#2171b5", markersize=3.5, lw=1.6, label=f"CV mean ({self.metric})")
        best = t.loc[t["Alpha"] == self.alpha_best].iloc[0]
        one = t.loc[t["Alpha"] == self.alpha_1se].iloc[0]
        thr = best["Mean"] - best["SE"] if self.greater_is_better else best["Mean"] + best["SE"]
        ax.axhline(thr, color="#636363", ls=":", lw=1.2,
                   label=f"{'Best − SE' if self.greater_is_better else 'Best + SE'} = {thr:.4f}")
        ax.axvline(self.alpha_best, color=_BEST_COLOR, lw=1.6,
                   label=f"Optimal: α = {self.alpha_best:.3g} ({int(best['Leaves'])} leaves, {best['Mean']:.4f})")
        ax.axvline(self.alpha_1se, color=_ONESE_COLOR, lw=1.6, ls="--",
                   label=f"1-SE: α = {self.alpha_1se:.3g} ({int(one['Leaves'])} leaves, {one['Mean']:.4f})")
        ax.plot([self.alpha_best], [best["Mean"]], "o", color=_BEST_COLOR, markersize=8)
        ax.plot([self.alpha_1se], [one["Mean"]], "D", color=_ONESE_COLOR, markersize=7)
        pos = a[a > 0]
        ax.set_xscale("symlog", linthresh=float(pos.min()) if len(pos) else 1e-6)
        ax.set_xlabel("α (cost-complexity parameter; larger = smaller tree)")
        ax.set_ylabel(f"{self.metric} (CV)")
        ax.grid(alpha=0.3)
        # eje superior: número de hojas en unos cuantos subárboles separados en el gráfico
        top = ax.twiny()
        top.set_xscale("symlog", linthresh=float(pos.min()) if len(pos) else 1e-6)
        top.set_xlim(ax.get_xlim())
        xd = ax.transData.transform(np.c_[a, m])[:, 0]
        span = (xd.max() - xd.min()) or 1.0
        chosen, last = [], -np.inf
        for i in np.argsort(xd):
            if xd[i] - last >= span / 9:
                chosen.append(i)
                last = xd[i]
        top.set_xticks(a[chosen], [str(int(v)) for v in t["Leaves"].to_numpy()[chosen]], fontsize=8)
        top.minorticks_off()
        top.set_xlabel("Leaves", fontsize=9)
        ax.legend(fontsize=8, loc="best")
        ax.set_title(f"Cost-complexity pruning: {self.metric} by cross-validation", fontsize=11)
        return fig

    def plot_path(self):
        """Total leaf impurity against the effective alpha of the pruning sequence.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt

        p = self.path
        fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
        ax.step(p["Alpha"], p["Impurity"], where="post", color="#2171b5", lw=1.6)
        ax.plot(p["Alpha"], p["Impurity"], "o", color="#2171b5", markersize=2.5)
        pos = p["Alpha"][p["Alpha"] > 0]
        ax.set_xscale("symlog", linthresh=float(pos.min()) if len(pos) else 1e-6)
        ax.axvline(self.alpha_best, color=_BEST_COLOR, lw=1.4, label="Optimal")
        ax.axvline(self.alpha_1se, color=_ONESE_COLOR, lw=1.4, ls="--", label="1-SE")
        ax.set_xlabel("Effective α")
        ax.set_ylabel("Total impurity of the leaves R(T)")
        ax.set_title("Pruning path: impurity of the leaves vs effective α", fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        return fig

    def plot_tree(self, which: str | None = None, max_depth: int | None = 3, fontsize: int = 8):
        """Draw the pruned tree.

        Parameters
        ----------
        which : {"best", "one_se"}, optional
            Tree drawn (by default, that of ``rule``).
        max_depth : int, optional
            Maximum depth drawn (``None`` = the whole tree).
        fontsize : int
            Font size.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from sklearn.tree import plot_tree

        which = which or self.rule
        if which not in PRUNING_RULES:
            raise ValueError(f"which must be one of {list(PRUNING_RULES)}.")
        mod = self.model_best if which == "best" else self.model_1se
        pipe = mod.pipeline
        tree = pipe[-1]
        names = None
        if len(pipe) > 1:
            try:
                names = [str(c) for c in pipe[:-1].get_feature_names_out()]
            except Exception:  # noqa: BLE001
                names = None
        elif hasattr(tree, "feature_names_in_"):
            names = [str(c) for c in tree.feature_names_in_]
        classes = [str(c) for c in mod.classes] if mod.classes else None
        depth = tree.get_depth() if max_depth is None else min(max_depth, tree.get_depth())
        width = max(10, min(30, 3.4 * 2 ** depth))
        fig, ax = plt.subplots(figsize=(width, 2.2 * (depth + 1)), layout="constrained")
        arts = plot_tree(tree, feature_names=names, class_names=classes, filled=False, rounded=True,
                         impurity=False, proportion=True, max_depth=max_depth, fontsize=fontsize, ax=ax)
        for art in arts:  # cajas en tonos azules
            box = art.get_bbox_patch()
            if box is not None:
                box.set_facecolor("#deebf7")
                box.set_edgecolor("#08519c")
        label = "optimal" if which == "best" else "1-SE"
        more = "" if max_depth is None or tree.get_depth() <= max_depth else f" (first {max_depth} levels)"
        ax.set_title(f"Pruned tree ({label}): α = {tree.ccp_alpha:.3g}, {tree.get_n_leaves()} leaves, "
                     f"depth {tree.get_depth()}{more}", fontsize=11)
        return fig

    def __repr__(self) -> str:
        return repr(self.table)

    def _repr_html_(self) -> str:
        return self.table._repr_html_()


# =========================================================================== cálculo
def _tree_estimator(model: TrainedModel):
    est = model.pipeline[-1]
    if isinstance(est, (DecisionTreeClassifier, DecisionTreeRegressor)):
        return est
    return None


def _collapse_alphas(tree) -> np.ndarray:
    r"""Alpha from which each node becomes a leaf in the optimal cost-complexity subtree.

    For each node t, the optimal cost of its branch is a concave, piecewise
    linear function of alpha, :math:`C_t(\alpha) = \min\{R(t) + \alpha,\;
    C_{left}(\alpha) + C_{right}(\alpha)\}`; the difference between the two terms
    grows with alpha, so the node collapses from a single value
    :math:`\alpha^*(t)` on. The subtree pruned with alpha is obtained by going
    down the full tree to the first node with :math:`\alpha^*(t) \le \alpha`.
    It is the same subtree that ``ccp_alpha`` gives in scikit-learn, without
    retraining the tree for each alpha.
    """
    t = tree.tree_
    left, right = t.children_left, t.children_right
    R = t.impurity * t.weighted_n_node_samples / t.weighted_n_node_samples[0]
    n = t.node_count
    astar = np.zeros(n)
    funcs = [None] * n
    for node in range(n - 1, -1, -1):  # los hijos tienen índices mayores que el padre
        if left[node] == -1:
            funcs[node] = (np.zeros(1), np.array([R[node]]), np.ones(1))
            continue
        bl, rl, ll = funcs[left[node]]
        br, rr, lr = funcs[right[node]]
        funcs[left[node]] = funcs[right[node]] = None
        bp = np.union1d(bl, br)
        il = np.searchsorted(bl, bp, side="right") - 1
        ir = np.searchsorted(br, bp, side="right") - 1
        rk, lk = rl[il] + rr[ir], ll[il] + lr[ir]
        # D(alpha) = rk + alpha*lk - R(t) - alpha: creciente; raíz en el tramo que la contiene
        d0 = rk + bp * lk - R[node] - bp
        if d0[0] >= 0:
            a = 0.0
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                cand = (R[node] - rk) / (lk - 1)
            nxt = np.r_[bp[1:], np.inf]
            ok = np.where((cand >= bp) & (cand <= nxt))[0]
            a = float(cand[ok[0]]) if len(ok) else float(bp[-1])
        a = max(a, 0.0)
        astar[node] = a
        keep = bp < a
        funcs[node] = (np.r_[bp[keep], a], np.r_[rk[keep], R[node]], np.r_[lk[keep], 1.0])
    return astar


def _subtree_size(tree, astar, alpha) -> tuple[int, int]:
    """Number of leaves and depth of the subtree pruned with ``alpha`` (without retraining)."""
    left, right = tree.tree_.children_left, tree.tree_.children_right
    leaves, depth, stack = 0, 0, [(0, 0)]
    while stack:
        node, d = stack.pop()
        if left[node] == -1 or (alpha > 0 and astar[node] <= alpha):
            leaves += 1
            depth = max(depth, d)
        else:
            stack.append((left[node], d + 1))
            stack.append((right[node], d + 1))
    return leaves, depth


class _PrunedPredictor:
    """Predictions of the subtree pruned with an alpha, from the already trained full tree."""

    def __init__(self, tree, X):
        self.tree = tree
        self.astar = _collapse_alphas(tree)
        self.classes_ = getattr(tree, "classes_", None)
        P = tree.decision_path(X).tocsr()
        depth = np.diff(P.indptr)
        width = int(depth.max())
        nodes = np.full((P.shape[0], width), -1, dtype=np.int64)
        rows = np.repeat(np.arange(P.shape[0]), depth)
        cols = np.arange(P.nnz) - np.repeat(P.indptr[:-1], depth)
        nodes[rows, cols] = P.indices  # de la raíz a la hoja (los índices crecen al bajar)
        self.nodes = nodes
        self.depth = depth
        A = np.full(nodes.shape, -1.0)
        A[rows, cols] = self.astar[P.indices]
        A[np.arange(P.shape[0]), depth - 1] = -1.0  # en la hoja siempre se para
        self.A = A

    def leaves(self, alpha):
        if alpha <= 0:
            stop = self.depth - 1
        else:
            stop = np.argmax(self.A <= alpha, axis=1)
        return self.nodes[np.arange(len(stop)), stop]

    def for_alpha(self, alpha):
        node = self.leaves(alpha)
        value = self.tree.tree_.value[node][:, 0, :]
        return _Fixed(value, self.classes_)


class _Fixed:
    """Object with fixed predict/predict_proba (to score a fold)."""

    def __init__(self, value, classes):
        self.value, self.classes_ = value, classes

    def predict_proba(self, X=None):
        v = self.value
        s = v.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return v / s

    def predict(self, X=None):
        if self.classes_ is None:
            return self.value[:, 0]
        return np.asarray(self.classes_)[np.argmax(self.value, axis=1)]


def _fold_scores(base, X, y, sw, alphas, tr, te, ctx, metric):
    """Metric on the test fold for each alpha: a single full tree per fold."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prep = clone(base[:-1]) if len(base) > 1 else None
        Xtr, Xte = X.iloc[tr], X.iloc[te]
        if prep is not None:
            Xtr_t = prep.fit_transform(Xtr, y[tr])
            Xte_t = prep.transform(Xte)
        else:
            Xtr_t, Xte_t = Xtr, Xte
        tree = clone(base[-1]).set_params(ccp_alpha=0.0)
        tree.fit(Xtr_t, y[tr], **({"sample_weight": sw[tr]} if sw is not None else {}))
        pp = _PrunedPredictor(tree, Xte_t)
        return [ctx.score(pp.for_alpha(float(a)), Xte_t, y[te], [metric])[metric] for a in alphas]


def _candidates(alphas: np.ndarray, max_alphas: int | None) -> np.ndarray:
    """Subset of the sequence: dense near the small trees and always with T0 and the root."""
    n = len(alphas)
    if max_alphas is None or n <= max_alphas:
        return alphas
    # índices contados desde el final (raíz) con espaciado geométrico
    back = np.unique(np.round(np.geomspace(1, n, max_alphas)).astype(int)) - 1
    idx = np.unique(np.r_[0, n - 1 - back, n - 1])
    return alphas[idx]


def prune_tree(
    model,
    X: pd.DataFrame,
    y,
    metric: str | None = None,
    rule: str = "best",
    folds: int = 10,
    seed: int | None = 42,
    full_tree: bool = True,
    max_alphas: int | None = 60,
    n_jobs: int | None = None,
    show: bool = True,
) -> PruningResult:
    """Cost-complexity pruning (post-pruning) of a decision tree.

    First the **full tree** :math:`T_0` is grown with the whole training sample
    and the sequence of nested subtrees
    :math:`T_0 \\supset T_1 \\supset \\dots \\supset` root of weakest-link
    pruning is computed (``cost_complexity_pruning_path``): each subtree is the
    optimum of the cost-complexity :math:`R_\\alpha(T) = R(T) + \\alpha |T|` on
    an interval of :math:`\\alpha` that starts at an *effective alpha*.

    Each subtree is scored by **cross-validation** with the chosen metric (the
    preprocessing is fitted within each fold) and :math:`\\alpha` is chosen
    with two criteria:

    * **optimum** (``rule="best"``): the best mean of the metric;
    * **parsimonious** (``rule="one_se"``): the largest :math:`\\alpha`
      (smallest tree) whose mean is within one standard error (SD / square root
      of K) of the best.

    The output shows the table of the sequence, the comparison with the starting
    and the full tree, the training metrics and the curve of the metric
    (mean ± SE) with both criteria marked.

    Parameters
    ----------
    model : TrainedModel or OptimizationResult
        Decision tree (``"dt"``) trained with ``model_train`` or the optimised
        one from ``optimize_model``; classification (binary or multiclass) or
        regression.
    X : pandas.DataFrame
        Predictors of the training sample (unpreprocessed).
    y : array-like
        Response of the training sample.
    metric : str, optional
        Cross-validation metric. By default, Recall (binary), Balanced
        Accuracy (multiclass) or SMAPE (regression).
    rule : {"best", "one_se"}
        Criterion used to choose the model returned in ``model`` (both trees
        are kept in ``model_best`` and ``model_1se``).
    folds : int
        Number of cross-validation folds.
    seed : int, default 42
        Seed of the folds.
    full_tree : bool
        If ``True`` (default), the full tree :math:`T_0` is grown without
        pre-pruning (``max_depth``, ``min_samples_split``, ``min_samples_leaf``,
        ``max_leaf_nodes``, ``min_impurity_decrease`` and
        ``min_weight_fraction_leaf`` are cancelled); the other hyperparameters
        (criterion, class weights...) are kept. With ``False`` the tree is
        pruned as configured.
    max_alphas : int or None
        Maximum number of effective alphas evaluated. If the sequence is longer,
        a subset that is denser near the small trees is taken (always including
        the full tree and the root). ``None`` = all.
    n_jobs : int, optional
        Parallel processes (``-1`` = all cores).
    show : bool
        Show the tables and the plot.

    Returns
    -------
    PruningResult
        With ``table``, ``alpha_best``, ``alpha_1se``, ``model`` (pruned tree
        ready for ``predict_model``), ``model_best``, ``model_1se``,
        ``comparison``, ``metrics``, ``path``, ``plot()``, ``plot_path()`` and
        ``plot_tree()``.
    """
    from .tuning import OptimizationResult

    if isinstance(model, OptimizationResult):
        model = model.model
    if not isinstance(model, TrainedModel):
        raise ValueError("model must be the result of model_train or optimize_model.")
    if _tree_estimator(model) is None:
        raise ValueError(
            f"Cost-complexity pruning only applies to decision trees (model 'dt'); "
            f"{model.name} is not one. Train one with model_train(X, y, 'dt', ...).")
    if rule not in PRUNING_RULES:
        raise ValueError(f"rule must be one of {list(PRUNING_RULES)}.")
    if int(folds) < 2:
        raise ValueError("folds must be at least 2.")
    if max_alphas is not None and int(max_alphas) < 3:
        raise ValueError("max_alphas must be at least 3 (or None).")
    if not isinstance(X, pd.DataFrame):
        raise ValueError("X must be a DataFrame with the predictor names.")
    folds = int(folds)
    seed = 42 if seed is None else seed
    task = "regression" if model.task == "regression" else "classification"

    base = model.unfitted()
    if "select" in base.named_steps:
        variables = list(base.named_steps["select"].columns)
    else:
        variables = list(X.columns)
    missing = [c for c in variables if c not in X.columns]
    if missing:
        raise ValueError(f"X is missing predictors of the model: {missing}.")
    ctx = _context(X[variables] if "select" not in base.named_steps else X, y, task, model.pos_label,
                   True if model.has_preprocessor else None,
                   bool(model.class_weights) if model.task == "binary" else None, folds)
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

    tree0 = base[-1]
    if tree0.get_params().get("random_state") is None:
        tree0.set_params(random_state=seed)
    if full_tree:
        tree0.set_params(**{k: v for k, v in _PREPRUNING.items() if k in tree0.get_params()})
    tree0.set_params(ccp_alpha=0.0)

    start = time.perf_counter()
    # 1. secuencia de poda del árbol completo con toda la muestra
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if len(base) > 1:
            prep = clone(base[:-1])
            Xt = prep.fit_transform(Xc, yc)
        else:
            Xt = Xc
        path = clone(tree0).cost_complexity_pruning_path(
            Xt, yc, **({"sample_weight": sw} if sw is not None else {}))
    all_alphas = np.maximum(np.asarray(path.ccp_alphas, dtype=float), 0.0)
    path_df = pd.DataFrame({"Alpha": all_alphas, "Impurity": np.asarray(path.impurities, dtype=float)},
                           index=pd.Index(range(len(all_alphas)), name="Subtree"))
    # alphas distintos (dos subárboles seguidos pueden tener el mismo alpha efectivo)
    uniq = np.unique(all_alphas)
    tol = 1e-12 * max(float(uniq[-1]), 1e-300)
    uniq = uniq[np.r_[True, np.diff(uniq) > tol]]  # quita alphas repetidos por redondeo
    uniq[uniq <= tol] = 0.0
    alphas = _candidates(uniq, max_alphas)
    # cada subárbol T_k es el óptimo en [alpha_k, alpha_k+1): se entrena con un alpha una millonésima
    # mayor que alpha_k para que los empates por redondeo no cambien el subárbol
    fit_alphas = np.where(alphas > 0, alphas * (1 + _EPS), 0.0)

    # 2. validación cruzada de cada subárbol
    from joblib import Parallel, delayed

    vals = Parallel(n_jobs=n_jobs)(
        delayed(_fold_scores)(base, Xc, yc, sw, fit_alphas, tr, te, ctx, metric) for tr, te in splits)
    folds_df = pd.DataFrame(np.array(vals, dtype=float).T, columns=[f"Fold {i}" for i in range(1, folds + 1)],
                            index=pd.Index(np.round(alphas, 10), name="Alpha"))
    mean, sd = folds_df.mean(axis=1).to_numpy(), folds_df.std(axis=1, ddof=1).to_numpy()
    k = folds_df.count(axis=1).to_numpy()
    se = sd / np.sqrt(np.maximum(k, 1))
    if np.isnan(mean).all():
        raise RuntimeError(f"Could not compute {metric} with this tree.")

    # 3. criterios
    ib = int(np.nanargmax(mean) if greater else np.nanargmin(mean))
    if greater:
        ok = mean >= mean[ib] - se[ib]
    else:
        ok = mean <= mean[ib] + se[ib]
    i1 = int(np.max(np.where(ok)[0]))  # mayor alpha = árbol más pequeño
    a_best, a_1se = float(alphas[ib]), float(alphas[i1])
    fit_of = {a_best: float(fit_alphas[ib]), a_1se: float(fit_alphas[i1]), 0.0: 0.0}

    # 4. tamaño de cada subárbol (con toda la muestra), a partir del árbol completo
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full0 = clone(tree0).fit(Xt, yc, **({"sample_weight": sw} if sw is not None else {}))
    astar0 = _collapse_alphas(full0)
    sizes = [_subtree_size(full0, astar0, float(a)) for a in fit_alphas]
    leaves, depth = [z[0] for z in sizes], [z[1] for z in sizes]
    crit = np.array([""] * len(alphas), dtype=object)
    crit[i1] = "1-SE"
    crit[ib] = "best" if ib != i1 else "best, 1-SE"
    table = pd.DataFrame({"Alpha": alphas, "Leaves": leaves, "Depth": depth, "Mean": mean, "SD": sd, "SE": se,
                          "Criterion": crit}, index=pd.Index(range(1, len(alphas) + 1), name="Subtree"))
    table[["Mean", "SD", "SE"]] = table[["Mean", "SD", "SE"]].round(4)
    path_time = time.perf_counter() - start

    # 5. modelos finales y comparación
    def pipe_with(a):
        p = clone(base)
        p.steps[-1] = ("model", clone(tree0).set_params(ccp_alpha=fit_of.get(float(a), float(a))))
        return p

    def cv_of(pipe):
        out = []
        for tr, te in splits:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = _fit(pipe, Xc.iloc[tr], yc[tr], None if sw is None else sw[tr])
                out.append(ctx.score(f, Xc.iloc[te], yc[te], [metric])[metric])
        return np.array(out, dtype=float)

    cands = {"original": (f"{model.name} (as trained)", model.unfitted()),
             "full": (f"{model.name} (full tree T0)", pipe_with(0.0)),
             "best": (f"{model.name} (pruned, optimal α = {a_best:.3g})", pipe_with(a_best)),
             "one_se": (f"{model.name} (pruned, 1-SE α = {a_1se:.3g})", pipe_with(a_1se))}
    metric_names = [c for c in model.metrics.columns if c not in ("Model", "Time (s)")] or list(ctx.store)
    crow, mrow, fitted = [], [], {}
    for key, (name, pipe) in cands.items():
        if key in ("best", "one_se"):
            v = folds_df.iloc[ib if key == "best" else i1].to_numpy(dtype=float)
        else:
            v = cv_of(pipe)
        t0 = time.perf_counter()
        f = _fit(pipe, Xc, yc, sw)
        el = time.perf_counter() - t0
        fitted[key] = (f, el)
        tr_ = f[-1]
        path_alpha = {"original": float(tr_.ccp_alpha), "full": 0.0, "best": a_best, "one_se": a_1se}[key]
        crow.append({"ID": key, "Model": name, "Alpha": path_alpha, "Leaves": tr_.get_n_leaves(),
                     "Depth": tr_.get_depth(), "Mean": np.nanmean(v), "SD": np.nanstd(v, ddof=1),
                     "SE": np.nanstd(v, ddof=1) / np.sqrt(np.sum(~np.isnan(v)))})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mrow.append({"ID": key, "Model": name, "Leaves": tr_.get_n_leaves(),
                         **ctx.score(f, Xc, yc, metric_names)})
    comparison = pd.DataFrame(crow).set_index("ID")
    comparison[["Mean", "SD", "SE"]] = comparison[["Mean", "SD", "SE"]].round(4)
    metrics = pd.DataFrame(mrow).set_index("ID").round(4)
    o, f_ = comparison.loc["original"], comparison.loc["full"]
    if o["Alpha"] == 0 and o["Leaves"] == f_["Leaves"] and o["Depth"] == f_["Depth"]:
        # el árbol de partida ya era el completo: la fila sería repetida
        comparison, metrics = comparison.drop(index="full"), metrics.drop(index="full")
        comparison = comparison.rename(index={"original": "full"})
        metrics = metrics.rename(index={"original": "full"})
        comparison.loc["full", "Model"] = metrics.loc["full", "Model"] = f"{model.name} (full tree T0, as trained)"

    def trained(key):
        f, el = fitted[key]
        name = cands[key][0]
        mt = pd.DataFrame([{"ID": model.id, "Model": name,
                            **metrics.loc[key].drop(["Model", "Leaves"]).to_dict(),
                            "Time (s)": round(el, 2)}]).set_index("ID").round(4)
        return TrainedModel(id=model.id, name=name, task=model.task, pipeline=f, metrics=mt,
                            classes=model.classes, pos_label=model.pos_label, class_weights=model.class_weights,
                            weighting=model.weighting, seed=seed, _w01=model._w01)

    m_best, m_1se = trained("best"), trained("one_se")
    result = PruningResult(
        table=table, alpha_best=a_best, alpha_1se=a_1se, model=m_best if rule == "best" else m_1se,
        model_best=m_best, model_1se=m_1se, comparison=comparison, metrics=metrics, path=path_df,
        folds=folds_df.round(4), metric=metric, rule=rule, greater_is_better=greater, base=model,
    )
    if show:
        _show_pruning(result, ctx, folds, path_time, full_tree, len(uniq))
    return result


def _show_pruning(res: PruningResult, ctx, folds, path_time, full_tree, n_path):
    from .eda import _show_figure, _show_table

    cvname = f"{folds}-fold CV" if ctx.kind == "regression" else f"{folds}-fold stratified CV"
    ctx.header(res.metric, f"{cvname} on the training sample (n = {len(ctx.y)})")
    print(f"Method: cost-complexity pruning of {res.base.name}; full tree T0 "
          + ("grown without pre-pruning" if full_tree else "with the model's own hyperparameters")
          + f" ({int(res.comparison.loc['full', 'Leaves'])} leaves)")
    shown = len(res.table)
    print(f"Pruning path: {n_path} effective alphas"
          + (f", {shown} evaluated" if shown < n_path else "")
          + f"; computed in {path_time:.1f} s")
    best = res.table.loc[res.table["Alpha"] == res.alpha_best].iloc[0]
    one = res.table.loc[res.table["Alpha"] == res.alpha_1se].iloc[0]
    print(f"Optimal: α = {res.alpha_best:.4g} ({int(best['Leaves'])} leaves, {res.metric} = {best['Mean']:.4f})"
          f" | 1-SE: α = {res.alpha_1se:.4g} ({int(one['Leaves'])} leaves, {res.metric} = {one['Mean']:.4f})"
          f" | returned model: {'optimal' if res.rule == 'best' else '1-SE'}")
    _show_table(res.table, f"{res.metric} of each subtree in the pruning sequence "
                           f"(mean, SD and SE = SD/√{folds} over {folds} folds)")
    _show_table(res.comparison, f"{res.metric}: tree as trained, full tree and pruned trees (same {folds} folds)")
    _show_table(res.metrics, "All metrics on the training sample")
    _show_figure(res.plot(), True)
