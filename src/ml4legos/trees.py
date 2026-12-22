"""Rules and drawing of a decision tree."""

from __future__ import annotations

import warnings
from io import BytesIO

import numpy as np
import pandas as pd

from ._pipes import transformers
from ._result import as_model, finish
from ._style import COLORS

__all__ = ["draw_tree", "tree_path", "tree_rules"]


def _tree(model):
    model = as_model(model)
    est = model.estimator
    if not hasattr(est, "tree_"):
        raise ValueError(f"{model.name} is not a decision tree.")
    from .importance import _model_columns

    return model, est, _model_columns(model, est.n_features_in_)


def _original_scale(model, names, X):
    """For each column, (a, b) with column = a * predictor + b; None if it cannot be undone."""
    out = [(1.0, 0.0)] * len(names)
    prep = transformers(model.pipeline)
    if X is None or not len(prep):
        return out
    from .prediction import _as_frame

    D = _as_frame(model, X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = np.asarray(prep.transform(D), dtype=float)
    for j, n in enumerate(names):
        if n not in D.columns or not pd.api.types.is_numeric_dtype(D[n]):
            continue
        x = D[n].to_numpy(dtype=float)
        ok = np.isfinite(x)
        if ok.sum() < 2 or np.ptp(x[ok]) == 0:
            continue
        lo, hi = np.flatnonzero(ok)[[np.argmin(x[ok]), np.argmax(x[ok])]]
        a = (T[hi, j] - T[lo, j]) / (x[hi] - x[lo])
        b = T[lo, j] - a * x[lo]
        if a > 0 and np.allclose(a * x[ok] + b, T[ok, j], atol=1e-6 * max(1.0, np.abs(T[ok, j]).max())):
            out[j] = (a, b)
    return out


def _num(v):
    return f"{v:.4g}"


def _conditions(limits, names):
    text = []
    for f, (lo, hi) in limits.items():
        if lo is not None and hi is not None:
            text.append(f"{_num(lo)} < {names[f]} <= {_num(hi)}")
        elif hi is not None:
            text.append(f"{names[f]} <= {_num(hi)}")
        else:
            text.append(f"{names[f]} > {_num(lo)}")
    return " AND ".join(text) or "(all the cases)"


def _narrow(limits, f, u, left):
    lo, hi = limits.get(f, (None, None))
    new = dict(limits)
    new[f] = (lo, u if hi is None else min(hi, u)) if left else (u if lo is None else max(lo, u), hi)
    return new


def _node_output(model, tree, node):
    """Content of a node: shares of the classes, or mean in regression."""
    v = tree.value[node].ravel()
    return float(v[0]) if model.task == "regression" else v / v.sum()


def tree_rules(model, X: pd.DataFrame | None = None, show: bool = True) -> pd.DataFrame:
    """Rules of a decision tree: one row per leaf with the condition that leads to it.

    If a predictor appears several times along the way, its conditions are
    joined into the narrowest interval.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained decision tree (``"dt"``, ``prune_tree``...).
    X : pandas.DataFrame, optional
        Training predictors, unpreprocessed. If the preprocessing standardises
        the predictors, they allow the rules to be written in the original units.
    show : bool
        Show the table.

    Returns
    -------
    pandas.DataFrame
        One row per leaf, from the most to the least frequent: the rule, the
        number of training cases, the share of each class (with the class
        weights, if any) and the class assigned; in regression, the prediction.
    """
    model, est, names = _tree(model)
    t, scale, rows = est.tree_, _original_scale(model, names, X), []

    def down(node, limits):
        if t.children_left[node] == -1:
            row = {"Rule": _conditions(limits, names), "Cases": int(t.n_node_samples[node])}
            v = _node_output(model, t, node)
            if model.task == "regression":
                row["Prediction"] = round(v, 4)
            else:
                row.update({f"% {c}": round(100 * v[k], 1) for k, c in enumerate(model.classes)})
                row["Class"] = model.classes[int(np.argmax(v))]
            rows.append(row)
            return
        f = t.feature[node]
        a, b = scale[f]
        u = (t.threshold[node] - b) / a
        down(t.children_left[node], _narrow(limits, f, u, True))
        down(t.children_right[node], _narrow(limits, f, u, False))

    down(0, {})
    table = pd.DataFrame(rows).sort_values("Cases", ascending=False, kind="stable").reset_index(drop=True)
    table.index = pd.RangeIndex(1, len(table) + 1, name="Leaf")
    if show:
        finish(None, table, f"Rules of {model.name} ({len(table)} leaves, depth {est.get_depth()})", True)
    return table


def tree_path(model, cases, X: pd.DataFrame | None = None, show: bool = True) -> pd.DataFrame:
    """Path of some cases through a decision tree, step by step.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained decision tree.
    cases : pandas.DataFrame, pandas.Series or dict
        Cases, with the same columns as in training.
    X : pandas.DataFrame, optional
        Training predictors, to write the thresholds in the original units (see
        ``tree_rules``).
    show : bool
        Show the table.

    Returns
    -------
    pandas.DataFrame
        For each case, one row per node of its path: the question, the answer,
        the training cases of the node and its class shares (or its mean).
    """
    from .prediction import _as_frame

    model, est, names = _tree(model)
    D = _as_frame(model, cases)
    prep = transformers(model.pipeline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T = np.asarray(prep.transform(D) if len(prep) else D, dtype=float)
    t, scale, rows = est.tree_, _original_scale(model, names, X), []
    for i, case in enumerate(D.index):
        node, step = 0, 1
        while True:
            v = _node_output(model, t, node)
            row = {"Case": case, "Step": step}
            leaf = t.children_left[node] == -1
            if leaf:
                row.update({"Question": "leaf", "Answer": f"{v:.4g}" if model.task == "regression"
                            else str(model.classes[int(np.argmax(v))])})
            else:
                f = t.feature[node]
                a, b = scale[f]
                value = T[i, f]
                if np.isnan(value):
                    left = bool(t.missing_go_to_left[node])
                else:
                    left = np.float32(value) <= t.threshold[node]
                row.update({"Question": f"{names[f]} <= {_num((t.threshold[node] - b) / a)}?",
                            "Answer": f"{'yes' if left else 'no'} ({_num((value - b) / a)})"})
            row["Cases"] = int(t.n_node_samples[node])
            if model.task == "regression":
                row["Mean"] = round(v, 4)
            else:
                row.update({f"% {c}": round(100 * v[k], 1) for k, c in enumerate(model.classes)})
            rows.append(row)
            if leaf:
                break
            node, step = t.children_left[node] if left else t.children_right[node], step + 1
    table = pd.DataFrame(rows).set_index(["Case", "Step"])
    if show:
        finish(None, table, f"Path through {model.name}", True)
    return table


def _colour(model, v, lo, hi):
    from matplotlib.colors import to_hex, to_rgb

    if model.task == "regression":
        base, s = to_rgb(COLORS[0]), (v - lo) / (hi - lo) if hi > lo else 0
    else:
        k, K = int(np.argmax(v)), len(v)
        base, s = to_rgb(COLORS[k % len(COLORS)]), (v[k] - 1 / K) / (1 - 1 / K)
    return to_hex([1 - (1 - c) * (0.08 + 0.5 * s) for c in base])


def _nodes(model, est, names, X, max_depth):
    """Text and colour of each node drawn, and the edges between them."""
    t, scale = est.tree_, _original_scale(model, names, X)
    reg = model.task == "regression"
    vals = t.value[:, 0, 0] if reg else np.zeros(1)
    nodes, edges = {}, []

    def down(node, depth):
        v = _node_output(model, t, node)
        leaf = t.children_left[node] == -1
        lines = []
        if not leaf:
            f = t.feature[node]
            a, b = scale[f]
            lines.append(f"{names[f]} <= {_num((t.threshold[node] - b) / a)}?")
        lines.append(f"n = {int(t.n_node_samples[node])}")
        if reg:
            lines.append(f"mean = {_num(v)}")
        else:
            if len(v) <= 5:
                lines.append(" / ".join(f"{100 * x:.0f}%" for x in v))
            else:
                lines.append(f"{100 * v.max():.0f}%")
            lines.append(str(model.classes[int(np.argmax(v))]))
        if not leaf and max_depth is not None and depth >= max_depth:
            lines[0] = "(...)"
            leaf = True
        nodes[node] = (lines, _colour(model, v, vals.min(), vals.max()), leaf)
        if not leaf:
            for child, answer in ((t.children_left[node], "yes"), (t.children_right[node], "no")):
                edges.append((node, child, answer))
                down(child, depth + 1)

    down(0, 0)
    return nodes, edges


def _graphviz(nodes, edges, dpi):
    """Image drawn by Graphviz, or None if it is not installed."""
    try:
        import graphviz
    except ImportError:
        return None
    from matplotlib.image import imread

    g = graphviz.Digraph(graph_attr={"dpi": str(dpi), "nodesep": "0.15", "ranksep": "0.35"},
                         node_attr={"shape": "box", "style": "filled,rounded", "fontname": "helvetica",
                                    "fontsize": "11", "color": "#374151"},
                         edge_attr={"fontname": "helvetica", "fontsize": "10", "color": "#374151"})
    for i, (lines, color, _) in nodes.items():
        g.node(str(i), graphviz.escape("\n".join(lines)).replace("\n", r"\n"), fillcolor=color)
    for a, b, answer in edges:
        g.edge(str(a), str(b), label=f" {answer}")
    try:
        return imread(BytesIO(g.pipe(format="png")), format="png")
    except graphviz.ExecutableNotFound:
        return None


def _matplotlib(nodes, edges, title):
    """Drawing without Graphviz: the leaves side by side and each node above its children."""
    import matplotlib.pyplot as plt

    children = {}
    for a, b, answer in edges:
        children.setdefault(a, []).append((b, answer))
    pos, counter = {}, [0]

    def place(node, depth):
        if node not in children:
            pos[node] = (counter[0], -depth)
            counter[0] += 1
            return
        for b, _ in children[node]:
            place(b, depth + 1)
        pos[node] = (np.mean([pos[b][0] for b, _ in children[node]]), -depth)

    place(0, 0)
    depth = -min(p[1] for p in pos.values())
    fig, ax = plt.subplots(figsize=(max(5, 1.55 * counter[0]), 1.5 * depth + 1.6))
    for a, b, answer in edges:
        ax.plot(*zip(pos[a], pos[b]), color="#374151", lw=1, zorder=1)
        ax.text((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2, answer, fontsize=8, ha="center",
                bbox={"fc": "white", "ec": "none", "pad": 0.5}, zorder=2)
    for i, (lines, color, _) in nodes.items():
        ax.text(*pos[i], "\n".join(lines), ha="center", va="center", fontsize=8, zorder=3,
                bbox={"boxstyle": "round,pad=0.35", "fc": color, "ec": "#374151"})
    ax.set_xlim(-0.6, counter[0] - 0.4)
    ax.set_ylim(-depth - 0.5, 0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    return fig


def draw_tree(model, X: pd.DataFrame | None = None, max_depth: int | None = None, title: str | None = None,
              dpi: int = 110, show: bool = True):
    """Draw a decision tree.

    Each box has the colour of its majority class (more intense the purer the
    node), the question, the number of training cases, the share of each class
    in the order of ``classes`` and the majority class; in regression, the mean.
    The branch on the left is always "yes". It is drawn with Graphviz if it is
    installed, as in Google Colab, and with matplotlib if it is not.

    Parameters
    ----------
    model : TrainedModel or result that contains one
        Trained decision tree (``"dt"``, ``prune_tree``...).
    X : pandas.DataFrame, optional
        Training predictors, unpreprocessed, to write the thresholds in the
        original units (see ``tree_rules``).
    max_depth : int, optional
        Levels drawn (all by default); the branches cut are marked with ``(...)``.
    title : str, optional
        Title of the plot.
    dpi : int
        Resolution of the drawing.
    show : bool
        Show the plot.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    from .eda import _show_figure

    model, est, names = _tree(model)
    if title is None:
        title = f"{model.name}: depth {est.get_depth()}, {est.get_n_leaves()} leaves"
        if max_depth is not None and max_depth < est.get_depth():
            title += f" (first {max_depth} levels)"
        if model.task != "regression" and len(model.classes) <= 5:
            title += f"\n% = {' / '.join(map(str, model.classes))}"
    nodes, edges = _nodes(model, est, names, X, max_depth)
    img = _graphviz(nodes, edges, dpi)
    if img is None:
        fig = _matplotlib(nodes, edges, title)
    else:
        w, h = img.shape[1] / 100, img.shape[0] / 100
        fig, ax = plt.subplots(figsize=(max(w, 4), h + 0.6))
        ax.imshow(img, interpolation="antialiased")
        ax.axis("off")
        ax.set_title(title, fontsize=11)
        fig.tight_layout()
    _show_figure(fig, show)
    return fig
