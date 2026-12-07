import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine

from ml4legos import (
    biplot, choose_n_components, plot_loadings, plot_projections, plot_scores, plot_variables,
    plot_variance, project, variance_table,
)
from ml4legos.projection import METHODS


@pytest.fixture(scope="module")
def wine():
    d = load_wine(as_frame=True)
    return d.data, d.target.astype("category").rename("cultivar")


def test_pca_matches_sklearn(wine):
    X, _ = wine
    p = project(X, "pca")
    assert p.scores.shape == (178, 13) and p.loadings.shape == (13, 13)
    t = variance_table(p)
    assert t["Cumulative variance (%)"].iloc[-1] == pytest.approx(100)
    assert t.iloc[0, 0] == pytest.approx(36.1988, abs=1e-3)
    assert choose_n_components(p, 80) == 5
    assert choose_n_components(p, 36) == 1
    # correlación = carga * sqrt(autovalor) con datos estandarizados
    ev = p.model.explained_variance_ * (len(X) - 1) / len(X)
    assert np.allclose(p.correlations["PC1"], p.loadings["PC1"] * np.sqrt(ev[0]), atol=1e-6)
    assert p.transform(X).iloc[:, 0].to_numpy() == pytest.approx(p.scores["PC1"].to_numpy())


@pytest.mark.parametrize("method", [m for m in METHODS if m != "umap"])
def test_all_methods(wine, method):
    X, y = wine
    p = project(X, method, n_components=2, seed=0)
    assert p.scores.shape == (178, 2)
    assert p.correlations.shape == (13, 2)
    assert "Trustworthiness (2D)" in p.quality
    if p.family == "manifold":
        assert p.variance is None and p.loadings is None
        with pytest.raises(ValueError, match="manifold"):
            variance_table(p)
    else:
        assert (p.variance["Explained variance (%)"] >= -1e-9).all()
        assert p.variance["Cumulative variance (%)"].iloc[-1] <= 100 + 1e-6
    for fig in (plot_scores(p, y, show=False), biplot(p, y, show=False),
                plot_variables(p, kind="correlation", show=False), plot_loadings(p, 1, kind="correlation", show=False)):
        assert fig is not None


def test_plots_and_options(wine):
    X, y = wine
    p = project(X, "pca")
    plot_variance(p, show=False)
    plot_loadings(p, "PC2", top=5, show=False)
    plot_variables(p, components=(1, 3), show=False)
    plot_scores(p, X["alcohol"], show=False)  # color numérico
    fig, res = plot_projections(X, ("pca", "isomap"), y=y, seed=0, show=False)
    assert set(res) == {"pca", "isomap"}
    kp = project(X, "kpca", n_components=None, kernel="poly", degree=2)
    assert kp.variance["Cumulative variance (%)"].iloc[-1] < 100


def test_errors(wine):
    X, _ = wine
    with pytest.raises(ValueError):
        project(X, "lda")
    with pytest.raises(TypeError):
        project(X.assign(g="a"), "pca")
    with pytest.raises(ValueError):
        project(X.assign(alcohol=np.nan), "pca")
    with pytest.warns(UserWarning, match="minmax"):
        project(X, "nmf")
    p = project(X, "pca", n_components=2)
    with pytest.warns(UserWarning):
        assert choose_n_components(p, 90) == 2
    with pytest.raises(ValueError):
        plot_loadings(p, 5, show=False)
    with pytest.raises(AttributeError):
        project(X, "tsne", seed=0).transform(X)
    with pytest.raises(ValueError, match="correlation"):
        plot_loadings(project(X, "kpca", n_components=2), 1, kind="loadings", show=False)
