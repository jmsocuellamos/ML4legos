import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine

from ml4legos import (
    biplot, choose_n_components, dimred, plot_loadings, plot_point_stress, plot_projections, plot_scores,
    plot_shepard, plot_stress, plot_variable_map, plot_variables, plot_variance, stress_table, variance_table,
)
from ml4legos.projection import METHODS


@pytest.fixture(scope="module")
def wine():
    d = load_wine(as_frame=True)
    return d.data, d.target.astype("category").rename("cultivar")


def test_pca_matches_sklearn(wine):
    X, _ = wine
    p = dimred(X, "pca")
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
    p = dimred(X, method, n_components=2, seed=0)
    assert p.scores.shape == (178, 2)
    assert p.correlations.shape == (13, 2)
    assert "Trustworthiness (2D)" in p.quality
    if p.variance is None:
        with pytest.raises(ValueError):
            variance_table(p)
    else:
        assert (p.variance["Explained variance (%)"] >= -1e-9).all()
        assert p.variance["Cumulative variance (%)"].iloc[-1] <= 100 + 1e-6
    plot_scores(p, y, show=False)
    plot_variable_map(p, X, variables=["alcohol", "proline"], show=False)
    if p.has_loadings:
        for kind in ("loadings", "contribution", "correlation"):
            plot_loadings(p, 1, kind=kind, show=False)
        plot_variables(p, kind="correlation", show=False)
        biplot(p, y, show=False)
    else:  # sin cargas no hay contribuciones ni flechas de variables
        for f in (lambda: plot_loadings(p, 1, show=False), lambda: plot_variables(p, show=False),
                  lambda: biplot(p, y, show=False)):
            with pytest.raises(ValueError, match="plot_variable_map"):
                f()


def test_contribution_sums_100(wine):
    X, _ = wine
    p = dimred(X, "pca")
    from ml4legos.projection import _matrix
    c, _ = _matrix(p, "contribution")
    assert np.allclose(c.sum(), 100)


def test_mds(wine):
    X, _ = wine
    c = dimred(X, "cmds")
    pca = dimred(X, "pca", n_components=2)
    assert np.allclose(np.abs(c.scores.to_numpy()), np.abs(pca.scores.to_numpy()), atol=1e-6)
    assert c.quality["GOF (%)"] == pytest.approx(pca.variance.iloc[-1, 1], abs=1e-3)
    n = dimred(X, "nmds", seed=0)
    m = dimred(X, "mds", seed=0)
    assert 0 < n.quality["Stress-1"] < 0.3 and 0 < n.quality["RSQ"] <= 1
    assert n.diagnostics["point_stress"].sum() == pytest.approx(100)
    with pytest.raises(AttributeError):
        m.transform(X)
    for p in (c, m, n):
        plot_shepard(p, show=False)
        plot_point_stress(p, top=10, show=False)
    t = stress_table(X, "nmds", dimensions=range(1, 4), seed=0)
    assert list(t.index) == [1, 2, 3] and t["Stress-1"].is_monotonic_decreasing
    plot_stress(t, show=False)
    assert "GOF (%)" in stress_table(X, "cmds", dimensions=[1, 2]).columns
    with pytest.raises(ValueError):
        plot_shepard(pca, show=False)


def test_mds_precomputed_and_distances():
    D = pd.DataFrame([[0, 3, 4, 5], [3, 0, 5, 4], [4, 5, 0, 3], [5, 4, 3, 0]],
                     index=list("ABCD"), columns=list("ABCD"), dtype=float)
    p = dimred(D, "cmds", distance="precomputed")
    assert p.quality["Stress-1"] < 1e-8 and p.correlations is None
    assert list(p.scores.index) == list("ABCD")
    with pytest.raises(ValueError):
        dimred(D.iloc[:, :3], "cmds", distance="precomputed")
    X = load_wine(as_frame=True).data
    assert dimred(X, "nmds", distance="manhattan", seed=0).quality["Stress-1"] > 0
    with pytest.raises(ValueError):
        dimred(X, "pca", distance="manhattan")


def test_plots_and_options(wine):
    X, y = wine
    p = dimred(X, "pca")
    plot_variance(p, show=False)
    plot_loadings(p, "PC2", top=5, show=False)
    plot_variables(p, components=(1, 3), show=False)
    plot_scores(p, X["alcohol"], show=False)  # color numérico
    fig, res = plot_projections(X, ("pca", "isomap"), y=y, seed=0, show=False)
    assert set(res) == {"pca", "isomap"}
    kp = dimred(X, "kpca", n_components=None, kernel="poly", degree=2)
    assert kp.variance["Cumulative variance (%)"].iloc[-1] < 100


def test_errors(wine):
    X, _ = wine
    with pytest.raises(ValueError):
        dimred(X, "lda")
    with pytest.raises(TypeError):
        dimred(X.assign(g="a"), "pca")
    with pytest.raises(ValueError):
        dimred(X.assign(alcohol=np.nan), "pca")
    with pytest.warns(UserWarning, match="minmax"):
        dimred(X, "nmf")
    p = dimred(X, "pca", n_components=2)
    with pytest.warns(UserWarning):
        assert choose_n_components(p, 90) == 2
    with pytest.raises(ValueError):
        plot_loadings(p, 5, show=False)
    with pytest.raises(AttributeError):
        dimred(X, "tsne", seed=0).transform(X)
    with pytest.raises(ValueError, match="has no loadings"):
        plot_loadings(dimred(X, "kpca", n_components=2), 1, show=False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dimred(X, "pca", scale=None).transform(X)  # sin aviso de nombres de columnas


def test_dimred_por_defecto_min_n_p():
    # Más variables que individuos: por defecto min(n, p) componentes, sin error
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(30, 200)))
    p = dimred(X, "pca", scale=None)
    assert p.scores.shape == (30, 30)
    p = dimred(X, "svd", scale=None)
    assert p.scores.shape[1] == 30
    # Más individuos que variables: todas las variables
    p = dimred(pd.DataFrame(rng.normal(size=(50, 4))), "pca")
    assert p.scores.shape == (50, 4)


def test_trustworthiness_submuestra():
    from ml4legos._trust import sampled_trustworthiness

    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 5))
    emb = X[:, :2]
    total = sampled_trustworthiness(X, emb, max_samples=None)
    muestra = sampled_trustworthiness(X, emb, max_samples=300)
    assert abs(total - muestra) < 0.05
    p = dimred(pd.DataFrame(X), "pca", trust_samples=300)
    assert 0 < p.quality["Trustworthiness (2D)"] <= 1


def test_model_params_and_labelled_projections():
    import matplotlib
    matplotlib.use("Agg")
    from sklearn.datasets import make_swiss_roll
    from ml4legos.projection import dimred, plot_projections
    X, _ = make_swiss_roll(300, random_state=0)
    p = dimred(X, "isomap", scale=None, model_params={"n_neighbors": 12})
    assert p.model.n_neighbors == 12 and p.quality["Fit time (s)"] >= 0
    lle = dimred(X, "lle", scale=None, model_params={"n_neighbors": 12, "method": "modified"})
    assert lle.model.method == "modified"
    fig, res = plot_projections(X, {"Isomap (k = 8)": ("isomap", {"model_params": {"n_neighbors": 8}}),
                                    "PCA": "pca"}, scale=None, show=False)
    assert list(res) == ["Isomap (k = 8)", "PCA"] and res["Isomap (k = 8)"].model.n_neighbors == 8


def test_labelled_projections_override_seed():
    import matplotlib
    matplotlib.use("Agg")
    from sklearn.datasets import make_blobs
    from ml4legos.projection import plot_projections
    X, _ = make_blobs(60, random_state=0)
    _, res = plot_projections(X, {"seed 1": ("tsne", {"seed": 1, "perplexity": 10}),
                                  "seed 2": ("tsne", {"seed": 2, "perplexity": 10})}, show=False)
    assert res["seed 1"].model.random_state == 1 and res["seed 2"].model.random_state == 2
