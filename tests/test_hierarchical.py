import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml4legos import linkage_matrix, plot_dendrogram


def _data(n=120):
    X, _ = make_blobs(n_samples=n, centers=4, cluster_std=0.6, random_state=42)
    return pd.DataFrame(X, columns=["a", "b"])


def test_linkage_matches_scipy():
    X = _data(30)
    m = AgglomerativeClustering(distance_threshold=0, n_clusters=None, compute_distances=True).fit(X)
    Z = linkage_matrix(m)
    assert Z.shape == (29, 4)
    assert Z[-1, 3] == 30
    assert np.allclose(np.sort(Z[:, 2]), np.sort(linkage(X.values, "ward")[:, 2]))


def test_refit_and_cut_reproduce_labels():
    X = _data()
    m = AgglomerativeClustering(n_clusters=4).fit(X)  # sin distancias ni árbol completo
    with pytest.raises(ValueError):
        plot_dendrogram(m, show=False)
    r = plot_dendrogram(m, X, show=False)
    assert r.n_clusters == 4 and r.sizes.sum() == len(X)
    assert adjusted_rand_score(m.labels_, r.labels) == 1.0
    assert r.k_jump == 4
    assert list(r.merges.columns) == ["Height", "Jump", "Ratio"]


def test_pipeline_linkage_and_plots():
    X = _data()
    pipe = make_pipeline(StandardScaler(), AgglomerativeClustering(n_clusters=3, linkage="average"))
    r = plot_dendrogram(pipe, X, show=False)
    assert r.n_clusters == 3 and r.linkage_method == "average"
    for t in ("auto", "lastp", "level", None):
        r.plot(truncate=t, p=5)
    r.plot(orientation="right")
    z = plot_dendrogram(linkage(X.values, "complete"), height=2.0, show=False)
    assert z.height == 2.0 and z.labels is not None
