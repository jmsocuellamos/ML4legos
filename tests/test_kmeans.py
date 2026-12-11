import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_blobs

from ml4legos import Kmeans_selected_k, kmeans_selected_k, silhouette_plot, validate_clusters


@pytest.fixture
def blobs():
    X, y = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=0)
    X = pd.DataFrame(X * [1, 100], columns=["a", "b"])
    return X, pd.Series(np.array(["A", "B", "C"])[y])


def test_selected_k(blobs):
    X, _ = blobs
    r = Kmeans_selected_k(X, k_values=[2, 3, 4, 5, 6])
    assert list(r.table.index) == [2, 3, 4, 5, 6]
    assert r.table["Inertia"].is_monotonic_decreasing
    assert r.k == 3 and r.best.loc["Silhouette", "k"] == 3
    assert set(r.best.index) == {"Elbow", "Silhouette", "Calinski-Harabasz", "Davies-Bouldin"}
    r.plot()
    assert kmeans_selected_k is Kmeans_selected_k
    with pytest.raises(ValueError):
        Kmeans_selected_k(X, k_values=[1, 2])


def test_silhouette(blobs):
    X, _ = blobs
    s = silhouette_plot(X, k=3)
    assert len(s.values) == len(X) and s.table["n"].sum() == len(X) and s.mean > 0.5
    s2 = silhouette_plot(X, labels=s.labels, show=False)
    assert np.isclose(s2.mean, s.mean)
    with pytest.raises(ValueError):
        silhouette_plot(X, show=False)


def test_validate_label_switching(blobs):
    X, y = blobs
    codes = pd.factorize(y)[0]
    swapped = (codes + 1) % 3  # mismos grupos con otros números
    v = validate_clusters(y, swapped, X)
    assert v.metrics["Accuracy"] == 1 and v.metrics["ARI"] == 1 and v.metrics["NMI"] == 1
    assert (np.diag(v.confusion.to_numpy()) == v.confusion.sum(axis=1).to_numpy()).all()
    assert v.summary.shape == (2, 8) and v.profile.shape == (2, 3)
    v.plot_confusion(), v.plot_radar()
    assert (v.profile_lower <= v.profile + 1e-9).all().all() and (v.profile <= v.profile_upper + 1e-9).all().all()
    assert v.ci.shape == (2, 6)
    # más grupos que clases: los sobrantes toman su clase mayoritaria
    more = np.where((codes == 0) & (np.arange(len(codes)) % 2 == 0), 3, codes)
    v2 = validate_clusters(y, more, show=False)
    assert v2.metrics["Accuracy"] == 1 and len(v2.mapping) == 4
    v3 = validate_clusters(y, more, matching="majority", show=False)
    assert v3.metrics["Accuracy"] == 1
