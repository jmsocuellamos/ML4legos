# K-means: number of clusters, silhouette and validation

Module `ml4legos.kmeans`. Three functions to work with scikit-learn's `KMeans`:

- `Kmeans_selected_k`: choose the number of clusters $k$ with four criteria (elbow of the inertia, silhouette,
  Calinski-Harabasz and Davies-Bouldin), with one plot per criterion and a report with the optimum of each one.
- `silhouette_plot`: silhouette plot of a solution.
- `validate_clusters`: validation report of a solution against a known classification (confusion
  table, Accuracy, ARI and NMI) and description of the clusters with the predictors (means, standard
  deviations, confidence intervals and a radar per cluster). It works for any clustering method, not just K-means.

For hierarchical clustering, see [Hierarchical clustering](jerarquico.md): `Hclust_selected_k` uses the same
criteria and `silhouette_plot(..., method="hierarchical")` the same silhouette.

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from ml4legos import Kmeans_selected_k, silhouette_plot, validate_clusters

X, y = df.drop(columns="class"), df["class"]

sel = Kmeans_selected_k(X, k_values=range(2, 11))   # standardizes X by default (scale=True)
sel.table                                           # inertia, silhouette, CH and DB for each k
sel.best                                            # optimal k for each criterion
sel.k                                               # proposed k (the most voted)

sil = silhouette_plot(X, k=4)                       # or labels= with a solution already obtained
sil.table                                           # mean, minimum and negative silhouettes by cluster

clusters = KMeans(n_clusters=4, n_init="auto", random_state=42).fit_predict(StandardScaler().fit_transform(X))
val = validate_clusters(y, clusters, X)             # X on its original scale, to describe the clusters
val.metrics                                         # Accuracy, ARI and NMI
val.confusion                                       # actual class × class assigned through the cluster
val.summary                                         # mean and SD of each predictor by cluster
val.ci                                              # confidence interval of the mean (95 %)
val.plot_radar()                                    # one radar per cluster: mean and confidence interval
```

`kmeans_selected_k` is the same `Kmeans_selected_k` with a lowercase name.

## Theoretical background

### Choosing the number of clusters

$k$ is a parameter that must be set. There is no foolproof rule, but there are several complementary
criteria:

* **Elbow method (inertia).** The inertia (within-cluster sum of squares) **always decreases**
  as $k$ grows (with $k = n$ it is 0). One looks for the **elbow**: the $k$ beyond which adding clusters no
  longer reduces the inertia much. Geometrically, it is where one stops "splitting real clusters" and starts
  "chopping good clusters". The function locates it as the point of the curve farthest from the line that
  joins the first and the last $k$ evaluated, with both axes normalized to $[0, 1]$ (*kneedle* method):
  the result depends on the sequence of $k$ evaluated.
* **Silhouette coefficient** (Rousseeuw). For each point it compares its **cohesion** $a(i)$ (mean distance
  to its own cluster) with its **separation** $b(i)$ (mean distance to the nearest neighbouring cluster):
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1].$$
  Close to **1** = well clustered; close to 0 = on the border; negative = probably misassigned.
  The $k$ that **maximizes** the mean silhouette is chosen.
* **Calinski-Harabasz** (higher = better): ratio between the dispersion **between** clusters and **within**
  clusters, corrected for the number of clusters.
* **Davies-Bouldin** (lower = better): mean similarity of each cluster with its most similar cluster (ratio
  between the sum of their dispersions and the distance between their centres).

The report gives the optimum of each criterion and proposes the most voted $k$ (in case of a tie, the one with
the highest silhouette). If the criteria do not agree, the cluster structure of the data is weak: it is worth looking at
the silhouette of the candidate solutions and at what the clusters mean.

K-means uses Euclidean distances, so a predictor with a large variance would dominate the result: by
default (`scale=True`) the predictors are **standardized** before clustering.

### Silhouette plot

It shows the silhouette of each observation, sorted within its cluster. A good solution has **wide**
blocks (most of them above the mean silhouette) of similar sizes; clusters with many
low or negative silhouettes (in orange) are poorly separated from their neighbour.

### Validation against a known classification

When the data have a categorical target variable, one can check whether the clusters
recover it. **Cluster numbers are arbitrary**: K-means cluster 0 need not
correspond to class 0. Before comparing, each cluster is **matched** with a class:

* `matching="hungarian"` (default): **one-to-one** matching that maximizes the number of hits
  (Hungarian algorithm on the contingency table). If there are more clusters than classes, the extra clusters
  take their majority class.
* `matching="majority"`: each cluster takes its majority class; several clusters may end up in the same
  class (and some class in none), which gives a somewhat optimistic Accuracy.

Metrics:

* **Accuracy**: share of observations whose cluster corresponds to their class, with the matching.
* **ARI** (adjusted Rand index): share of pairs of observations on which both
  classifications agree (together or apart), corrected for chance: 0 = like chance, 1 = perfect
  agreement.
* **NMI** (normalized mutual information): information shared by both classifications, from 0
  (independent) to 1 (identical).

ARI and NMI **do not depend** on the cluster numbers, so they do not need the matching.

With the predictors (`X`, on their original scale) the report describes the clusters: mean, standard
deviation and confidence interval of the mean (Student's t, level `confidence`) of each predictor by
cluster, and a **grid of radars**, one per cluster, with the mean (line) and its confidence interval
(shaded band). In the radars each axis is the **percentile**, within the whole sample, of the cluster mean
and of the ends of the interval, so that all predictors share the 0-100 scale. A
wide interval indicates a small cluster or one that is heterogeneous in that predictor.

## Reference

::: ml4legos.kmeans.Kmeans_selected_k

::: ml4legos.kmeans.KSelectionResult

::: ml4legos.kmeans.silhouette_plot

::: ml4legos.kmeans.SilhouetteResult

::: ml4legos.kmeans.validate_clusters

::: ml4legos.kmeans.ClusterValidation
