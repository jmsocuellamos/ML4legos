# Hierarchical clustering: dendrogram and number of clusters

Module `ml4legos.hierarchical`. Functions for agglomerative hierarchical cluster analysis with
scikit-learn's `AgglomerativeClustering`:

- `plot_dendrogram`: dendrogram of the merge tree;
- `Hclust_selected_k`: choice of the number of clusters with the same four criteria as
  [`Kmeans_selected_k`](kmedias.md) (elbow of the within-cluster sum of squares, silhouette,
  Calinski-Harabasz and Davies-Bouldin).

Once the number of clusters is chosen, the rest of the analysis is the same as for K-means:
`silhouette_plot` (with `method="hierarchical"` or with the labels, `labels=`) and `validate_clusters`.

```python
from ml4legos import Hclust_selected_k, plot_dendrogram, silhouette_plot, validate_clusters

hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")  # standardizes X by default
hk.table, hk.best, hk.k                     # criteria, optimum of each one and proposed k
den = plot_dendrogram(hk.models[4], X)      # dendrogram cut into 4 clusters
sil = silhouette_plot(X, k=4, method="hierarchical", linkage="ward")
val = validate_clusters(y, hk.labels[4], X) # if the class is known
```

The available linkages are `ward` (merges the clusters that least increase the within-cluster sum of
squares; Euclidean distance only), `complete` (maximum distance between observations of the two clusters),
`average` (mean distance) and `single` (minimum distance; tends to chain clusters). `metric=` chooses the
distance (`"manhattan"`, `"cosine"`...), which the silhouette also uses.

## From the scikit-learn model to the dendrogram

`AgglomerativeClustering` does not draw the dendrogram; scipy does. The bridge is the `children_` attribute,
an $(n-1) \times 2$ matrix whose row $i$ holds the two nodes merged at step $i$: an index smaller than
$n$ is an original observation and one greater than or equal to $n$ is a cluster already formed (the one from step
$\text{index} - n$). With `children_`, the heights `distances_` (hence `compute_distances=True`) and the number
of observations below each merge, the **linkage matrix** expected by scipy is rebuilt,
`[child1, child2, distance, number of observations]`. This is what `linkage_matrix` does; with Ward linkage it gives the
same heights as `scipy.cluster.hierarchy.linkage`.

`plot_dendrogram` adapts to each situation:

| Situation | What it does |
|---|---|
| Model fitted with `distance_threshold=0, n_clusters=None` or with `compute_distances=True` | Uses its tree directly |
| Model fitted with `n_clusters` and without distances (incomplete tree) | With `X`, refits a copy with `compute_distances=True` and `compute_full_tree=True` (same clusters); without `X`, explanatory error |
| Unfitted model | Fits it with `X` |
| `Pipeline` (for example, `StandardScaler` + `AgglomerativeClustering`) | Uses the last step; if it refits, `X` first goes through the preprocessing |
| scipy linkage matrix | Uses it directly |
| Few observations (up to `max_leaves=50`) | Full tree, with the DataFrame index as leaf labels |
| Many observations | Truncates the tree (`truncate_mode="lastp"`, `p=30`): each leaf is a collapsed branch with its number of observations in brackets, and contracted merges are shown with small ticks |
| Cut with `n_clusters` or `height` (or the model's one) | Cut line, branches of each cluster in a shade of blue (grey above the cut) and clusters returned in `labels`, numbered from left to right |

## Truncation

With many observations the full tree is an unreadable "comb". What matters for choosing clusters are
the **last merges**, the top of the tree:

- `truncate="lastp"` with `p`: shows only the top $p$ nodes, that is, $p$ leaves and the last $p-1$
  merges; each leaf is a whole branch with its number of observations in brackets;
- `truncate="level"` with `p`: shows at most $p$ levels below the root;
- `truncate=None`: full tree (without labels if there are more than 200 observations).

Any other argument of `scipy.cluster.hierarchy.dendrogram` (`orientation`, `color_threshold`,
`leaf_rotation`, `leaf_font_size`, `ax`...) can be passed to `plot_dendrogram` or to `DendrogramResult.plot`.

## Choosing the number of clusters

The output includes the heights of the last merges, indexed by the number of clusters $k$ before
each one, with the **jump** with respect to the previous merge (difference `Jump` and ratio `Ratio`). If
going from $k$ to $k-1$ clusters makes the height shoot up, distant clusters are being merged, and $k$ is a good
candidate. The $k$ between 2 and 10 with the largest **relative** jump (`Ratio`) is proposed: the difference always favours
small $k$, because heights grow as one goes up the tree.

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ml4legos import plot_dendrogram

model = make_pipeline(StandardScaler(), AgglomerativeClustering(n_clusters=4, linkage="ward")).fit(X)
den = plot_dendrogram(model, X)           # refits with distances; cut at the model's 4 clusters
den.merges                                # heights of the last merges
den.labels, den.sizes                     # clusters of the cut
den.plot(truncate="level", p=4)           # another truncation
den.plot(orientation="right", p=20)       # horizontal

# several dendrograms in one figure
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
plot_dendrogram(model, X, truncate="lastp", p=12, ax=ax[0], show=False)
plot_dendrogram(model, X, truncate="level", p=3, ax=ax[1], show=False)
```

::: ml4legos.hierarchical.Hclust_selected_k

::: ml4legos.hierarchical.plot_dendrogram

::: ml4legos.hierarchical.DendrogramResult

::: ml4legos.hierarchical.linkage_matrix
