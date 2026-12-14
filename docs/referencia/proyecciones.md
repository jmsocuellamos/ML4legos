# Principal components, manifold learning and MDS

Fitting and plots for PCA, other component variants and *manifold learning* methods.
Module `ml4legos.projection`, adapted from `cpl_lib.py`.

## Equivalences with `cpl_lib.py`

| Original function | New function |
|---|---|
| `var_contrib` | `dimred` (`.loadings` and `.scores`) |
| `plot_var_explained`, `graf_PCA` | `variance_table` and `plot_variance` |
| `optim_ncomp` | `choose_n_components` |
| `plot_contrib` | `plot_loadings` |
| `biplot_loadings` | `plot_variables` |
| `biplot_coordenadas` | `plot_scores` |
| `biplot_conjoint` | `biplot` |
| (new) | `plot_projections`, `plot_variable_map` |
| (new) | `stress_table`, `plot_stress`, `plot_shepard`, `plot_point_stress` (MDS) |

## What each method offers

| Method (`method`) | Variance / fit | Loadings and contributions | New data (`transform`) |
|---|---|---|---|
| `pca`, `ipca`, `svd` | exact explained variance | yes | yes |
| `fa` | sum of squared loadings of each factor | yes | yes |
| `sparsepca`, `ica`, `nmf` | reconstruction R² | yes (in ICA, mixing matrix) | yes |
| `kpca` | variance in the kernel space | no | yes |
| `isomap`, `lle`, `umap` | trustworthiness | no | yes |
| `spectral`, `tsne` | trustworthiness | no | no |
| `cmds` | GOF, Stress-1, RSQ | no | no |
| `mds`, `nmds` | Stress-1, RSQ | no | no |

**Contributions.** Only linear methods have loadings: each component is a combination of
the variables and it makes sense to talk about the contribution of each one (`plot_loadings` with
`kind="loadings"`, `"contribution"` in % or `"correlation"`; `plot_variables`; `biplot`). In
nonlinear methods the dimensions are not combinations of the variables, so those functions raise an
explanatory error; to interpret them use `plot_variable_map`, which colours the projection by each
variable.

**Multidimensional scaling.** `cmds` (classical), `mds` (metric, SMACOF) and `nmds` (non-metric)
work with dissimilarities: `distance="euclidean"`, `"manhattan"`, `"cosine"`... or
`"precomputed"` if `X` is already the matrix. The fit is measured with **Kruskal's Stress-1** (0.20 poor,
0.10 fair, 0.05 good, 0.025 excellent), **RSQ** and, for the classical one, **GOF**. Plots:
`plot_stress` (stress by number of dimensions, from `stress_table`), `plot_shepard`
(Shepard diagram) and `plot_point_stress` (stress of each individual).

## The *trustworthiness* measure

*Trustworthiness* (Venna and Kaski, 2001; `sklearn.manifold.trustworthiness`) measures
**how well the local neighbours are preserved** when reducing the dimension. For each individual, its
*k* nearest neighbours in the projection are taken (k = 5 by default, parameter `n_neighbors` of `dimred`) and
it is checked whether they were also neighbours in the original data. "False neighbours" (close on the
plane, far away in reality) lower it, and the more so the farther away they were:

$$
T(k) = 1 - \frac{2}{n k (2n - 3k - 1)} \sum_{i=1}^{n} \sum_{j \in U_i(k)} \big(r(i,j) - k\big)
$$

where $U_i(k)$ are the points that are among the *k* neighbours of *i* in the projection but not in the
original space, and $r(i,j)$ is the rank of *j* among the neighbours of *i* in the original space.

Because it compares the distances between **all pairs** of individuals, with many individuals it needs
a lot of memory (about 10 GB with 20,000 rows). That is why, if there are more than 5,000, `dimred` and
`compare_embeddings` compute it on a **random sample** of 5,000 individuals, which gives a very
similar value. The size is changed with the `trust_samples` parameter of `dimred` (`None` uses all of them).

| Value | Rough reading |
|---|---|
| 1 | no false neighbours: the local structure is fully preserved |
| > 0.95 | very good |
| ≈ 0.90 | good |
| < 0.80 | the projection brings together points that were far apart |

It only measures the **local** structure: t-SNE usually scores high even though the distances between groups in its
plot mean nothing. For the global structure use the explained variance (PCA) or the stress
(MDS). In ML4legos it is always computed with the **first two dimensions** (the ones that are plotted),
which is why it appears as `Trustworthiness (2D)` and can be used to compare all the methods.

## Example

```python
from ml4legos import (dimred, plot_variance, choose_n_components, biplot, plot_scores,
                      plot_variable_map, plot_projections, plot_shepard, plot_stress, stress_table)

proj = dimred(X_train, "pca")            # numeric X without missing values (for example, from preproces_df)
plot_variance(proj)                        # explained and cumulative variance, scree plot
k = choose_n_components(proj, 80)          # number of components for 80 %
biplot(proj, y=y_train)                    # individuals and variables

tsne = dimred(X_train, "tsne", seed=42)
plot_scores(tsne, y=y_train)
plot_variable_map(tsne, X_train)           # no loadings: projection coloured by each variable

nmds = dimred(X_train, "nmds", seed=42)    # non-metric MDS
plot_shepard(nmds)
plot_stress(stress_table(X_train, "nmds", dimensions=range(1, 6)))
plot_projections(X_train, ["pca", "kpca", "isomap", "tsne"], y=y_train, seed=42)
```

::: ml4legos.projection.dimred

::: ml4legos.projection.Projection

::: ml4legos.projection.variance_table

::: ml4legos.projection.choose_n_components

::: ml4legos.projection.plot_variance

::: ml4legos.projection.plot_loadings

::: ml4legos.projection.plot_variables

::: ml4legos.projection.plot_scores

::: ml4legos.projection.biplot

::: ml4legos.projection.plot_projections

::: ml4legos.projection.plot_variable_map

## Multidimensional scaling

::: ml4legos.mds.stress_table

::: ml4legos.mds.plot_stress

::: ml4legos.mds.plot_shepard

::: ml4legos.mds.plot_point_stress

::: ml4legos.mds.dissimilarities

::: ml4legos.mds.kruskal_label
