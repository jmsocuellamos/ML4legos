# Componentes principales y manifold learning

Ajuste y gráficos de PCA, otras variantes de componentes y métodos de *manifold learning*.
Módulo `ml4legos.projection`, adaptado de `cpl_lib.py`.

## Equivalencias con `cpl_lib.py`

| Función original | Función nueva |
|---|---|
| `var_contrib` | `project` (`.loadings` y `.scores`) |
| `plot_var_explained`, `graf_PCA` | `variance_table` y `plot_variance` |
| `optim_ncomp` | `choose_n_components` |
| `plot_contrib` | `plot_loadings` |
| `biplot_loadings` | `plot_variables` |
| `biplot_coordenadas` | `plot_scores` |
| `biplot_conjoint` | `biplot` |
| (nueva) | `plot_projections` |

## Qué ofrece cada método

| Método (`method`) | Varianza explicada | Cargas | Correlaciones | Datos nuevos (`transform`) |
|---|---|---|---|---|
| `pca`, `ipca`, `svd` | exacta | sí | sí | sí |
| `kpca` | en el espacio del núcleo | no | sí | sí |
| `fa` | suma de cargas² | sí | sí | sí |
| `sparsepca`, `ica`, `nmf` | R² de reconstrucción | sí | sí | sí |
| `isomap`, `lle` | no | no | sí | sí |
| `spectral`, `mds`, `tsne` | no | no | sí | no |
| `umap` (extra `manifold`) | no | no | sí | sí |

En todos los métodos se calcula la *trustworthiness* de las dos primeras componentes (`proj.quality`),
que mide si los vecinos en el plano también lo eran en los datos originales (1 = perfecto).

## Ejemplo

```python
from ml4legos import project, plot_variance, choose_n_components, biplot, plot_projections

proj = project(X_train, "pca")            # X numérica y sin perdidos (por ejemplo, de preproces_df)
plot_variance(proj)                        # varianza explicada, acumulada y sedimentación
k = choose_n_components(proj, 80)          # nº de componentes para el 80 %
biplot(proj, y=y_train)                    # individuos y variables

tsne = project(X_train, "tsne", seed=42)
biplot(tsne, y=y_train)                    # en manifold, las flechas son correlaciones
plot_projections(X_train, ["pca", "kpca", "isomap", "tsne"], y=y_train, seed=42)
```

::: ml4legos.projection.project

::: ml4legos.projection.Projection

::: ml4legos.projection.variance_table

::: ml4legos.projection.choose_n_components

::: ml4legos.projection.plot_variance

::: ml4legos.projection.plot_loadings

::: ml4legos.projection.plot_variables

::: ml4legos.projection.plot_scores

::: ml4legos.projection.biplot

::: ml4legos.projection.plot_projections
