# Componentes principales, manifold learning y MDS

Ajuste y gráficos de PCA, otras variantes de componentes y métodos de *manifold learning*.
Módulo `ml4legos.projection`, adaptado de `cpl_lib.py`.

## Equivalencias con `cpl_lib.py`

| Función original | Función nueva |
|---|---|
| `var_contrib` | `dimred` (`.loadings` y `.scores`) |
| `plot_var_explained`, `graf_PCA` | `variance_table` y `plot_variance` |
| `optim_ncomp` | `choose_n_components` |
| `plot_contrib` | `plot_loadings` |
| `biplot_loadings` | `plot_variables` |
| `biplot_coordenadas` | `plot_scores` |
| `biplot_conjoint` | `biplot` |
| (nueva) | `plot_projections`, `plot_variable_map` |
| (nueva) | `stress_table`, `plot_stress`, `plot_shepard`, `plot_point_stress` (MDS) |

## Qué ofrece cada método

| Método (`method`) | Varianza / ajuste | Cargas y contribuciones | Datos nuevos (`transform`) |
|---|---|---|---|
| `pca`, `ipca`, `svd` | varianza explicada exacta | sí | sí |
| `fa` | suma de cargas² de cada factor | sí | sí |
| `sparsepca`, `ica`, `nmf` | R² de reconstrucción | sí (en ICA, matriz de mezcla) | sí |
| `kpca` | varianza en el espacio del núcleo | no | sí |
| `isomap`, `lle`, `umap` | trustworthiness | no | sí |
| `spectral`, `tsne` | trustworthiness | no | no |
| `cmds` | GOF, Stress-1, RSQ | no | no |
| `mds`, `nmds` | Stress-1, RSQ | no | no |

**Contribuciones.** Solo los métodos lineales tienen cargas: cada componente es una combinación de
las variables y tiene sentido hablar de la contribución de cada una (`plot_loadings` con
`kind="loadings"`, `"contribution"` en % o `"correlation"`; `plot_variables`; `biplot`). En los métodos
no lineales las dimensiones no son combinaciones de las variables, así que esas funciones dan un
error explicativo; para interpretarlos se usa `plot_variable_map`, que colorea la proyección con cada
variable.

**Escalado multidimensional.** `cmds` (clásico), `mds` (métrico, SMACOF) y `nmds` (no métrico)
trabajan con disimilaridades: `distance="euclidean"`, `"manhattan"`, `"cosine"`... o
`"precomputed"` si `X` ya es la matriz. El ajuste se mide con el **Stress-1 de Kruskal** (0.20 pobre,
0.10 aceptable, 0.05 bueno, 0.025 excelente), **RSQ** y, en el clásico, **GOF**. Gráficos:
`plot_stress` (stress según el nº de dimensiones, a partir de `stress_table`), `plot_shepard`
(diagrama de Shepard) y `plot_point_stress` (stress de cada individuo).

## Ejemplo

```python
from ml4legos import (dimred, plot_variance, choose_n_components, biplot, plot_scores,
                      plot_variable_map, plot_projections, plot_shepard, plot_stress, stress_table)

proj = dimred(X_train, "pca")            # X numérica y sin perdidos (por ejemplo, de preproces_df)
plot_variance(proj)                        # varianza explicada, acumulada y sedimentación
k = choose_n_components(proj, 80)          # nº de componentes para el 80 %
biplot(proj, y=y_train)                    # individuos y variables

tsne = dimred(X_train, "tsne", seed=42)
plot_scores(tsne, y=y_train)
plot_variable_map(tsne, X_train)           # sin cargas: proyección coloreada por cada variable

nmds = dimred(X_train, "nmds", seed=42)    # MDS no métrico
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

## Escalado multidimensional

::: ml4legos.mds.stress_table

::: ml4legos.mds.plot_stress

::: ml4legos.mds.plot_shepard

::: ml4legos.mds.plot_point_stress

::: ml4legos.mds.dissimilarities

::: ml4legos.mds.kruskal_label
