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

## La medida *trustworthiness*

La *trustworthiness* (fiabilidad; Venna y Kaski, 2001; `sklearn.manifold.trustworthiness`) mide
**cuánto se conservan los vecinos locales** al reducir la dimensión. Para cada individuo se toman sus
*k* vecinos más cercanos en la proyección (k = 5 por defecto, parámetro `n_neighbors` de `dimred`) y
se comprueba si también eran vecinos en los datos originales. Los "falsos vecinos" (cercanos en el
plano, lejanos en realidad) la hacen bajar, y más cuanto más lejos estaban:

$$
T(k) = 1 - \frac{2}{n k (2n - 3k - 1)} \sum_{i=1}^{n} \sum_{j \in U_i(k)} \big(r(i,j) - k\big)
$$

donde $U_i(k)$ son los puntos que están entre los *k* vecinos de *i* en la proyección pero no en el
espacio original, y $r(i,j)$ es el puesto de *j* entre los vecinos de *i* en el espacio original.

Como compara las distancias entre **todos los pares** de individuos, con muchos individuos necesita
mucha memoria (unos 10 GB con 20 000 filas). Por eso, si hay más de 5 000, `dimred` y
`compare_embeddings` la calculan sobre una **muestra aleatoria** de 5 000 individuos, que da un valor
muy parecido. El tamaño se cambia con el parámetro `trust_samples` de `dimred` (`None` usa todos).

| Valor | Lectura orientativa |
|---|---|
| 1 | ningún falso vecino: la estructura local se conserva por completo |
| > 0.95 | muy buena |
| ≈ 0.90 | buena |
| < 0.80 | la proyección junta puntos que estaban lejos |

Mide solo la estructura **local**: t-SNE suele puntuar alto aunque las distancias entre grupos de su
gráfico no signifiquen nada. Para la estructura global se usan la varianza explicada (PCA) o el stress
(MDS). En ML4legos se calcula siempre con las **dos primeras dimensiones** (las que se dibujan), por
eso aparece como `Trustworthiness (2D)` y sirve para comparar todos los métodos.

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
