# Cluster jerárquico: dendrograma y número de grupos

Módulo `ml4legos.hierarchical`. Funciones para el análisis cluster jerárquico aglomerativo con
`AgglomerativeClustering` de scikit-learn:

- `plot_dendrogram`: dendrograma del árbol de fusiones;
- `Hclust_selected_k`: elección del número de grupos con los mismos cuatro criterios que
  [`Kmeans_selected_k`](kmedias.md) (codo de la suma de cuadrados dentro de los grupos, silueta,
  Calinski-Harabasz y Davies-Bouldin).

Una vez elegido el número de grupos, el resto del análisis es el mismo que en K-medias:
`silhouette_plot` (con `method="hierarchical"` o con las etiquetas, `labels=`) y `validate_clusters`.

```python
from ml4legos import Hclust_selected_k, plot_dendrogram, silhouette_plot, validate_clusters

hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")  # tipifica X por defecto
hk.table, hk.best, hk.k                     # criterios, óptimo de cada uno y k propuesto
den = plot_dendrogram(hk.models[4], X)      # dendrograma con el corte en 4 grupos
sil = silhouette_plot(X, k=4, method="hierarchical", linkage="ward")
val = validate_clusters(y, hk.labels[4], X) # si se conoce la clase
```

Los enlaces disponibles son `ward` (une los grupos que menos aumentan la suma de cuadrados dentro de los
grupos; solo con distancia euclídea), `complete` (distancia máxima entre observaciones de los dos grupos),
`average` (distancia media) y `single` (distancia mínima; tiende a encadenar grupos). Con `metric=` se elige la
distancia (`"manhattan"`, `"cosine"`...), que también usa la silueta.

## Del modelo de scikit-learn al dendrograma

`AgglomerativeClustering` no dibuja el dendrograma; lo dibuja scipy. El puente es el atributo `children_`,
una matriz $(n-1) \times 2$ cuya fila $i$ son los dos nodos fusionados en el paso $i$: un índice menor que
$n$ es una observación original y uno mayor o igual que $n$ es un grupo ya formado (el del paso
$\text{índice} - n$). Con `children_`, las alturas `distances_` (de ahí `compute_distances=True`) y el número
de observaciones que hay debajo de cada fusión se reconstruye la **matriz de enlace** que espera scipy,
`[hijo1, hijo2, distancia, nº de observaciones]`. Es lo que hace `linkage_matrix`; con enlace de Ward da las
mismas alturas que `scipy.cluster.hierarchy.linkage`.

`plot_dendrogram` se adapta a cada situación:

| Situación | Qué hace |
|---|---|
| Modelo ajustado con `distance_threshold=0, n_clusters=None` o con `compute_distances=True` | Usa su árbol directamente |
| Modelo ajustado con `n_clusters` y sin distancias (árbol incompleto) | Con `X`, reajusta una copia con `compute_distances=True` y `compute_full_tree=True` (mismos grupos); sin `X`, error explicativo |
| Modelo sin ajustar | Lo ajusta con `X` |
| `Pipeline` (por ejemplo, `StandardScaler` + `AgglomerativeClustering`) | Usa el último paso; si reajusta, `X` pasa antes por el preprocesado |
| Matriz de enlace de scipy | La usa directamente |
| Pocas observaciones (hasta `max_leaves=50`) | Árbol completo, con el índice del DataFrame como etiqueta de las hojas |
| Muchas observaciones | Trunca el árbol (`truncate_mode="lastp"`, `p=30`): cada hoja es una rama colapsada con su número de observaciones entre paréntesis, y las fusiones contraídas se marcan con pequeñas marcas |
| Corte con `n_clusters` o `height` (o el del modelo) | Línea de corte, ramas de cada grupo en un tono de azul (por encima del corte, en gris) y grupos devueltos en `labels`, numerados de izquierda a derecha |

## Truncado

Con muchas observaciones el árbol completo es un «peine» ilegible. Lo que interesa para elegir grupos son
las **últimas fusiones**, la parte superior del árbol:

- `truncate="lastp"` con `p`: muestra solo los $p$ nodos superiores, es decir, $p$ hojas y las $p-1$ últimas
  fusiones; cada hoja es una rama entera con su número de observaciones entre paréntesis;
- `truncate="level"` con `p`: muestra como mucho $p$ niveles por debajo de la raíz;
- `truncate=None`: árbol completo (sin etiquetas si hay más de 200 observaciones).

Cualquier otro argumento de `scipy.cluster.hierarchy.dendrogram` (`orientation`, `color_threshold`,
`leaf_rotation`, `leaf_font_size`, `ax`...) se puede pasar a `plot_dendrogram` o a `DendrogramResult.plot`.

## Elegir el número de grupos

La salida incluye las alturas de las últimas fusiones, indexadas por el número de grupos $k$ que hay antes
de cada una, con el **salto** respecto a la fusión anterior (diferencia `Jump` y cociente `Ratio`). Si al
pasar de $k$ a $k-1$ grupos la altura se dispara, se están uniendo grupos lejanos, y $k$ es un buen
candidato. Se propone el $k$ entre 2 y 10 con el mayor salto **relativo** (`Ratio`): la diferencia favorece
siempre a los $k$ pequeños, porque las alturas crecen al subir por el árbol.

```python
from sklearn.cluster import AgglomerativeClustering
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ml4legos import plot_dendrogram

modelo = make_pipeline(StandardScaler(), AgglomerativeClustering(n_clusters=4, linkage="ward")).fit(X)
den = plot_dendrogram(modelo, X)          # reajusta con distancias; corte en los 4 grupos del modelo
den.merges                                # alturas de las últimas fusiones
den.labels, den.sizes                     # grupos del corte
den.plot(truncate="level", p=4)           # otro truncado
den.plot(orientation="right", p=20)       # horizontal

# varios dendrogramas en una figura
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
plot_dendrogram(modelo, X, truncate="lastp", p=12, ax=ax[0], show=False)
plot_dendrogram(modelo, X, truncate="level", p=3, ax=ax[1], show=False)
```

::: ml4legos.hierarchical.Hclust_selected_k

::: ml4legos.hierarchical.plot_dendrogram

::: ml4legos.hierarchical.DendrogramResult

::: ml4legos.hierarchical.linkage_matrix
