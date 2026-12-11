# K-medias: número de grupos, silueta y validación

Módulo `ml4legos.kmeans`. Tres funciones para trabajar con `KMeans` de scikit-learn:

- `Kmeans_selected_k`: elegir el número de grupos $k$ con cuatro criterios (codo de la inercia, silueta,
  Calinski-Harabasz y Davies-Bouldin), con un gráfico por criterio y un informe con el óptimo de cada uno.
- `silhouette_plot`: diagrama de silueta de una solución.
- `validate_clusters`: informe de validación de una solución frente a una clasificación conocida (tabla de
  confusión, Accuracy, ARI y NMI) y descripción de los grupos con las predictoras (medias, desviaciones
  típicas, intervalos de confianza y un radar por grupo). Sirve para cualquier método de clustering, no solo K-medias.

Para el cluster jerárquico, ver [Cluster jerárquico](jerarquico.md): `Hclust_selected_k` usa los mismos
criterios y `silhouette_plot(..., method="hierarchical")` la misma silueta.

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from ml4legos import Kmeans_selected_k, silhouette_plot, validate_clusters

X, y = df.drop(columns="class"), df["class"]

sel = Kmeans_selected_k(X, k_values=range(2, 11))   # tipifica X por defecto (scale=True)
sel.table                                           # inercia, silueta, CH y DB para cada k
sel.best                                            # k óptimo de cada criterio
sel.k                                               # k propuesto (el más votado)

sil = silhouette_plot(X, k=4)                       # o labels= con una solución ya obtenida
sil.table                                           # silueta media, mínima y negativas por grupo

grupos = KMeans(n_clusters=4, n_init="auto", random_state=42).fit_predict(StandardScaler().fit_transform(X))
val = validate_clusters(y, grupos, X)               # X en su escala original, para describir los grupos
val.metrics                                         # Accuracy, ARI y NMI
val.confusion                                       # clase real × clase asignada a través del grupo
val.summary                                         # media y SD de cada predictora por grupo
val.ci                                              # intervalo de confianza de la media (95 %)
val.plot_radar()                                    # un radar por grupo: media e intervalo de confianza
```

`kmeans_selected_k` es el mismo `Kmeans_selected_k` con el nombre en minúsculas.

## Fundamento teórico

### Elección del número de grupos

$k$ es un parámetro que hay que fijar. No hay una regla infalible, pero sí varios criterios
complementarios:

* **Método del codo (inercia).** La inercia (suma de cuadrados dentro de los grupos) **siempre decrece**
  al aumentar $k$ (con $k = n$ vale 0). Se busca el **codo**: el $k$ a partir del cual añadir grupos ya
  no reduce mucho la inercia. Geométricamente, es donde se deja de "partir grupos reales" y se empieza a
  "trocear grupos buenos". La función lo localiza como el punto de la curva más alejado de la recta que
  une el primer y el último $k$ evaluados, con los dos ejes normalizados a $[0, 1]$ (método *kneedle*):
  el resultado depende de la secuencia de $k$ que se evalúa.
* **Coeficiente de silueta** (Rousseeuw). Para cada punto compara su **cohesión** $a(i)$ (distancia media
  a su propio grupo) con su **separación** $b(i)$ (distancia media al grupo vecino más cercano):
  $$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))} \in [-1, 1].$$
  Cercano a **1** = bien agrupado; cercano a 0 = en la frontera; negativo = probablemente mal asignado.
  Se elige el $k$ que **maximiza** la silueta media.
* **Calinski-Harabasz** (mayor = mejor): razón entre la dispersión **entre** grupos y **dentro** de los
  grupos, corregida por el número de grupos.
* **Davies-Bouldin** (menor = mejor): similitud media de cada grupo con su grupo más parecido (cociente
  entre la suma de sus dispersiones y la distancia entre sus centros).

El informe da el óptimo de cada criterio y propone el $k$ más votado (en caso de empate, el de mayor
silueta). Si los criterios no coinciden, la estructura de grupos de los datos es débil: conviene mirar
la silueta de las soluciones candidatas y lo que significan los grupos.

K-medias usa distancias euclídeas, así que una predictora con mucha varianza dominaría el resultado: por
defecto (`scale=True`) las predictoras se **tipifican** antes de agrupar.

### Diagrama de silueta

Muestra la silueta de cada observación, ordenada dentro de su grupo. Una buena solución tiene bloques
**anchos** (la mayoría por encima de la silueta media) y de tamaños parecidos; los grupos con muchas
siluetas bajas o negativas (en naranja) están mal separados de su vecino.

### Validación frente a una clasificación conocida

Cuando los datos tienen una variable objetivo categórica, se puede comprobar si los grupos la
recuperan. Los **números de los grupos son arbitrarios**: el grupo 0 de K-medias no tiene por qué
corresponder a la clase 0. Antes de comparar, cada grupo se **empareja** con una clase:

* `matching="hungarian"` (por defecto): emparejamiento **uno a uno** que maximiza el número de aciertos
  (algoritmo húngaro sobre la tabla de contingencia). Si hay más grupos que clases, los grupos sobrantes
  toman su clase mayoritaria.
* `matching="majority"`: cada grupo toma su clase mayoritaria; varios grupos pueden acabar en la misma
  clase (y alguna clase en ninguno), lo que da una Accuracy algo optimista.

Métricas:

* **Accuracy**: proporción de observaciones cuyo grupo corresponde a su clase, con el emparejamiento.
* **ARI** (índice de Rand ajustado): proporción de pares de observaciones en los que las dos
  clasificaciones coinciden (juntos o separados), corregida por azar: 0 = como el azar, 1 = coincidencia
  perfecta.
* **NMI** (información mutua normalizada): información que comparten las dos clasificaciones, de 0
  (independientes) a 1 (idénticas).

ARI y NMI **no dependen** de los números de los grupos, así que no necesitan el emparejamiento.

Con las predictoras (`X`, en su escala original) el informe describe los grupos: media, desviación
típica e intervalo de confianza de la media (t de Student, nivel `confidence`) de cada predictora por
grupo, y una **rejilla de radares**, uno por grupo, con la media (línea) y su intervalo de confianza
(banda sombreada). En los radares cada eje es el **percentil**, dentro de toda la muestra, de la media
del grupo y de los extremos del intervalo, para que todas las predictoras compartan la escala 0-100. Un
intervalo ancho indica un grupo pequeño o heterogéneo en esa predictora.

## Referencia

::: ml4legos.kmeans.Kmeans_selected_k

::: ml4legos.kmeans.KSelectionResult

::: ml4legos.kmeans.silhouette_plot

::: ml4legos.kmeans.SilhouetteResult

::: ml4legos.kmeans.validate_clusters

::: ml4legos.kmeans.ClusterValidation
