# Novedades

Registro de las funciones que se van incorporando a la librería, de la más reciente a la más antigua.

## 2026-12-14 · versión 0.1.3

- **Todos los mensajes que muestra la librería pasan a inglés**: los resúmenes que imprimen
  `split_sample` y `preproces_df`, las descripciones de los catálogos (`list_models`, pesos de clase,
  `list_binary_metrics`, `list_multiclass_metrics`, `list_regression_metrics`, métodos de imputación,
  estandarización y codificación, reglas de poda y de selección, métodos de búsqueda y de combinación),
  los motivos por los que `dea_df` no analiza una predictora y los mensajes de error y avisos. Los gráficos
  y las tablas ya estaban en inglés. La documentación sigue en español.

## 2026-12-14 · versión 0.1.2

- [`dimred`](referencia/proyecciones.md): por defecto calcula el **máximo de componentes posible**,
  `min(n, p)` (n individuos, p variables), en PCA, Incremental PCA, Kernel PCA, Sparse PCA y análisis
  factorial (`min(n, p - 1)` en Truncated SVD). Antes pedía tantas como variables y fallaba con datos con
  más variables que individuos, como los de expresión génica.
- La **trustworthiness** de `dimred` y de `compare_embeddings` se calcula sobre una muestra aleatoria de
  5 000 individuos cuando hay más (nuevo parámetro `trust_samples` en `dimred`; `None` usa todos). Compara
  todos los pares de individuos, y con 20 000 filas necesitaba unos 10 GB de memoria.

## 2026-12-13 · versión 0.1.1

- Primera versión archivada en Zenodo con DOI (la 0.1.0 ya estaba en PyPI y no se puede volver a subir).
- **Nueva** página [Cómo citar](citar.md), con el fichero `CITATION.cff` y los metadatos para archivar
  cada release en Zenodo con un DOI.

## 2026-12-11

- **Nueva** [`Hclust_selected_k`](referencia/jerarquico.md): elección del número de grupos del cluster
  jerárquico con los cuatro criterios de `Kmeans_selected_k`. `silhouette_plot` admite
  `method="hierarchical"` (con `linkage` y `metric`), y `validate_clusters` sirve igual para el jerárquico.

- **Nueva** [`plot_dendrogram`](referencia/jerarquico.md) (y `linkage_matrix`): dendrograma de un cluster
  jerárquico a partir de `AgglomerativeClustering` (ajustado o no, con o sin distancias, dentro de un
  Pipeline) o de una matriz de enlace de scipy; truncado automático con muchas observaciones, corte en k
  grupos o a una altura con las ramas de cada grupo coloreadas, y tabla de las alturas de las últimas
  fusiones con el k de mayor salto.

- **Nuevas** [`Kmeans_selected_k`, `silhouette_plot` y `validate_clusters`](referencia/kmedias.md): elección
  del número de grupos de K-medias con cuatro criterios e informe del óptimo de cada uno, diagrama de
  silueta, y validación de una solución de clustering frente a la clase conocida (emparejamiento de grupos
  y clases, matriz de confusión, Accuracy, ARI y NMI) con la descripción de los grupos (medias, SD,
  intervalos de confianza y una rejilla de radares, uno por grupo, con la media y su intervalo). Ejemplo en el
  apartado 12 del cuaderno de vehículos.

- **Nueva** [`prune_tree`](referencia/optimizacion.md#poda-por-coste-complejidad-de-los-arboles-prune_tree):
  poda por coste-complejidad (post-poda) de los árboles de decisión, en clasificación y regresión.
  Calcula la secuencia de alphas efectivos del árbol completo, valora cada subárbol por validación
  cruzada y elige alpha con el criterio óptimo y con la regla de un error estándar (1-SE); gráficos de la
  curva de CV (media ± SE), de la secuencia de poda y del árbol podado.

- **Nuevas** [`predict_pattern` y `predict_subject`](referencia/patrones.md): gráficos de radar para ver
  cómo son los sujetos a los que el modelo da cada predicción. `predict_pattern` dibuja un radar por grupo
  de predicción (tramos de probabilidad, clase predicha o cuartiles de la respuesta) con el percentil
  mediano de los sujetos de test y barras con los factores; `predict_subject`, un radar por sujeto de test
  con su predicción, su grupo y sus factores. Apartado 11 de los cuadernos.
- `predict_pattern` y `predict_subject` aceptan el modelo de `variable_selection` y muestran solo las
  predictoras seleccionadas; los cuadernos comparan los dos patrones (apartado 11.3).

## 2026-12-10

- **Nuevas** [`variable_importance` y `shapley_values`](referencia/importancia.md): importancia de las
  predictoras según el propio modelo y valores de Shapley con la librería `shap` (exactos en los modelos
  de árboles y por permutaciones en el resto, también en las combinaciones), con gráficos de importancia,
  de enjambre, de dependencia y de una observación. Nuevo extra `explain` (shap).
- **Nueva** [`variable_selection`](referencia/seleccion.md): selección de predictoras por eliminación
  recursiva (RFE) con validación cruzada, con un modelo simple u optimizado. Muestra la métrica al ir
  añadiendo las predictoras por orden de relevancia, compara el modelo con todas y con las seleccionadas y
  devuelve el modelo entrenado con las seleccionadas. `list_selection_models` indica qué modelos admiten
  el método. Incluye el [fundamento teórico](referencia/seleccion.md#fundamento-teorico-de-la-eliminacion-recursiva).
- `evaluate_predict` muestra los gráficos de la matriz de confusión en porcentaje de cada clase real
  (tonos azules), en entrenamiento y test, antes del informe de clasificación; los valores están en
  `confusion` y el gráfico en `plot_confusion()`.
- **Nuevas** [`predict_model` y `evaluate_predict`](referencia/prediccion.md): predicción de la muestra de
  test o de perfiles nuevos con comparación de métricas train/test, informe de clasificación, curva ROC,
  curva de aprendizaje y curva de sensibilidad y especificidad para elegir el umbral.
- `optimize_model` ya no dibuja gráficos: muestra las tablas de comparación, de hiperparámetros y de las
  mejores combinaciones. Nuevo `search_table()` (sustituye a `plot()` y `plot_search()`).
- `optimize_model` deja la búsqueda aleatoria, por mitades sucesivas y bayesiana; se quita la búsqueda en
  rejilla (`method="grid"`). Se amplían las listas de valores categóricos donde es posible (`p` de K
  vecinos, `max_features` de los bosques).
- Todas las funciones usan `seed=42` por defecto; `optimize_model` fija además la semilla del modelo.

## 2026-12-09

- **Nueva** [`optimize_model`](referencia/optimizacion.md): optimiza los hiperparámetros de un modelo
  entrenado por validación cruzada con búsqueda aleatoria, por mitades sucesivas o bayesiana
  (Optuna), y compara el modelo de partida con el optimizado. `model_train` admite `params=` para
  entrenar el modelo con los hiperparámetros encontrados. Nuevo extra `tuning` (Optuna).

- **Nuevas** [`model_train` y `model_ensemble`](referencia/entrenamiento.md): entrenar el modelo elegido
  (del catálogo o un estimador propio) y combinar modelos por votación o stacking, con las métricas de
  cada modelo y de la combinación. `cv_models` admite ahora modelos entrenados y combinaciones.
  Incluye el [fundamento teórico](referencia/entrenamiento.md#fundamento-teorico-de-la-combinacion-de-modelos) de la votación y el apilado.
- **Regresión** ([referencia](referencia/regresion.md)): `compare_models` y `cv_models` admiten respuestas
  numéricas continuas, con 17 modelos (`list_regression_models`) y 7 métricas (`list_regression_metrics`,
  con SMAPE y R2 ajustado); SMAPE por defecto. El cuaderno de viviendas incluye el paso 6.
- La salida de `compare_models` y `cv_models` empieza indicando la métrica usada.
- **Clasificación multiclase**: `compare_models` y `cv_models` admiten respuestas con más de dos clases,
  con métricas promediadas *macro* (`list_multiclass_metrics`), **sin pesos de clase** y con
  **Balanced Accuracy** como métrica por defecto en `compare_models` y `cv_models`;
  `register_multiclass_metric` para métricas propias. Nuevo cuaderno `ejemplo_vehiculos_multiclase`.
- **Clasificación binaria** ([referencia](referencia/binaria.md)), en dos funciones:
    - `compare_models`: entrena 19 modelos (o una lista) con sus hiperparámetros por defecto y toda la
      muestra de entrenamiento, sin pliegues, con pesos de clase 1 / (n mayoritaria / n minoritaria); tabla
      con 11 métricas ordenada por Recall (o la elegida).
    - `cv_models`: validación cruzada estratificada (10 pliegues por defecto) de una métrica con el
      preprocesado ajustado en cada pliegue; media, desviación típica, intervalo de confianza y gráfico.
    - Nuevas `list_binary_models`, `list_binary_metrics`, `binary_class_weights`,
      `register_binary_model` y `register_binary_metric`. El extra `boosting` incluye CatBoost.
    - **Cambio**: la antigua `compare_models(X, y, task)` pasa a llamarse `compare_task_models`.
- Los cuadernos 01, 02 y 03 se sustituyen por un **ejemplo completo por conjunto de datos**
  (`ejemplo_ictus_clasificacion` y `ejemplo_viviendas_regresion`) con todo el proceso: instalación,
  carga, análisis descriptivo, división y preprocesado.

## 2026-12-07

- **Escalado multidimensional**: `dimred` admite `cmds` (clásico), `mds` (métrico) y `nmds` (no
  métrico), con cualquier disimilaridad o una matriz precalculada; medidas Stress-1 de Kruskal, RSQ y
  GOF; nuevas `stress_table`, `plot_stress`, `plot_shepard` y `plot_point_stress`.
- **Cambio**: cargas, contribuciones (`kind="contribution"`, en %) y biplot solo en métodos lineales;
  en los no lineales, nueva `plot_variable_map`. `project` pasa a llamarse `dimred`.
- Corregido el aviso *X has feature names* al proyectar datos nuevos.

- **Nuevo módulo** [`projection`](referencia/proyecciones.md), adaptado de `cpl_lib.py`: `dimred`
  ajusta PCA y sus variantes (Incremental, Kernel, Sparse, Truncated SVD), análisis factorial, ICA, NMF
  y métodos manifold (Isomap, LLE, Spectral, MDS, t-SNE, UMAP) con una salida común; `variance_table`,
  `plot_variance`, `choose_n_components`, `plot_loadings`, `plot_variables` (círculo de
  correlaciones), `plot_scores`, `biplot` y `plot_projections` funcionan con todos ellos.
- **Nueva** [`preproces_df`](referencia/preprocesado.md): preprocesa entrenamiento y test en una sola
  llamada sin fuga de información y devuelve `X_train, X_test, y_train, y_test` y el pipeline ajustado.
  Opciones de imputación (mediana por defecto, media, moda, constante, KNN, iterativa), de
  estandarización (media 0 y DT 1 por defecto, min-max, max-abs, robusta, cuantiles, Yeo-Johnson,
  Box-Cox) y de codificación de factores (one-hot por defecto, ordinal, target). Adaptada de
  `preprocesar_datos`.
- **Cambio**: `make_preprocessor`, `build_preprocessor` y los flujos por tarea admiten las mismas
  opciones e imputan por defecto con la **mediana** (antes, la media). One-hot elimina por defecto la
  primera categoría, como en `preprocesar_datos`, y las booleanas se tratan como factores.

- **Nueva** [`dea_df`](referencia/eda.md): análisis descriptivo en tres apartados (target, valores
  perdidos y análisis relacional con cada predictora). El target va siempre en el eje y; en numérica
  frente a factor se usa el diagrama de cajas.
- **Nueva** [`split_sample`](referencia/datos.md): división en entrenamiento, validación y test con
  estratificación, semilla y salida como DataFrames o como `X`/`y`. Adaptada de `preprocesar.py`.
  `Classification` y `Regression` la usan por dentro.
- Documentación de ayuda (esta web).
- Cuadernos de Colab `01_instalacion_y_split_sample` y `02_analisis_descriptivo_dea_df`.

## Versión inicial (0.1.0)

- Flujos `Classification`, `Regression`, `Clustering`, `DimensionalityReduction` y `TimeSeries`.
- `make_preprocessor`, `compare_models` y catálogo ampliable de modelos y métricas.
- Clustering, reducción de dimensión (lineal y *manifold*) y series temporales.
