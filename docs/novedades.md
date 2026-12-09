# Novedades

Registro de las funciones que se van incorporando a la librería, de la más reciente a la más antigua.

## 2026-12-09

- **Nueva** [`compare_binary_models`](referencia/binaria.md): entrena con validación cruzada
  estratificada (5 pliegues por defecto) 20 modelos de clasificación binaria con sus hiperparámetros por
  defecto y pesos de clase 1 / (n mayoritaria / n minoritaria). Tabla con 16 métricas a elegir, ordenada
  por la métrica indicada (Recall por defecto), y gráfico ordenado con intervalos de confianza. Nuevas
  `list_binary_models`, `list_binary_metrics`, `binary_class_weights`, `register_binary_model` y
  `register_binary_metric`. El extra `boosting` incluye ahora CatBoost.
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
