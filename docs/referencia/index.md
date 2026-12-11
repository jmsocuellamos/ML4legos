# Referencia de funciones

Todo lo que aparece aquí se importa directamente desde `ml4legos`, por ejemplo
`from ml4legos import split_sample, dea_df`.

| Función o clase | Para qué sirve | Página |
|---|---|---|
| `split_sample` | Dividir en entrenamiento, validación y test, con estratificación y semilla | [División de datos](datos.md) |
| `dea_df` | Análisis descriptivo del target, de los perdidos y de las relaciones con cada predictora | [Análisis descriptivo](eda.md) |
| `preproces_df` | Preprocesar train y test en una llamada (sin fuga): `X`/`y` separados y pipeline ajustado | [Preprocesado](preprocesado.md) |
| `make_preprocessor` | Preprocesado automático (imputación, escalado, one-hot) como `Pipeline` | [Preprocesado](preprocesado.md) |
| `build_preprocessor`, `infer_column_types` | Preprocesado con columnas indicadas a mano; detección de tipos | [Preprocesado](preprocesado.md) |
| `compare_models` | Clasificación (binaria o multiclase) y [regresión](regresion.md): entrenar todos los modelos (o una lista) con la muestra de entrenamiento y comparar sus métricas | [Clasificación](binaria.md) |
| `cv_models` | Clasificación (binaria o multiclase) y [regresión](regresion.md): validación cruzada de una métrica con preprocesado en cada pliegue; intervalos de confianza y gráfico | [Clasificación](binaria.md) |
| `list_binary_models`, `list_binary_metrics` | Modelos y métricas disponibles para clasificación binaria | [Clasificación](binaria.md) |
| `model_train`, `TrainedModel` | Entrenar el modelo elegido (catálogo o estimador propio) para predecir y ajustar hiperparámetros | [Entrenar y combinar](entrenamiento.md) |
| `model_ensemble` | Combinar modelos por votación o stacking (binaria, multiclase y regresión) con todas sus métricas | [Entrenar y combinar](entrenamiento.md) |
| `optimize_model`, `search_space`, `list_search_spaces` | Optimizar los hiperparámetros de un modelo entrenado por validación cruzada (aleatoria, por mitades o bayesiana) y compararlo con el de partida | [Optimizar hiperparámetros](optimizacion.md) |
| `prune_tree`, `PruningResult` | Poda por coste-complejidad (post-poda) de un árbol de decisión: secuencia de subárboles, validación cruzada y elección de alpha con el criterio óptimo y la regla 1-SE | [Optimizar hiperparámetros](optimizacion.md#poda-por-coste-complejidad-de-los-arboles-prune_tree) |
| `predict_model`, `PredictionResult` | Predecir la muestra de test o el perfil de una observación nueva y comparar las métricas de entrenamiento y test | [Predecir y evaluar](prediccion.md) |
| `evaluate_predict`, `EvaluationReport` | Evaluar en entrenamiento y test: métricas, informe de clasificación, curva ROC, curva de aprendizaje y umbral de clasificación | [Predecir y evaluar](prediccion.md) |
| `variable_selection`, `list_selection_models`, `SelectionResult` | Seleccionar predictoras por eliminación recursiva (RFE) con validación cruzada y comparar el modelo con todas y con las seleccionadas | [Selección de predictoras](seleccion.md) |
| `variable_importance`, `list_importance_models`, `ImportanceResult` | Importancia de cada predictora según el propio modelo (coeficientes o importancia de las variables), con gráfico ordenado | [Importancia y Shapley](importancia.md) |
| `shapley_values`, `list_shap_models`, `ShapResult` | Valores de Shapley (SHAP) de cada predictora en cada observación, para cualquier modelo | [Importancia y Shapley](importancia.md) |
| `predict_pattern`, `PatternResult` | Patrón de predicción: radar con el perfil mediano de los sujetos de test de cada grupo de predicción y barras con los factores | [Patrones de predicción](patrones.md) |
| `predict_subject`, `SubjectResult` | Radar del perfil de sujetos de test (al azar o elegidos) con su predicción y su grupo | [Patrones de predicción](patrones.md) |
| `list_regression_models`, `list_regression_metrics`, `register_regression_model`, `register_regression_metric` | Modelos y métricas de regresión para `compare_models` y `cv_models` | [Regresión](regresion.md) |
| `list_multiclass_metrics` | Métricas disponibles para clasificación multiclase | [Clasificación](binaria.md) |
| `class_weights`, `binary_class_weights`, `register_binary_model`, `register_binary_metric`, `register_multiclass_metric` | Pesos de clase; añadir modelos y métricas | [Clasificación](binaria.md) |
| `compare_task_models` | Comparar modelos de cualquier tarea supervisada por validación cruzada (lo usan `Classification` y `Regression`) | [Comparar modelos](comparar.md) |
| `Leaderboard` | Resultado de una comparación: tabla, mejor modelo, gráfico | [Comparar modelos](comparar.md) |
| `register_model`, `list_models` | Añadir modelos al catálogo y listarlos | [Modelos y métricas](catalogo.md) |
| `register_metric` | Añadir métricas propias | [Modelos y métricas](catalogo.md) |
| `Classification`, `Regression` | Flujo completo para problemas supervisados | [Flujos por tarea](flujos.md) |
| `Clustering`, `DimensionalityReduction`, `TimeSeries` | Flujos para el resto de tareas | [Flujos por tarea](flujos.md) |
| `compare_clusterings`, `choose_k`, `cluster_profile` | Clustering | [Clustering](clustering.md) |
| `Kmeans_selected_k`, `KSelectionResult` | K-medias: elegir el número de grupos con el codo, la silueta, Calinski-Harabasz y Davies-Bouldin | [K-medias](kmedias.md) |
| `silhouette_plot`, `SilhouetteResult` | Diagrama de silueta de una solución de clustering | [K-medias](kmedias.md) |
| `validate_clusters`, `ClusterValidation` | Validar una solución de clustering con la clase conocida (confusión, Accuracy, ARI, NMI) y describir los grupos (medias, intervalos de confianza y radar por grupo) | [K-medias](kmedias.md) |
| `plot_dendrogram`, `DendrogramResult` | Dendrograma de un cluster jerárquico (`AgglomerativeClustering`, Pipeline o matriz de scipy), con truncado, corte y alturas de las fusiones | [Cluster jerárquico](jerarquico.md) |
| `Hclust_selected_k` | Cluster jerárquico: elegir el número de grupos con los mismos criterios que K-medias | [Cluster jerárquico](jerarquico.md) |
| `linkage_matrix` | Matriz de enlace de scipy a partir de un `AgglomerativeClustering` | [Cluster jerárquico](jerarquico.md) |
| `dimred` | Ajustar PCA, Kernel PCA, análisis factorial, ICA, NMF, Isomap, t-SNE, UMAP, MDS... con una salida común | [Componentes principales y manifold](proyecciones.md) |
| `variance_table`, `plot_variance`, `choose_n_components` | Varianza explicada, gráfico de sedimentación y nº de componentes | [Componentes principales y manifold](proyecciones.md) |
| `plot_loadings`, `plot_variables`, `plot_scores`, `biplot` | Cargas, círculo de correlaciones, individuos y biplot | [Componentes principales y manifold](proyecciones.md) |
| `plot_projections`, `plot_variable_map` | Varios métodos lado a lado; proyección coloreada por cada variable | [Componentes principales y manifold](proyecciones.md) |
| `stress_table`, `plot_stress`, `plot_shepard`, `plot_point_stress` | Ajuste del escalado multidimensional (Stress-1, RSQ, GOF) | [Componentes principales y manifold](proyecciones.md) |
| `compare_embeddings`, `plot_embedding` | Reducción de dimensión y *manifold learning* | [Reducción de dimensión](reduccion.md) |
| `compare_forecasters`, `backtest`, predictores | Series temporales | [Series temporales](series.md) |
