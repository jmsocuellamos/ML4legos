# Regresión

Entrenamiento y comparación de modelos de regresión con las **mismas funciones** que en clasificación,
`compare_models` y `cv_models`. Detectan que el problema es de regresión cuando la respuesta es
numérica con más de 20 valores distintos (se puede forzar con `task="regression"`). Catálogos en el
módulo `ml4legos.regression`.

1. **`compare_models`**: entrena todos los modelos (o una lista) con sus hiperparámetros por defecto con
   **toda la muestra de entrenamiento**, sin pliegues. Tabla con los modelos en las filas y las métricas en
   las columnas, ordenada por **R2** (o la métrica elegida). Son medidas de ajuste sobre la misma muestra.
2. **`cv_models`**: validación cruzada (10 pliegues por defecto, `KFold` con barajado) de **una sola
   métrica** (R2 por defecto), con el preprocesado ajustado dentro de cada pliegue. Media, desviación
   típica, intervalo de confianza y gráfico ordenado.

```python
from ml4legos import compare_models, cv_models, list_regression_models, list_regression_metrics

list_regression_models()
list_regression_metrics()

r = preproces_df(train, test, "median_house_value")
comp = compare_models(r.X_train, r.y_train)                        # todos, ordenados por R2
cv = cv_models(train.drop(columns="median_house_value"), train["median_house_value"],
               preprocessor=r.pipeline, metric="RMSE", models=["lr", "rf", "hgb"])
```

En regresión no hay pesos de clase ni `pos_label`.

## Modelos

| ID | Modelo | Familia |
|---|---|---|
| `lr` | Regresión lineal (mínimos cuadrados) | Lineal |
| `ridge`, `lasso`, `enet` | Ridge, Lasso, Elastic-Net | Lineal penalizada |
| `lars`, `llars` | Least Angle Regression y su versión Lasso | Lineal penalizada |
| `omp` | Orthogonal Matching Pursuit | Lineal penalizada |
| `br`, `ard` | Bayesian Ridge, Automatic Relevance Determination | Lineal bayesiana |
| `huber`, `ransac`, `theilsen`, `quantile` | Huber, RANSAC, Theil-Sen, regresión cuantil (mediana) | Lineal robusta |
| `poisson`, `gamma` | Modelos lineales generalizados Poisson y Gamma (solo con y ≥ 0 / y > 0) | GLM |
| `knn` | K vecinos | Vecinos |
| `svr_linear`, `svr_rbf` | SVR lineal y con kernel RBF | SVM |
| `dt` | Árbol de decisión | Árbol |
| `rf`, `et` | Random Forest, Extra Trees | Bagging |
| `ada`, `gbr`, `hgb` | AdaBoost, Gradient Boosting, Histogram Gradient Boosting | Boosting |
| `xgboost`, `lightgbm`, `catboost` | XGBoost, LightGBM, CatBoost (extra `boosting`) | Boosting |

Todos usan los hiperparámetros por defecto de scikit-learn. Algunos dependen mucho de la **escala de
la respuesta**: SVR (`epsilon=0.1`, `C=1`) y la regresión cuantil (penalización `alpha=1`) están
pensados para respuestas de escala próxima a 1 y funcionan mal con valores grandes (por ejemplo,
precios en dólares) si no se ajustan sus hiperparámetros.

## Métricas

| Métrica | Qué mide | Mejor |
|---|---|---|
| MAE | Error absoluto medio | menor |
| MSE | Error cuadrático medio | menor |
| RMSE | Raíz del MSE, en las unidades de la respuesta | menor |
| RMSLE | RMSE de $\log(1+y)$: error relativo; NaN si hay valores negativos | menor |
| MAPE | Error absoluto medio relativo a $y$ (0.1 = 10 %) | menor |
| MedAE | Mediana del error absoluto (robusta a errores grandes) | menor |
| Max Error | Mayor error absoluto | menor |
| R2 | Coeficiente de determinación (1 = perfecto; puede ser negativo) | mayor |
| Explained Variance | Proporción de varianza explicada | mayor |

Se pueden pedir también con los nombres de scikit-learn (`"neg_root_mean_squared_error"`, `"r2"`...).
Con `register_regression_metric` y `register_regression_model` se añaden métricas y modelos propios.

::: ml4legos.regression.list_regression_models

::: ml4legos.regression.list_regression_metrics

::: ml4legos.regression.register_regression_model

::: ml4legos.regression.register_regression_metric
