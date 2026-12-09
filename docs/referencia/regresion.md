# Regresión

Entrenamiento y comparación de modelos de regresión con las **mismas funciones** que en clasificación,
`compare_models` y `cv_models`. Detectan que el problema es de regresión cuando la respuesta es
numérica con más de 20 valores distintos (se puede forzar con `task="regression"`). Catálogos en el
módulo `ml4legos.regression`.

1. **`compare_models`**: entrena todos los modelos (o una lista) con sus hiperparámetros por defecto con
   **toda la muestra de entrenamiento**, sin pliegues. Tabla con los modelos en las filas y las métricas en
   las columnas, ordenada por **SMAPE** (o la métrica elegida). Son medidas de ajuste sobre la misma muestra.
2. **`cv_models`**: validación cruzada (10 pliegues por defecto, `KFold` con barajado) de **una sola
   métrica** (SMAPE por defecto), con el preprocesado ajustado dentro de cada pliegue. Media, desviación
   típica, intervalo de confianza y gráfico ordenado.

```python
from ml4legos import compare_models, cv_models, list_regression_models, list_regression_metrics

list_regression_models()
list_regression_metrics()

r = preproces_df(train, test, "median_house_value")
comp = compare_models(r.X_train, r.y_train)                        # todos, ordenados por SMAPE
cv = cv_models(train.drop(columns="median_house_value"), train["median_house_value"],
               preprocessor=r.pipeline, metric="RMSE", models=["lr", "rf", "hgb"])
```

En regresión no hay pesos de clase ni `pos_label`.

## Modelos

| ID | Modelo | Familia |
|---|---|---|
| `lr` | Regresión lineal (mínimos cuadrados) | Lineal |
| `ridge`, `lasso`, `enet` | Ridge, Lasso, Elastic-Net | Lineal penalizada |
| `ransac` | RANSAC | Lineal robusta |
| `knn` | K vecinos | Vecinos |
| `svr_linear`, `svr_rbf` | SVR lineal y con kernel RBF | SVM |
| `dt` | Árbol de decisión | Árbol |
| `rf`, `et` | Random Forest, Extra Trees | Bagging |
| `ada`, `gbr`, `hgb` | AdaBoost, Gradient Boosting, Histogram Gradient Boosting | Boosting |
| `xgboost`, `lightgbm`, `catboost` | XGBoost, LightGBM, CatBoost (extra `boosting`) | Boosting |

Todos usan los hiperparámetros por defecto de scikit-learn. La SVR (`epsilon=0.1`, `C=1`) está pensada
para respuestas de escala próxima a 1 y funciona mal con valores grandes (por ejemplo, precios en
dólares) si no se ajustan sus hiperparámetros.

## Métricas

| Métrica | Qué mide | Mejor |
|---|---|---|
| MAE | Error absoluto medio | menor |
| MSE | Error cuadrático medio | menor |
| RMSE | Raíz del MSE, en las unidades de la respuesta | menor |
| MAPE | Error absoluto medio relativo a $y$ (0.1 = 10 %) | menor |
| SMAPE | Error porcentual absoluto simétrico (por defecto) | menor |
| R2 | Coeficiente de determinación (1 = perfecto; puede ser negativo) | mayor |
| Adjusted R2 | R2 corregido por el número de predictoras | mayor |

**SMAPE** (*symmetric mean absolute percentage error*) compara el error con la media de los valores
real y predicho, de modo que trata igual las predicciones por exceso y por defecto y no se dispara
cuando $y$ está cerca de 0, como le pasa al MAPE:

$$\text{SMAPE} = \frac{1}{n}\sum_{i=1}^{n}\frac{2\,|y_i-\hat y_i|}{|y_i|+|\hat y_i|}$$

Va de 0 (perfecto) a 2; 0.1 equivale a un error del 10 %. Si $y_i = \hat y_i = 0$ el término vale 0.

**R2 ajustado** penaliza el número de predictoras $p$ que usa el modelo (las columnas tras el
preprocesado, por ejemplo tras el one-hot):

$$R^2_{\text{adj}} = 1 - (1-R^2)\,\frac{n-1}{n-p-1}$$

Se pueden pedir también con los nombres de scikit-learn (`"neg_root_mean_squared_error"`, `"r2"`...).
Con `register_regression_metric` y `register_regression_model` se añaden métricas y modelos propios.

::: ml4legos.regression.list_regression_models

::: ml4legos.regression.list_regression_metrics

::: ml4legos.regression.register_regression_model

::: ml4legos.regression.register_regression_metric
