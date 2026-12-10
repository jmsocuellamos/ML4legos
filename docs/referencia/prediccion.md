# Predecir y evaluar

Módulo `ml4legos.prediction`. Sirve para el modelo básico (`model_train`), el optimizado
(`optimize_model` o `model_train(..., params=...)`) y las combinaciones (`model_ensemble`).

## Predecir: `predict_model`

```python
from ml4legos import predict_model

X_te, y_te = test.drop(columns="stroke"), test["stroke"]

pred = predict_model(modelo, X_te, y_te)   # muestra de test
pred.metrics                               # Train, Test y diferencia (Test - Train)
pred.predictions                           # Observed, Prediction y Prob <clase>

predict_model(modelo, X_te.iloc[0].to_dict())        # perfil de una observación nueva
predict_model(opt, X_te, y_te)                       # resultado de optimize_model
predict_model(modelo, X_te, y_te, threshold=0.6,     # binaria: otro umbral
              X_train=X_tr, y_train=y_tr)
```

Los datos nuevos llevan las mismas columnas que en el entrenamiento, sin preprocesar si el modelo lleva
su preprocesado (`preprocessor=` en `model_train`). Sin `y` solo se dan las predicciones.

## Evaluar: `evaluate_predict`

```python
ev = evaluate_predict(modelo, X_tr, y_tr, X_te, y_te, n_jobs=-1)
ev.metrics            # métricas en entrenamiento y test
ev.confusion          # matriz de confusión en % de cada clase real (train y test)
ev.report             # informe de clasificación (train y test)
ev.learning_curve     # curva de aprendizaje
ev.threshold_summary  # umbrales destacados (binaria)
ev.plot_confusion(); ev.plot_roc(); ev.plot_learning_curve(); ev.plot_thresholds()
```

| Salida | Binaria | Multiclase | Regresión |
|---|---|---|---|
| Comparación de métricas train/test | sí | sí | sí |
| Matriz de confusión en % (tonos azules), train y test | sí | sí | |
| Informe de clasificación train/test | sí | sí | |
| Curva ROC (train y test) | sí | | |
| Curva de aprendizaje train-test | sí | sí | |
| Curva sensibilidad-especificidad según el umbral | sí | | |

La curva de aprendizaje entrena el modelo con el 10 %, 25 %, 50 %, 75 % y 100 % de la muestra de
entrenamiento (`train_sizes=`), con `repeats=3` submuestras al azar de cada tamaño (semilla 42), y
calcula la métrica (`learning_metric=`, por defecto la de `cv_models`) en la submuestra y en test.

## Fundamento teórico de la evaluación

**Entrenamiento frente a test.** Las métricas de entrenamiento miden cómo se ajusta el modelo a los datos que ha visto, y las de test, cómo **generaliza** a datos nuevos. La diferencia Test - Train estima el sobreajuste: si el modelo acierta mucho más en entrenamiento que en test, ha aprendido particularidades de la muestra que no se repiten. Si las dos son parecidas y bajas, el modelo es demasiado simple (subajuste). La muestra de test no ha intervenido en la selección ni en la optimización del modelo, así que da una estimación honesta de su rendimiento.

**Matriz de confusión.** Cruza la clase real (filas) con la predicha (columnas). Aquí se da en porcentaje de cada clase real: cada fila suma 100 %, la diagonal es el porcentaje de aciertos de cada clase (su recall) y fuera de la diagonal se ve con qué clase se confunde cada una.

**Informe de clasificación.** Para cada clase $k$, con $TP_k$ los casos de la clase $k$ bien clasificados, $FP_k$ los de otras clases asignados a $k$ y $FN_k$ los de la clase $k$ asignados a otra:

$$
\text{precision}_k = \frac{TP_k}{TP_k + FP_k}, \qquad \text{recall}_k = \frac{TP_k}{TP_k + FN_k}, \qquad F_1 = \frac{2\,\text{precision}_k\,\text{recall}_k}{\text{precision}_k + \text{recall}_k}.
$$

`support` es el número de casos de la clase. `macro avg` promedia las clases con el mismo peso y `weighted avg` las pondera por su `support`. En binaria, el recall de la clase positiva es la **sensibilidad** y el de la negativa, la **especificidad**.

**Curva ROC** (solo binaria). El modelo da a cada caso una probabilidad (o puntuación) $\hat p$ de ser positivo, y se predice positivo si $\hat p \ge t$. Al mover el umbral $t$ de 1 a 0, la curva ROC representa la tasa de verdaderos positivos (sensibilidad) frente a la de falsos positivos (1 - especificidad). El área bajo la curva (AUC) es la probabilidad de que un positivo al azar reciba una puntuación mayor que un negativo al azar: 0.5 es un clasificador aleatorio y 1, uno perfecto. No depende del umbral elegido.

**Curva de aprendizaje.** Se entrena el modelo con submuestras crecientes de la muestra de entrenamiento (10 %, 25 %, 50 %, 75 % y 100 %, varias repeticiones al azar con semilla fija) y se calcula la métrica en esa submuestra y en test. Si las dos curvas convergen a un valor alto, el modelo está bien. Si queda una separación grande, hay sobreajuste y más datos (o un modelo más regularizado) ayudarían. Si convergen a un valor bajo, el modelo es demasiado simple y más datos no lo arreglan.

**Umbral de clasificación** (solo binaria). Por defecto se predice la clase positiva si $\hat p \ge 0.5$, pero el umbral se puede cambiar: al subirlo baja la sensibilidad y sube la especificidad, y al bajarlo, al revés. La curva sensibilidad-especificidad ayuda a elegirlo. Se destacan el umbral en que **sensibilidad = especificidad** y el que maximiza el **índice de Youden**, $J(t) = \text{sensibilidad}(t) + \text{especificidad}(t) - 1$, que es el punto de la curva ROC más alejado de la diagonal. El umbral debe elegirse según el coste de cada error (en el ictus, no detectar un caso es más grave que una falsa alarma) y, en rigor, con datos distintos de los de test. Aquí se calcula en test con fines ilustrativos.

::: ml4legos.prediction.predict_model

::: ml4legos.prediction.PredictionResult

::: ml4legos.prediction.evaluate_predict

::: ml4legos.prediction.EvaluationReport
