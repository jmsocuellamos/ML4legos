# Entrenar y combinar modelos

Módulo `ml4legos.training`. Sirve para clasificación binaria, multiclase y regresión, con los mismos
pesos de clase, métricas y preprocesado que `compare_models` y `cv_models`.

## Entrenar el modelo elegido: `model_train`

Entrena el modelo que indica el usuario con la muestra de entrenamiento. El modelo puede ser un
identificador del catálogo (`list_binary_models()`, `list_regression_models()`) o cualquier estimador de
scikit-learn sin entrenar, con los hiperparámetros que se quieran.

```python
from ml4legos import model_train

r = preproces_df(train, test, "stroke")
X, y = train.drop(columns="stroke"), train["stroke"]

modelo = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42)
modelo.metrics          # métricas sobre la muestra de entrenamiento
modelo.get_params()     # hiperparámetros (para ajustarlos después)
modelo.unfitted()       # pipeline sin entrenar con la misma configuración
modelo.predict(X_nuevo) # etiquetas originales (o valores, en regresión)
modelo.predict_proba(X_nuevo)

from sklearn.ensemble import RandomForestClassifier
propio = model_train(X, y, RandomForestClassifier(n_estimators=500), preprocessor=r.pipeline)
```

Con `preprocessor=` el preprocesado queda dentro del modelo, que recibe directamente datos sin
preprocesar; es lo recomendable para predecir y para la validación cruzada.

## Combinar modelos: `model_ensemble`

Combina dos o más modelos (resultados de `model_train` o identificadores del catálogo) con los métodos
de scikit-learn y entrena la combinación con la muestra de entrenamiento:

| Método | scikit-learn | Cómo combina |
|---|---|---|
| `"voting"` | `VotingClassifier`, `VotingRegressor` | Clasificación: media de las probabilidades (`voting="soft"`, por defecto si todos las calculan) o clase más votada (`"hard"`). Regresión: media de las predicciones. `weights=` da más peso a unos modelos. |
| `"stacking"` | `StackingClassifier`, `StackingRegressor` | Un modelo final aprende a combinar las predicciones de los modelos, obtenidas por validación cruzada (`folds=5`). Por defecto, regresión logística (con los pesos de clase en binaria) o `RidgeCV` en regresión. |

```python
m1 = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42, show=False)
m2 = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42, show=False)

voto = model_ensemble([m1, m2, "ada"], X, y, preprocessor=r.pipeline, seed=42)
apilado = model_ensemble([m1, m2], X, y, method="stacking", seed=42)
voto.metrics            # una fila por modelo y la última con la combinación

cv_models(X, y, models=[m1, m2, voto, apilado], seed=42)   # comparación por validación cruzada
```

La tabla de `model_ensemble` da todas las métricas sobre la muestra de entrenamiento de cada modelo y
de la combinación. Para saber si la combinación mejora a los modelos con datos no vistos, se pasan
todos a `cv_models`, que admite modelos entrenados y combinaciones junto a identificadores del catálogo.

Los modelos que reciben los pesos de clase como `sample_weight` (AdaBoost, Gradient Boosting, XGBoost,
CatBoost) los conservan dentro de la combinación.

::: ml4legos.training.model_train

::: ml4legos.training.model_ensemble

::: ml4legos.training.TrainedModel
