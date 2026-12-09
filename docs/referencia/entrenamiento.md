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

## Fundamento teórico de la combinación de modelos

**Idea general.** Se parte de $M$ modelos base $f_1,\dots,f_M$ entrenados con la misma muestra y se construye un predictor conjunto a partir de sus predicciones. La combinación mejora cuando los modelos son buenos por separado y **se equivocan en observaciones distintas**: sus errores se compensan. En regresión, si los errores de los $M$ modelos tienen la misma varianza $\sigma^2$ y una correlación media $\rho$, la varianza del error de su media es

$$
\operatorname{Var}\Big(\frac{1}{M}\sum_{m=1}^{M} e_m\Big) = \rho\,\sigma^2 + \frac{1-\rho}{M}\,\sigma^2 .
$$

Si los modelos son muy parecidos ($\rho \approx 1$), combinarlos no reduce nada; cuanto más distintos ($\rho$ pequeño), más se reduce la varianza. La combinación reduce sobre todo la **varianza**, no el sesgo, y mezclar un modelo bueno con otros claramente peores puede empeorarlo. Por eso conviene combinar modelos de familias distintas (lineales, vecinos, árboles, *boosting*) con un rendimiento parecido.

### Votación (`method="voting"`)

Los modelos se combinan con **pesos fijados de antemano** $w_1,\dots,w_M$ (iguales si no se indica `weights=`). Cada modelo se entrena de forma independiente con toda la muestra de entrenamiento y no hay ninguna etapa de aprendizaje de la combinación.

- **Voto mayoritario** (`voting="hard"`): cada modelo vota por una clase y gana la clase con más votos ponderados,
  $\hat y(x) = \arg\max_k \sum_{m} w_m\, I\big(\hat y_m(x) = k\big)$.
  Los empates se resuelven a favor de la clase que va primero en orden. No da probabilidades, así que AUC, PR-AUC y Brier quedan sin calcular. La justificación clásica es el teorema del jurado de Condorcet: si $M$ clasificadores **independientes** aciertan cada uno con probabilidad $p > 0.5$, la probabilidad de que acierte la mayoría tiende a 1 al crecer $M$. En la práctica los modelos no son independientes y la mejora es mucho menor.
- **Voto suave** (`voting="soft"`, por defecto si todos los modelos dan probabilidades): se promedian las probabilidades estimadas de cada clase,
  $\hat p_k(x) = \sum_{m} w_m\, \hat p_{mk}(x) \big/ \sum_{m} w_m$, y se elige la clase con mayor probabilidad media. Aprovecha la seguridad de cada modelo (un 0.95 pesa más que un 0.55), pero exige que las probabilidades estén bien calibradas: un modelo con probabilidades extremas domina la media.
- **Regresión**: la predicción es la media ponderada $\hat y(x) = \sum_{m} w_m\, \hat y_m(x) \big/ \sum_{m} w_m$.

### Apilado o *stacking* (`method="stacking"`)

Propuesto por Wolpert (1992) y Breiman (1996). En lugar de fijar los pesos, **un segundo modelo, el metamodelo $g$, aprende a combinar** las predicciones de los modelos base. El entrenamiento tiene tres etapas:

1. **Predicciones fuera de pliegue.** La muestra se divide en $K$ pliegues (`folds=5`, estratificados en clasificación). Para cada pliegue, cada modelo base se entrena con los otros $K-1$ y predice el pliegue que ha quedado fuera. Así cada observación $i$ recibe una predicción $z_{im}$ de cada modelo $m$ hecha **sin haberla visto**.
2. **Entrenamiento del metamodelo.** Con esas predicciones se forma una nueva matriz de predictoras $Z$ y se entrena $g$ con $(Z, y)$. En clasificación se usan las probabilidades (en binaria, solo la de la clase positiva; en multiclase, una columna por clase y modelo); si un modelo no las da, su función de decisión o su predicción. Por defecto $g$ es una regresión logística (con los pesos de clase en binaria) en clasificación y `RidgeCV` (regresión ridge con penalización elegida por validación cruzada) en regresión. Sus coeficientes indican cuánto pesa cada modelo base.
3. **Modelo final.** Cada modelo base se vuelve a entrenar con toda la muestra. Para una observación nueva, $\hat y(x) = g\big(f_1(x), \dots, f_M(x)\big)$.

Las predicciones fuera de pliegue son la clave del método. Si $g$ se entrenase con las predicciones de los modelos sobre su propia muestra de entrenamiento, daría todo el peso al modelo más sobreajustado (el que acierta el 100 % en entrenamiento) y fallaría con datos nuevos. El metamodelo debe ser sencillo y regularizado, porque las predicciones de los modelos base suelen estar muy correlacionadas entre sí.

### Comparación

| | Votación | Apilado |
|---|---|---|
| Pesos de los modelos | Fijos (iguales o los de `weights=`) | Aprendidos por el metamodelo |
| Entrenamientos de cada modelo base | 1 | $K + 1$ (6 con `folds=5`) |
| Riesgo | Un modelo malo arrastra a la media | Sobreajuste del metamodelo si hay pocos datos |
| Cuándo usarlo | Modelos de calidad parecida | Modelos de calidad distinta o complementarios |

**Cómo evaluar la combinación.** Las métricas de `model_ensemble` se calculan con la misma muestra del entrenamiento y son optimistas, sobre todo si algún modelo base está sobreajustado. Para saber si la combinación mejora a los modelos por separado hay que pasar todos a `cv_models`. En el apilado esto supone una validación cruzada anidada: 10 pliegues externos y, dentro de cada uno, los $K$ pliegues del metamodelo. Por eso tarda bastante más que los modelos por separado.

*Referencias*: Wolpert, D. H. (1992). Stacked generalization. *Neural Networks*, 5(2), 241-259. Breiman, L. (1996). Stacked regressions. *Machine Learning*, 24, 49-64. Hastie, Tibshirani y Friedman (2009). *The Elements of Statistical Learning*, 2.ª ed., apartado 8.8. Kuncheva, L. I. (2014). *Combining Pattern Classifiers*, 2.ª ed. Wiley.

::: ml4legos.training.model_train

::: ml4legos.training.model_ensemble

::: ml4legos.training.TrainedModel
