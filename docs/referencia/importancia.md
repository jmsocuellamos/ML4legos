# Importancia de las predictoras y valores de Shapley

Módulo `ml4legos.importance`. Dos funciones para analizar cómo usa un modelo sus predictoras:

- `variable_importance`: la importancia que calcula el **propio modelo** (coeficientes o importancia de
  las variables), solo en los modelos que la tienen.
- `shapley_values`: los **valores de Shapley** (SHAP) de cada predictora en cada observación, con la
  librería [`shap`](https://shap.readthedocs.io). Se pueden calcular para **todos** los modelos.

Las dos trabajan con las predictoras originales: en un factor se suman sus columnas *dummy*.
`shapley_values` necesita el extra `explain` (`pip install "ml4legos[explain]"`).

```python
from ml4legos import (list_importance_models, list_shap_models, model_train, shapley_values,
                      variable_importance)

modelo = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline, seed=42)

list_importance_models("classification")   # modelos con importancia propia
imp = variable_importance(modelo)           # tabla y gráfico de barras, de mayor a menor
imp.table                                   # importancia, % del total y % acumulado
imp.detail                                  # importancia de cada columna del modelo (cada dummy)

list_shap_models("classification")         # cómo se calculan los valores de Shapley en cada modelo
sh = shapley_values(modelo, X_te)           # 100 observaciones de test, 50 de referencia
sh.importance                               # media del valor absoluto de Shapley de cada predictora
sh.plot_summary()                           # enjambre: un punto por observación y predictora
sh.plot_dependence("age")                   # valor de Shapley frente al valor de la predictora
sh.plot_observation(0)                      # contribuciones a la predicción de una observación
```

Los dos aceptan el resultado de `model_train`, `optimize_model` o `variable_selection`;
`shapley_values` también las combinaciones de `model_ensemble`.

## Qué modelos admiten cada análisis

| Modelos | `variable_importance` | `shapley_values` |
|---|---|---|
| Lineales: regresión lineal y logística, LDA, SVM lineal, RANSAC | valor absoluto de los coeficientes | permutaciones |
| Árboles, bosques, Extra Trees, *gradient boosting*, XGBoost, LightGBM, CatBoost | importancia de las variables | `TreeExplainer` (exacto) |
| AdaBoost | importancia de las variables | permutaciones |
| Boosting por histogramas (HGB) | no | `TreeExplainer` (exacto) |
| QDA, Naive Bayes, K vecinos, SVM con núcleo radial | no | permutaciones |
| Combinaciones (votación, *stacking*) | no | permutaciones |

`TreeExplainer` tarda menos de un segundo; las permutaciones, de uno a unos 60 segundos con los valores
por defecto (100 observaciones), según lo que tarde el modelo en predecir (las SVM y los K vecinos son
los más lentos).

## Fundamento teórico

### Importancia propia del modelo

- **Modelos lineales.** La importancia de una columna es $|\hat\beta_j|$. Mide cuánto cambia la salida
  (el *logit* en la regresión logística) al aumentar la predictora en una unidad; solo es comparable
  entre predictoras porque el preprocesado estandariza las numéricas (una unidad = una desviación
  típica). En `detail` se da también el coeficiente con su signo: positivo, la predictora aumenta la
  probabilidad de la clase positiva (o la predicción).
- **Árboles.** La importancia de una predictora es la reducción total de la impureza (Gini o entropía
  en clasificación, error cuadrático en regresión) que consiguen las divisiones que la usan, ponderada
  por el número de observaciones del nodo, sumada en todos los árboles y normalizada para que sume 1. En
  XGBoost y LightGBM es la ganancia o el número de divisiones, según la librería.

Esta importancia se calcula con la muestra de entrenamiento y es **global**: no dice en qué sentido
influye la predictora ni si su efecto cambia de unas observaciones a otras. En los árboles, además,
favorece a las predictoras con muchos valores distintos (más divisiones posibles).

### Valores de Shapley

Los valores de Shapley vienen de la teoría de juegos cooperativos (Shapley, 1953): reparten el pago de
un juego entre los jugadores según lo que aporta cada uno. Lundberg y Lee (2017) los aplicaron a los
modelos de *machine learning*: el "juego" es la predicción de una observación $x$ y los "jugadores",
sus predictoras.

Sea $f$ la salida del modelo (probabilidad de una clase o predicción) y $P$ el conjunto de las $p$
predictoras. Para un subconjunto $S \subseteq P$, $f_S(x)$ es la salida esperada cuando solo se conocen
las predictoras de $S$; las demás se sustituyen por los valores de unos **datos de referencia**
(`background`). El valor de Shapley de la predictora $j$ en la observación $x$ es la media de lo que
aporta al añadirla a todos los subconjuntos posibles:

$$
\phi_j(x) = \sum_{S \subseteq P \setminus \{j\}} \frac{|S|!\,(p-|S|-1)!}{p!}
\left[ f_{S \cup \{j\}}(x) - f_S(x) \right].
$$

Es el único reparto que cumple a la vez:

- **eficiencia (aditividad)**: $f(x) = \phi_0 + \sum_j \phi_j(x)$, donde $\phi_0$ (`base_value`) es la
  salida media en los datos de referencia; la predicción se descompone exactamente en la contribución
  de cada predictora;
- **simetría**: dos predictoras que aportan lo mismo reciben el mismo valor;
- **predictora nula**: una predictora que no cambia la salida recibe 0;
- **linealidad**: en una combinación de modelos, los valores son la combinación de los de cada modelo.

**Cálculo.** La fórmula tiene $2^{p-1}$ sumandos.

- En los modelos de árboles, `TreeExplainer` (Lundberg et al., 2020) los calcula **exactamente** en
  tiempo polinómico recorriendo los árboles.
- Para el resto se usa el **método de permutaciones**: se recorren las predictoras en un orden aleatorio
  y se anota cuánto cambia la salida al ir añadiéndolas; la media sobre varias permutaciones (aquí, 10,
  recorridas en los dos sentidos) aproxima $\phi_j$. Solo necesita las predicciones del modelo, por lo
  que sirve para cualquiera, también para las combinaciones de modelos.

**Lectura de los gráficos.**

- *Importancia* (`plot_importance`): media de $|\phi_j|$ en las observaciones; cuánto mueve, en
  promedio, cada predictora la salida del modelo, en sus mismas unidades (puntos de probabilidad o
  unidades de la respuesta).
- *Enjambre* (`plot_summary`): cada punto es una observación; a la derecha de 0 la predictora sube la
  salida y a la izquierda la baja. El color es el valor de la predictora (claro = bajo, oscuro = alto):
  si los puntos oscuros están a la derecha, valores altos de la predictora aumentan la probabilidad o la
  predicción.
- *Dependencia* (`plot_dependence`): $\phi_j$ frente al valor de la predictora; muestra la forma del
  efecto (lineal, umbral, saturación...). En los factores, un diagrama de cajas por nivel.
- *Observación* (`plot_observation`): descomposición de una predicción individual, desde el valor base
  hasta la predicción.

**Diferencias con la importancia propia.** Los valores de Shapley son **locales** (uno por observación),
tienen **signo** y están en las unidades de la salida, y se pueden comparar entre modelos distintos.
Dependen de los datos de referencia y, con predictoras muy correlacionadas, el método sustituye valores
de una predictora sin cambiar los de las otras, lo que puede crear combinaciones poco realistas. Explican
el **modelo**, no la relación causal entre predictoras y respuesta.

### Referencias

- Shapley, L. S. (1953). A value for n-person games. En *Contributions to the Theory of Games II*,
  307-317. Princeton University Press.
- Lundberg, S. M. y Lee, S.-I. (2017). A unified approach to interpreting model predictions.
  *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI
  for trees. *Nature Machine Intelligence*, 2, 56-67.
- Molnar, C. (2022). *Interpretable Machine Learning* (2.ª ed.), capítulos 8.5 y 9.6.
  https://christophm.github.io/interpretable-ml-book/
- Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5-32.

## Referencia

::: ml4legos.importance.variable_importance

::: ml4legos.importance.ImportanceResult

::: ml4legos.importance.list_importance_models

::: ml4legos.importance.shapley_values

::: ml4legos.importance.ShapResult

::: ml4legos.importance.list_shap_models
