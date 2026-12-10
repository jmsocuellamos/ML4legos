# Selección de predictoras

Módulo `ml4legos.selection`. `variable_selection` elige el mejor conjunto de predictoras de un modelo
por **eliminación recursiva de variables** (RFE, *Recursive Feature Elimination*) con validación
cruzada sobre la muestra de entrenamiento. Sirve para clasificación binaria, multiclase y regresión.

```python
from ml4legos import list_selection_models, model_train, optimize_model, variable_selection

X, y = train.drop(columns="stroke"), train["stroke"]
modelo = model_train(X, y, "ridge", preprocessor=r.pipeline, seed=42)

list_selection_models("classification")     # qué modelos admiten RFE
sel = variable_selection(modelo, X, y)      # Recall, 10 pliegues, regla "best"
sel.selected                                # predictoras seleccionadas, de más a menos relevante
sel.table                                   # métrica al ir añadiendo las predictoras por orden de relevancia
sel.comparison                              # todas las predictoras frente a las seleccionadas (mismos pliegues)
sel.metrics                                 # todas las métricas sobre la muestra de entrenamiento
sel.model                                   # modelo entrenado solo con las seleccionadas
sel.plot()                                  # evolución de la métrica

# también con el modelo optimizado
opt = optimize_model(modelo, X, y)
sel = variable_selection(opt, X, y, metric="AUC", rule="one_se")
```

El modelo de `sel.model` es un `TrainedModel` como los de `model_train`: recibe el conjunto de datos
completo (se queda con las predictoras seleccionadas) y se puede pasar directamente a `predict_model`,
`evaluate_predict`, `cv_models` u `optimize_model`.

La salida muestra:

1. qué modelos del catálogo admiten el método y cuáles no;
2. la tabla de la métrica (media, SD e intervalo de confianza en los pliegues) al ir añadiendo las
   predictoras por orden de relevancia, con el número elegido marcado con `*`;
3. la lista de predictoras seleccionadas;
4. la comparación, con los mismos pliegues, del modelo con todas las predictoras y con las seleccionadas;
5. todas las métricas de los dos modelos sobre la muestra de entrenamiento;
6. el gráfico de la evolución de la métrica: los puntos claros son la media de cada paso y la línea
   escalonada, la mejor media alcanzada hasta ese paso (columna `Best so far`), que nunca empeora; la
   línea punteada marca un error estándar desde la mejor media (los pasos por encima son prácticamente
   equivalentes al mejor).

## Modelos en los que se puede usar

RFE necesita que el modelo diga cuánto aporta cada predictora. Se usa:

| Modelos | Importancia |
|---|---|
| Lineales: regresión lineal y logística (con o sin penalización), LDA, SVM lineal | valor absoluto de los coeficientes (`coef_`); en multiclase, suma sobre las clases |
| RANSAC | valor absoluto de los coeficientes del modelo ajustado a los datos no atípicos |
| Árboles, bosques aleatorios, Extra Trees, AdaBoost, *gradient boosting*, XGBoost, LightGBM, CatBoost | importancia de las variables (`feature_importances_`) |

No admiten el método los modelos que no dan ninguna de las dos cosas: K vecinos más próximos, SVM con
núcleo radial, QDA, Naive Bayes y el *boosting* por histogramas (`hgb`). Tampoco se aplica a las
combinaciones de varios modelos (votación o *stacking*): cada modelo de la combinación ordenaría las
predictoras de una forma distinta. `list_selection_models(task)` da la lista completa.

## Fundamento teórico de la eliminación recursiva

### El problema

Con $p$ predictoras hay $2^p - 1$ subconjuntos posibles, demasiados para probarlos todos en cuanto $p$
pasa de unas pocas decenas. Los métodos de selección recorren solo una parte de ellos con una estrategia.
RFE (Guyon et al., 2002) es una **eliminación hacia atrás guiada por el propio modelo**: en lugar de
probar a quitar cada predictora (lo que obliga a entrenar $p$ modelos en cada paso), quita la que el
modelo considera menos importante.

### El algoritmo

Sea $S_p$ el conjunto de las $p$ predictoras.

1. Entrenar el modelo con $S_k$ (al principio, $k = p$).
2. Calcular la importancia $I_j$ de cada predictora $j \in S_k$.
3. Eliminar la menos importante: $S_{k-1} = S_k \setminus \{\arg\min_j I_j\}$.
4. Repetir hasta llegar al número mínimo de predictoras (`min_features`).

El orden inverso de eliminación es el **orden de relevancia**: la última predictora que queda es la más
relevante. Como el modelo se vuelve a entrenar después de cada eliminación, la importancia se recalcula
sin la predictora eliminada; así se tiene en cuenta que dos predictoras correlacionadas se reparten la
importancia, y al quitar una la otra la recupera.

### Importancia de cada predictora

- **Modelos lineales.** La importancia es $|\hat\beta_j|$. Solo es comparable entre predictoras si
  están en la misma escala: por eso conviene usar el preprocesado de `preproces_df`, que estandariza las
  numéricas. En clasificación multiclase hay un coeficiente por clase y se suma
  $\sum_c |\hat\beta_{cj}|$.
- **Árboles y sus combinaciones.** La importancia es la reducción total de la impureza (Gini, entropía
  o error cuadrático) que consiguen las divisiones con esa predictora, promediada en los árboles
  (o el número de veces que se usa o la ganancia, según la librería de *boosting*).

### Predictoras categóricas

Un factor con $L$ niveles entra en el modelo como $L-1$ columnas *dummy*. `variable_selection` trabaja
con las predictoras **originales**: la importancia de un factor es la suma de la de sus columnas, y el
factor entra o sale entero. Así la selección dice qué variables hay que recoger, no qué niveles.
La suma favorece algo a los factores con muchos niveles; conviene tenerlo en cuenta al interpretar el
orden.

### Cuántas predictoras: validación cruzada

El orden de relevancia no dice cuántas predictoras quedarse. Para elegirlo, como `RFECV` de
scikit-learn, la eliminación se repite **dentro de cada pliegue** de la validación cruzada:

1. En el pliegue $f$ se hace la eliminación completa con su parte de entrenamiento y cada modelo
   intermedio (con $k = p, p-1, \dots, 1$ predictoras) se evalúa con la parte que se deja fuera:
   $M_f(k)$.
2. Para cada $k$, la media $\bar M(k)$ y la desviación típica $s(k)$ en los $K$ pliegues dan el
   intervalo de confianza $\bar M(k) \pm t_{K-1}\, s(k)/\sqrt{K}$.
3. Regla `"best"`: $k^* = \arg\max_k \bar M(k)$ (o el mínimo, si la métrica es un error).
   Regla `"one_se"`: el menor $k$ con $\bar M(k) \ge \bar M(k_{\text{best}}) - s(k_{\text{best}})/\sqrt{K}$,
   es decir, el modelo más sencillo cuya métrica está a menos de un error estándar de la mejor
   (Breiman et al., 1984; Hastie et al., 2009).

Por último, la eliminación con **toda** la muestra de entrenamiento da el orden de relevancia, y se
seleccionan las $k^*$ primeras. La evaluación de cada $k$ dentro de los pliegues hace que la parte que se
deja fuera no intervenga en la eliminación, así que $\bar M(k)$ no está sesgada por la propia selección.

### ¿Por qué la métrica puede bajar al añadir una predictora?

RFE ordena las predictoras por su **importancia dentro del modelo** (coeficientes o reducción de impureza), no por lo que cada una mejora la métrica. Además, la métrica de cada número de predictoras se calcula con las observaciones que se dejan fuera en cada pliegue: una predictora que el modelo usa (y por eso tiene importancia) puede no aportar nada a datos nuevos, o aportar ruido, y entonces la métrica baja. En entrenamiento el ajuste casi siempre mejora al añadir variables; fuera de la muestra no tiene por qué. Por eso la curva no es monótona y la selección se hace con su máximo (o con la regla del error estándar), no con la última predictora.

### Comparación final

El modelo con todas las predictoras y el modelo con las seleccionadas se evalúan con **los mismos
pliegues**, de modo que la diferencia de medias se debe a las predictoras y no al reparto de los datos.
La comparación con las seleccionadas es algo optimista (las predictoras se eligieron con toda la muestra
de entrenamiento): la evaluación honesta es la de la muestra de test con `evaluate_predict`.

Quitar predictoras suele mantener o mejorar ligeramente la métrica (menos varianza) y da un modelo más
fácil de interpretar y más barato de aplicar, porque hay que recoger menos variables. Si los intervalos
de los dos modelos se solapan mucho, la regla `"one_se"` permite quedarse con el más sencillo.

### Limitaciones

- La importancia depende del modelo: un modelo lineal no ve relaciones no lineales que un bosque sí
  detecta, así que los dos pueden ordenar las predictoras de forma distinta.
- Con predictoras muy correlacionadas el orden puede cambiar de un pliegue a otro; la tabla de la
  métrica por pliegue (`folds`) ayuda a ver esa variabilidad.
- La importancia de los árboles basada en la impureza favorece a las predictoras con muchos valores
  distintos. El análisis de importancia por permutación y el de Shapley, más adelante, no tienen ese
  sesgo.

### Referencias

- Guyon, I., Weston, J., Barnhill, S. y Vapnik, V. (2002). Gene selection for cancer classification
  using support vector machines. *Machine Learning*, 46, 389-422.
- Breiman, L., Friedman, J., Olshen, R. y Stone, C. (1984). *Classification and Regression Trees*.
  Wadsworth.
- Hastie, T., Tibshirani, R. y Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.),
  apartado 7.10. Springer.
- Kuhn, M. y Johnson, K. (2019). *Feature Engineering and Selection*, capítulo 11. CRC Press.

## Referencia

::: ml4legos.selection.variable_selection

::: ml4legos.selection.SelectionResult

::: ml4legos.selection.list_selection_models

::: ml4legos.selection.SELECTION_RULES
