# Optimizar hiperparámetros

Módulo `ml4legos.tuning`. `optimize_model` busca los hiperparámetros que mejoran la métrica elegida de
un modelo entrenado con `model_train` (o `model_ensemble`), por validación cruzada con la misma muestra
de entrenamiento, el mismo preprocesado y los mismos pesos de clase. Sirve para clasificación binaria,
multiclase y regresión.

```python
from ml4legos import model_train, optimize_model, search_space

X, y = train.drop(columns="stroke"), train["stroke"]
modelo = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42)

search_space("gbc")                    # espacio de búsqueda por defecto
opt = optimize_model(modelo, X, y)     # búsqueda aleatoria, 50 combinaciones, 10 pliegues, Recall
opt.table                              # modelo sin optimizar frente a optimizado (media, SD, IC)
opt.hyperparameters                    # valor de cada hiperparámetro antes y después
opt.params                             # hiperparámetros óptimos
opt.model                              # modelo optimizado, entrenado con toda la muestra
opt.search_table()                     # combinaciones de la mejor a la peor, con sus hiperparámetros

# el mismo modelo optimizado, entrenado de nuevo
nuevo = model_train(X, y, "gbc", preprocessor=r.pipeline, seed=42, params=opt.params)
```

La salida muestra tres tablas: la comparación del modelo de partida con el optimizado, los
hiperparámetros antes y después y las mejores combinaciones de la búsqueda (`show_top=10`).
`search_table()` da todas: una fila por combinación (el modelo y su número), la media y la SD de la
métrica y los valores de los hiperparámetros, de la mejor a la peor (de mayor a menor en métricas como
Recall y de menor a mayor en errores como SMAPE).

## Métodos de búsqueda

| `method=` | scikit-learn / librería | Combinaciones |
|---|---|---|
| `"random"` (por defecto) | `RandomizedSearchCV` | `n_iter` al azar |
| `"halving"` | `HalvingRandomSearchCV` | `n_iter` al principio, con submuestras crecientes |
| `"bayes"` | Optuna (TPE) | `n_iter`, cada una elegida según las anteriores (`timeout=` opcional) |

## Espacios de búsqueda

`search_space(id, task)` da el espacio por defecto de cada modelo del catálogo y `list_search_spaces(task)`
los muestra todos, con el intervalo (o la lista de valores) que recorre la búsqueda. Cada hiperparámetro se indica como:

- `(mín, máx)`: intervalo uniforme (de enteros si los dos extremos son enteros);
- `(mín, máx, "log")`: intervalo en escala logarítmica;
- `[v1, v2, ...]`: valores concretos;
- con `method="random"`, también una distribución de `scipy.stats`.

```python
espacio = search_space("rf")
espacio["n_estimators"] = (200, 1000)
opt = optimize_model(modelo, X, y, method="bayes", params=espacio, n_iter=40)
```

Los modelos propios (`model_train` con un estimador) y las combinaciones necesitan `params=`. En las
combinaciones los nombres llevan delante el modelo, por ejemplo `{"gbc__model__max_depth": (2, 6)}`.
La regresión sin penalizar (`lr`) no tiene hiperparámetros que optimizar.

## Reproducibilidad

Todas las funciones de la librería usan `seed=42` por defecto. En `optimize_model` la semilla fija los
pliegues, el muestreo de combinaciones (`RandomizedSearchCV`, `HalvingRandomSearchCV` y el muestreador
TPE de Optuna) y la semilla del propio modelo si no tenía, así que dos ejecuciones con los mismos datos dan
exactamente el mismo resultado.

## Fundamento teórico de la optimización de hiperparámetros

**Parámetros e hiperparámetros.** Los *parámetros* los estima el propio algoritmo al entrenar (los coeficientes de una regresión logística, los cortes de un árbol). Los *hiperparámetros* se fijan antes de entrenar y controlan la complejidad del modelo: la penalización $C$ o $\alpha$, la profundidad de los árboles, el número de vecinos, la tasa de aprendizaje del *boosting*. Los valores por defecto de scikit-learn son razonables en general, pero no están pensados para cada conjunto de datos.

**El problema.** Dado un espacio de búsqueda $\Theta$ (los valores posibles de cada hiperparámetro), se busca

$$
\theta^{*} = \arg\max_{\theta \in \Theta} \; \widehat{M}_{CV}(\theta) = \arg\max_{\theta \in \Theta} \; \frac{1}{K}\sum_{k=1}^{K} M\big(y_{(k)}, \hat f_{\theta}^{(-k)}(X_{(k)})\big),
$$

donde $\hat f_{\theta}^{(-k)}$ es el modelo con hiperparámetros $\theta$ entrenado sin el pliegue $k$ y $M$ es la métrica (se minimiza si es un error, como SMAPE o RMSE). Se usa validación cruzada porque la métrica sobre la propia muestra de entrenamiento premia siempre al modelo más complejo. `optimize_model` usa **los mismos $K$ pliegues para todas las combinaciones**, así que las diferencias entre ellas no se deben a la partición. El preprocesado y los pesos de clase se ajustan dentro de cada pliegue, igual que en `cv_models`.

**Escala logarítmica.** Hiperparámetros como $C$, $\alpha$, `gamma` o `learning_rate` tienen efecto en órdenes de magnitud: pasar de 0.001 a 0.01 importa tanto como pasar de 10 a 100. Por eso se muestrean en escala logarítmica (en los espacios de búsqueda, `(mín, máx, "log")`).

### Métodos de búsqueda (`method=`)

- **Aleatoria** (`"random"`, `RandomizedSearchCV`, método por defecto). Se prueban `n_iter` combinaciones sacadas al azar del espacio, con un coste de $K \cdot n_{iter}$ entrenamientos que no depende del número de hiperparámetros. La alternativa clásica, la búsqueda en rejilla, prueba todas las combinaciones de unos pocos valores fijos de cada hiperparámetro: con $m$ valores de $p$ hiperparámetros son $m^{p}$ combinaciones, un número que crece de forma exponencial. Bergstra y Bengio (2012) mostraron que la búsqueda aleatoria es más eficiente: casi siempre solo unos pocos hiperparámetros importan de verdad, y con $n$ combinaciones al azar se prueban $n$ valores distintos de cada uno (en la rejilla, solo $m$). Además, la probabilidad de que al menos una de $n$ combinaciones caiga en el 5 % mejor del espacio es $1 - 0.95^{n}$: con $n = 60$ ya es del 95 %. Por eso `optimize_model` no incluye la búsqueda en rejilla.
- **Por mitades sucesivas** (`"halving"`, `HalvingRandomSearchCV`; Jamieson y Talwalkar, 2016). Empieza con muchas combinaciones evaluadas con una submuestra pequeña. En cada ronda se queda con el tercio mejor y triplica el tamaño de la muestra, hasta que las últimas se evalúan con todos los datos. Gasta poco en las combinaciones malas, así que es la más rápida con muestras grandes. Su riesgo es que las primeras rondas, con pocos datos, son ruidosas: con clases muy desequilibradas y métricas como el Recall puede descartar buenas combinaciones.
- **Bayesiana** (`"bayes"`, Optuna con el muestreador TPE; Bergstra et al., 2011; Akiba et al., 2019). Cada combinación nueva se elige **a partir de los resultados de las anteriores**. TPE separa las combinaciones probadas en buenas y malas, estima la densidad de cada grupo, $\ell(\theta)$ y $g(\theta)$, y propone la combinación que maximiza $\ell(\theta)/g(\theta)$, es decir, la que se parece a las buenas y no a las malas. Concentra las evaluaciones en las zonas prometedoras y suele llegar a un buen resultado con menos combinaciones que la búsqueda aleatoria. Las combinaciones se prueban una tras otra (los pliegues sí van en paralelo). Necesita `pip install ml4legos[tuning]`.

| Método | Coste (entrenamientos) | Cuándo usarlo |
|---|---|---|
| `"random"` | $K \cdot n_{iter}$ | Opción general, sin dependencias extra y en paralelo |
| `"halving"` | mucho menor que `"random"` con el mismo `n_iter` | Muestras grandes y modelos lentos |
| `"bayes"` | $K \cdot n_{iter}$, con menos `n_iter` para el mismo resultado | Modelos caros con 3 o más hiperparámetros |

**Optimismo del mejor resultado.** Al elegir la mejor de muchas combinaciones por su media en validación cruzada, parte de su ventaja puede deberse al azar de los pliegues: su media es una estimación **optimista**, y lo es más cuantas más combinaciones se prueban (Cawley y Talbot, 2010). La tabla de `optimize_model` compara el modelo de partida y el optimizado con los mismos pliegues. Para una estimación honesta del modelo final hay que usar la muestra de test, que no ha intervenido en la búsqueda.

*Referencias*: Bergstra, J. y Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281-305. Bergstra, J., Bardenet, R., Bengio, Y. y Kégl, B. (2011). Algorithms for hyper-parameter optimization. *NeurIPS 24*. Jamieson, K. y Talwalkar, A. (2016). Non-stochastic best arm identification and hyperparameter optimization. *AISTATS*. Akiba, T. et al. (2019). Optuna: A next-generation hyperparameter optimization framework. *KDD*. Cawley, G. C. y Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107.

## Poda por coste-complejidad de los árboles: `prune_tree`

Módulo `ml4legos.pruning`. Completa la optimización de los **árboles de decisión** (`"dt"`, en
clasificación binaria, multiclase y regresión) con la **post-poda** por coste-complejidad: estima la
secuencia de subárboles, los valora por validación cruzada y dibuja la curva con los dos criterios de
elección (óptimo y regla 1-SE).

```python
from ml4legos import model_train, prune_tree

arbol = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline, seed=42)
poda = prune_tree(arbol, X_tr, y_tr)               # métrica por defecto de la tarea, 10 pliegues
poda = prune_tree(arbol, X_tr, y_tr, metric="AUC", rule="one_se")
poda.table                                         # alpha, hojas, profundidad y CV (media, SD, SE) de cada subárbol
poda.alpha_best, poda.alpha_1se                    # alpha de cada criterio
poda.comparison                                    # árbol completo y podados con los mismos pliegues
poda.model                                         # árbol podado (según rule), listo para predict_model
poda.plot()                                        # curva de CV (media ± SE) con los dos criterios
poda.plot_path()                                   # impureza de las hojas frente al alpha efectivo
poda.plot_tree("one_se")                           # el árbol podado (primeros niveles)
```

También admite el árbol optimizado con `optimize_model` (`prune_tree(opt, X_tr, y_tr)`): con
`full_tree=True` (por defecto) se deja crecer el árbol completo anulando la pre-poda (`max_depth`,
`min_samples_leaf`...) y se mantienen el resto de hiperparámetros (criterio, pesos de clase); con
`full_tree=False` se poda el árbol tal y como está configurado.

### Fundamento teórico de la poda por coste-complejidad

La **pre-poda** (limitar la profundidad, el tamaño mínimo de las hojas...) frena el árbol *durante* el
crecimiento, con el riesgo de pararse demasiado pronto. La **post-poda** invierte el orden: primero deja
crecer el **árbol completo** $T_0$ (que sobreajusta a propósito) y **después lo recorta** desde las
hojas hacia la raíz, quedándose con la parte que de verdad generaliza. La pregunta es **cuánto**
recortar.

**Penalizar el tamaño.** Para un valor de $\alpha \ge 0$ se define el **coste-complejidad** de un
subárbol $T$:

$$R_\alpha(T) = R(T) + \alpha\,|T|,$$

donde $R(T)$ es el error (impureza) total de las hojas y $|T|$ su número. Los dos términos están en
tensión: $R(T)$ baja al añadir hojas, pero $\alpha\,|T|$ sube (cada hoja paga un «peaje» $\alpha$).
Con $\alpha = 0$ gana el árbol completo $T_0$; al aumentar $\alpha$, cada hoja debe reducir bastante
el error para mantenerse y los árboles son cada vez más pequeños; con $\alpha$ muy grande queda solo
la **raíz**. $\alpha$ es un **mando de simplicidad**.

**Poda del eslabón más débil.** No hace falta probar todos los subárboles. Para cada nodo interno $t$
se mide

$$g(t) = \frac{R(t) - R(T_t)}{|T_t| - 1},$$

cuánto aumenta el error por cada hoja eliminada si se colapsa la rama $T_t$ que cuelga de $t$. La rama
con menor $g(t)$ es el **eslabón más débil** y se colapsa primero ($g(t)$ es el valor de $\alpha$ a
partir del cual deja de compensar mantenerla). Repitiendo el proceso se obtiene una sucesión de
subárboles **anidados**

$$T_0 \supset T_1 \supset \dots \supset \{\text{raíz}\},$$

cada uno óptimo en un intervalo de $\alpha$. Los valores donde cambia el subárbol óptimo son una lista
finita, los **alphas efectivos** (`ccp_alphas` de `cost_complexity_pruning_path`, con la impureza de
cada subárbol en `impurities`): solo hay que evaluar esos candidatos.

**Elección de $\alpha$.** Cada subárbol de la secuencia se valora por **validación cruzada** (el
preprocesado se ajusta dentro de cada pliegue) y el árbol final se entrena con toda la muestra de
entrenamiento con el $\alpha$ elegido (`ccp_alpha`). Hay dos criterios:

* **Óptimo** (`rule="best"`): el $\alpha$ con la mejor media de CV. Puede dar un árbol innecesariamente
  grande, porque la curva de CV suele tener una **meseta** en su cima.
* **Parsimonioso, regla 1-SE** (`rule="one_se"`): la media de CV tiene incertidumbre; su **error
  estándar** es $\text{SE} = \text{SD}/\sqrt{K}$ con $K$ pliegues. Se elige el árbol **más pequeño**
  (mayor $\alpha$) cuya media siga dentro de un error estándar de la mejor:
  $$\alpha_{\text{1-SE}} = \max\{\alpha : \text{CV}(\alpha) \ge \text{CV}_{\max} - \text{SE}\}$$
  (con $\le \text{CV}_{\min} + \text{SE}$ en las métricas que son mejores cuanto menores, como SMAPE o
  Brier). Si dos árboles son estadísticamente indistinguibles, se prefiere el más simple: más
  interpretable, más robusto y menos propenso a sobreajustar.

**Detalles de la implementación.**

* Si la secuencia tiene más de `max_alphas` (60) alphas efectivos, se evalúa un subconjunto más denso
  cerca de los árboles pequeños (siempre con el árbol completo y la raíz).
* En cada pliegue se entrena **un solo** árbol completo y las predicciones de cada subárbol se obtienen
  de él: para cada nodo se calcula el $\alpha$ a partir del cual se colapsa y cada observación baja por
  el árbol hasta el primer nodo colapsado. Da los mismos subárboles que entrenar con `ccp_alpha`, sin
  repetir el entrenamiento para cada $\alpha$ (con 16 000 observaciones, unos segundos en lugar de
  varios minutos).
* El subárbol $T_k$ es el óptimo en $[\alpha_k, \alpha_{k+1})$; se entrena con un $\alpha$ una
  millonésima mayor que $\alpha_k$ para que los empates por redondeo no cambien el subárbol.
* En el gráfico del árbol (`plot_tree`) los umbrales de las numéricas están en la escala del
  preprocesado (por ejemplo, tipificadas).

::: ml4legos.tuning.optimize_model

::: ml4legos.tuning.OptimizationResult

::: ml4legos.tuning.search_space

::: ml4legos.tuning.list_search_spaces

::: ml4legos.pruning.prune_tree

::: ml4legos.pruning.PruningResult
