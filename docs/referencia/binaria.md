# Clasificación binaria y multiclase

Entrenamiento y comparación de los modelos de clasificación, en dos pasos. Las dos funciones sirven
para respuestas con dos clases (binaria) o con más (multiclase): detectan el número de clases y usan
las métricas que correspondan. Módulo
`ml4legos.binary`.

1. **`compare_models`**: entrena todos los modelos (o los de una lista) con sus hiperparámetros por
   defecto con **toda la muestra de entrenamiento**, sin pliegues, y da una tabla con los modelos en las
   filas y las métricas en las columnas, ordenada por Recall en binaria, Balanced Accuracy en multiclase
   (o la métrica elegida). Las métricas se
   calculan sobre la propia muestra de entrenamiento: son medidas de ajuste, optimistas en los modelos
   que memorizan los datos (un árbol sin podar acierta el 100 %).
2. **`cv_models`**: validación cruzada estratificada (10 pliegues por defecto) de **una sola métrica**,
   con el preprocesado ajustado dentro de cada pliegue. Da la media, la desviación típica y el intervalo
   de confianza de cada modelo y un gráfico ordenado con los intervalos.

```python
from ml4legos import compare_models, cv_models, list_binary_models, list_binary_metrics

list_binary_models()      # modelos disponibles y cómo se aplican los pesos de clase
list_binary_metrics()     # métricas disponibles

r = preproces_df(train, test, "stroke")
comp = compare_models(r.X_train, r.y_train)                       # todos, ordenados por Recall
comp = compare_models(r.X_train, r.y_train, models=["lr", "rf", "xgboost"], sort="AUC")

cv = cv_models(train.drop(columns="stroke"), train["stroke"],
               preprocessor=r.pipeline)                           # todos, Recall, 10 pliegues
cv = cv_models(train.drop(columns="stroke"), train["stroke"], preprocessor=r.pipeline,
               models=comp.top(5), metric="AUC", folds=5)
cv.table           # media, SD e intervalo de confianza por modelo
cv.folds           # valor de cada pliegue
cv.plot()          # gráfico ordenado con intervalos
```

## Modelos

Todos usan sus hiperparámetros por defecto. Lasso necesita el *solver* `liblinear` y Elastic-Net
`saga` con `l1_ratio=0.5`; es el único cambio.

| ID | Modelo | Pesos de clase |
|---|---|---|
| `lr` | Regresión logística sin penalización | `class_weight` |
| `ridge` | Regresión logística Ridge (L2) | `class_weight` |
| `lasso` | Regresión logística Lasso (L1) | `class_weight` |
| `enet` | Regresión logística Elastic-Net | `class_weight` |
| `lda` | Análisis discriminante lineal | a priori = proporciones |
| `qda` | Análisis discriminante cuadrático | a priori = proporciones |
| `nb` | Naive Bayes gaussiano | a priori = proporciones |
| `knn` | K vecinos más próximos | no admite pesos |
| `svm_linear` | SVM lineal (`LinearSVC`) | `class_weight` |
| `svm_rbf` | SVM con kernel RBF (`SVC`) | `class_weight` |
| `dt` | Árbol de decisión | `class_weight` |
| `rf` | Random Forest | `class_weight` |
| `et` | Extra Trees | `class_weight` |
| `ada` | AdaBoost | `sample_weight` |
| `gbc` | Gradient Boosting | `sample_weight` |
| `hgb` | Histogram Gradient Boosting | `class_weight` |
| `xgboost` | XGBoost (extra `boosting`) | `sample_weight` |
| `lightgbm` | LightGBM (extra `boosting`) | `class_weight` |
| `catboost` | CatBoost (extra `boosting`) | `sample_weight` |

XGBoost, LightGBM y CatBoost se instalan con `pip install "ml4legos[boosting]"`.

## Pesos de clase

Solo en clasificación binaria. Con `class_weight=True` (por defecto) la clase mayoritaria recibe peso 1 y la minoritaria
$a = n_{\text{mayoritaria}} / n_{\text{minoritaria}}$ (función `binary_class_weights`). LDA, QDA y
Naive Bayes, que no admiten pesos, usan como probabilidades a priori la proporción de cada clase en la
muestra de entrenamiento. K vecinos se entrena sin pesos.

## Métricas

La clase positiva es la minoritaria salvo que se indique `pos_label`. Las métricas se pueden pedir por
su nombre o por el de scikit-learn (`"roc_auc"`, `"balanced_accuracy"`, `"average_precision"`...).

| Métrica | Qué mide |
|---|---|
| Accuracy | Proporción de aciertos |
| Balanced Accuracy | Media de sensibilidad y especificidad |
| Recall | Sensibilidad: positivos detectados (por defecto, ordena la tabla) |
| Specificity | Negativos acertados |
| Precision | Valor predictivo positivo |
| NPV | Valor predictivo negativo |
| F1 | Media armónica de precisión y sensibilidad |
| Kappa | Kappa de Cohen |
| AUC | Área bajo la curva ROC |
| PR-AUC | Área bajo la curva precisión-sensibilidad |
| Brier | Error cuadrático de la probabilidad (menor es mejor) |

Las SVM no calculan probabilidades: AUC y PR-AUC usan su `decision_function` y Brier queda como NaN. Con `register_binary_metric` se añaden métricas propias.

## Clasificación multiclase

Con más de dos clases se usan los mismos modelos (con `liblinear` cambiado a `saga` en Lasso, porque
`liblinear` solo admite dos clases), **sin pesos de clase**, y la métrica por defecto, tanto en
`compare_models` como en `cv_models`, es **Balanced Accuracy**: la media de la sensibilidad de cada clase,
que ya da el mismo peso a todas las clases sea cual sea su tamaño. Métricas disponibles
(`list_multiclass_metrics()`):

| Métrica | Qué mide |
|---|---|
| Accuracy | Proporción de aciertos |
| Balanced Accuracy | Media de la sensibilidad de cada clase (por defecto, ordena la tabla y se usa en `cv_models`) |
| Recall | Sensibilidad media de las clases (*macro*); coincide con Balanced Accuracy |
| Specificity | Especificidad media de las clases (*macro*) |
| Precision | Precisión media de las clases (*macro*) |
| NPV | Valor predictivo negativo medio (*macro*) |
| F1 | F1 media de las clases (*macro*) |
| Kappa | Kappa de Cohen |
| AUC | Área bajo la curva ROC de cada clase frente al resto, promediada (*macro*) |
| PR-AUC | Área bajo la curva precisión-sensibilidad de cada clase frente al resto (*macro*) |
| Brier | Suma de errores cuadráticos de las probabilidades de todas las clases, de 0 a 2 (menor es mejor) |

Cada métrica por clase se calcula para esa clase frente al resto y luego se promedia sin ponderar
(*macro*): todas las clases cuentan igual, sea cual sea su tamaño. Las SVM no calculan probabilidades,
así que AUC, PR-AUC y Brier quedan como NaN. Pasar `class_weight=True` con más de dos clases da un
error. La función `class_weights` sigue disponible para calcular los pesos $n_{\text{mayoritaria}} / n_k$
si se quieren usar fuera de estas funciones. Los modelos predicen códigos `0, ..., K-1`; las etiquetas correspondientes están en `.classes`.

## Intervalos de confianza

En `cv_models`, para cada modelo, con los $k$ valores de los pliegues:

$$\bar{m} \pm t_{k-1,\,1-\alpha/2}\,\frac{s}{\sqrt{k}}$$

recortado al rango posible de la métrica. El intervalo es orientativo: los pliegues
comparten casos de entrenamiento y sus valores no son independientes.

## Preprocesado dentro de cada pliegue

`cv_models` recibe los datos **sin preprocesar** y el pipeline de `preproces_df` en `preprocessor=`: se
clona sin lo aprendido y se ajusta en cada pliegue solo con los datos de entrenamiento del pliegue. Si se
le pasan datos ya preprocesados (sin `preprocessor`), el escalado habría visto el pliegue de validación.

::: ml4legos.binary.compare_models

::: ml4legos.binary.ModelComparison

::: ml4legos.binary.cv_models

::: ml4legos.binary.CVResult

::: ml4legos.binary.list_binary_models

::: ml4legos.binary.list_binary_metrics

::: ml4legos.binary.class_weights

::: ml4legos.binary.binary_class_weights

::: ml4legos.binary.list_multiclass_metrics

::: ml4legos.binary.register_binary_model

::: ml4legos.binary.register_binary_metric

::: ml4legos.binary.register_multiclass_metric
