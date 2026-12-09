# Clasificación binaria

Comparación de todos los modelos de clasificación binaria con validación cruzada estratificada.
Módulo `ml4legos.binary`.

```python
from ml4legos import compare_binary_models, list_binary_models, list_binary_metrics

list_binary_models()      # modelos disponibles y cómo se aplican los pesos de clase
list_binary_metrics()     # métricas disponibles

res = compare_binary_models(X_train, y_train)                     # todos, Recall, 5 pliegues
res = compare_binary_models(X_train, y_train, models=["lr", "rf", "xgboost"],
                            metrics=["AUC", "F1", "MCC"], sort="AUC", folds=10, seed=1)
res.table          # modelos en filas, métricas (media de los pliegues) en columnas
res.summary("AUC") # media, desviación típica e intervalo de confianza
res.plot("F1")     # gráfico ordenado con intervalos de confianza
model = res.fit()  # entrena el primero de la tabla con todos los datos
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
| `lda` | Análisis discriminante lineal | a priori iguales |
| `qda` | Análisis discriminante cuadrático | a priori iguales |
| `nb` | Naive Bayes gaussiano | a priori iguales |
| `knn` | K vecinos más próximos | no admite pesos |
| `svm_linear` | SVM lineal (`LinearSVC`) | `class_weight` |
| `svm_rbf` | SVM con kernel RBF (`SVC`) | `class_weight` |
| `dt` | Árbol de decisión | `class_weight` |
| `etree` | Árbol extremadamente aleatorio (uno solo) | `class_weight` |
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

Con `class_weight=True` (por defecto) la clase mayoritaria recibe peso 1 y la minoritaria
$a = n_{\text{mayoritaria}} / n_{\text{minoritaria}}$ (función `binary_class_weights`). En LDA, QDA y
Naive Bayes, que no admiten pesos, se usan probabilidades a priori iguales, que es lo que esos pesos
producen en la regla de decisión. K vecinos se entrena sin pesos.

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
| F1, F2 | Medias armónicas de precisión y sensibilidad (F2 pesa más la sensibilidad) |
| MCC | Correlación de Matthews |
| Kappa | Kappa de Cohen |
| G-Mean | Media geométrica de sensibilidad y especificidad |
| Youden | Sensibilidad + especificidad − 1 |
| AUC | Área bajo la curva ROC |
| PR-AUC | Área bajo la curva precisión-sensibilidad |
| Log Loss | Pérdida logarítmica (menor es mejor) |
| Brier | Error cuadrático de la probabilidad (menor es mejor) |

Las SVM no calculan probabilidades: AUC y PR-AUC usan su `decision_function` y Log Loss y Brier
quedan como NaN. Con `register_binary_metric` se añaden métricas propias.

## Intervalos de confianza

Para cada modelo, con los $k$ valores de los pliegues:

$$\bar{m} \pm t_{k-1,\,1-\alpha/2}\,\frac{s}{\sqrt{k}}$$

recortado al rango posible de la métrica. Con 5 pliegues el intervalo es orientativo: los pliegues
comparten casos de entrenamiento y sus valores no son independientes.

## Preprocesado dentro de la validación cruzada

Si `X_train` viene de `preproces_df`, el escalado se ha ajustado con todo el entrenamiento. Para que
cada pliegue se preprocese solo con sus datos, pasa los datos sin preprocesar y el pipeline:

```python
r = preproces_df(train, test, "stroke")
res = compare_binary_models(train.drop(columns="stroke"), train["stroke"],
                            preprocessor=r.pipeline)
```

::: ml4legos.binary.compare_binary_models

::: ml4legos.binary.BinaryComparison

::: ml4legos.binary.list_binary_models

::: ml4legos.binary.list_binary_metrics

::: ml4legos.binary.binary_class_weights

::: ml4legos.binary.register_binary_model

::: ml4legos.binary.register_binary_metric
