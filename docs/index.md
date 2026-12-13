# ML4legos

**ML4legos** es una librería de Python para construir modelos de *machine learning* **por piezas** sobre
[scikit-learn](https://scikit-learn.org), pensada para la docencia. Recoge ideas de PyCaret (comparar
muchos modelos con una sola llamada, flujos por tarea) sin depender de PyCaret, y cada pieza es un
objeto estándar de scikit-learn (`Pipeline`, `ColumnTransformer`, estimadores).

Tareas: clasificación, regresión, clustering, reducción de la dimensión (lineal y *manifold learning*)
y series temporales.

## Flujo de trabajo típico

El orden de los cuadernos de ejemplo, con las funciones de cada paso:

```python
import pandas as pd
from ml4legos import (dea_df, split_sample, preproces_df, compare_models, cv_models, model_train,
                      model_ensemble, optimize_model, prune_tree, predict_model, evaluate_predict,
                      variable_selection, variable_importance, shapley_values, predict_pattern,
                      predict_subject)

df = pd.read_csv("datos.csv")
df["clase"] = df["clase"].astype("category")                 # 1. asignar los tipos
informe = dea_df(df, target="clase")                         # 2. análisis descriptivo
train, test = split_sample(df, "clase", train_size=0.8, seed=42)   # 3. dividir ANTES de preprocesar
r = preproces_df(train, test, "clase")                       # 4. preprocesado (se ajusta solo con train)
X_tr, y_tr = train.drop(columns="clase"), train["clase"]
X_te, y_te = test.drop(columns="clase"), test["clase"]

comp = compare_models(r.X_train, r.y_train)                  # 5. todos los modelos con el 80 % de train
cv = cv_models(X_tr, y_tr, preprocessor=r.pipeline, metric="Recall")   #    validación cruzada

modelo = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline)       # 6. entrenar el elegido
apilado = model_ensemble([modelo, "ridge", "svm_linear"], X_tr, y_tr,  #    o combinar varios
                         method="stacking", preprocessor=r.pipeline)
opt = optimize_model(modelo, X_tr, y_tr, method="random")    # 7. optimizar hiperparámetros
arbol = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline)
poda = prune_tree(arbol, X_tr, y_tr, rule="one_se")          #    poda por coste-complejidad (árboles)

pred = predict_model(opt, X_te, y_te)                        # 8. predecir y evaluar en test
ev = evaluate_predict(opt, X_tr, y_tr, X_te, y_te)

sel = variable_selection(opt, X_tr, y_tr)                    # 9. selección de predictoras (RFE)
imp = variable_importance(opt)                               #    importancia del propio modelo
sh = shapley_values(opt, X_te)                               #    valores de Shapley
pat = predict_pattern(opt, X_te, X_tr)                       # 10. patrones de predicción (radar)
suj = predict_subject(opt, X_te, X_tr, n=9, y_test=y_te)
```

Agrupación con K-medias o jerárquica, sin variable respuesta (la clase conocida solo se usa para validar):

```python
from ml4legos import (Kmeans_selected_k, silhouette_plot, validate_clusters,
                      Hclust_selected_k, plot_dendrogram)

sk = Kmeans_selected_k(X, k_values=range(2, 11))   # codo, silueta, CH y DB por k; k propuesto en sk.k
sil = silhouette_plot(X, k=sk.k)                   # silueta de cada observación por grupo
val = validate_clusters(y, sil.labels, X)          # emparejamiento, Accuracy/ARI/NMI y radares con IC

# cluster jerárquico: mismos criterios, dendrograma, y la misma silueta y validación
hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")
den = plot_dendrogram(hk.models[hk.k], X)          # dendrograma con el corte en k grupos
val_h = validate_clusters(y, hk.labels[hk.k], X)
```

O con el flujo por tarea, que hace la división y el preprocesado por dentro:

```python
from ml4legos import Classification

clf = Classification(target="clase", train_size=0.8, folds=5, seed=42).setup(df)
board = clf.compare_models(n_select=3)
```

## Principios

- **Sin fuga de información**: primero se divide y después se ajusta el preprocesado con el entrenamiento.
- **Piezas de scikit-learn**: todo lo que devuelve la librería se puede usar con scikit-learn directamente.
- **Sin estado global**: cada función recibe lo que necesita y devuelve un resultado.
- **API en inglés, ayuda en castellano**: los nombres de funciones y parámetros están en inglés; las
  descripciones, mensajes de error y esta documentación, en castellano.

## Ayuda dentro de Python

Toda la referencia de esta web sale de las descripciones de las funciones, que también se ven en Python:

```python
from ml4legos import split_sample
help(split_sample)     # o split_sample? en Jupyter/Colab
```

## Cómo citar

Si usas ML4legos en un trabajo o en tu docencia, consulta [Cómo citar](citar.md).
