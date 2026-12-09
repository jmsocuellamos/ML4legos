# ML4legos

**ML4legos** es una librería de Python para construir modelos de *machine learning* **por piezas** sobre
[scikit-learn](https://scikit-learn.org), pensada para la docencia. Recoge ideas de PyCaret (comparar
muchos modelos con una sola llamada, flujos por tarea) sin depender de PyCaret, y cada pieza es un
objeto estándar de scikit-learn (`Pipeline`, `ColumnTransformer`, estimadores).

Tareas: clasificación, regresión, clustering, reducción de la dimensión (lineal y *manifold learning*)
y series temporales.

## Flujo de trabajo típico

```python
import pandas as pd
from ml4legos import dea_df, split_sample, preproces_df, compare_models, cv_models

df = pd.read_csv("datos.csv")
df["clase"] = df["clase"].astype("category")       # 1. asignar los tipos

informe = dea_df(df, target="clase")               # 2. análisis descriptivo

train, test = split_sample(df, "clase", train_size=0.8, seed=42)   # 3. dividir ANTES de preprocesar

r = preproces_df(train, test, "clase")             # 4. preprocesado (se ajusta solo con train)

comp = compare_models(r.X_train, r.y_train)        # 5. todos los modelos con el 80 % de entrenamiento
cv = cv_models(train.drop(columns="clase"), train["clase"],   # 6. validación cruzada (10 pliegues)
               preprocessor=r.pipeline, metric="Recall")      #    con el preprocesado en cada pliegue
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
