# Cuadernos de ejemplo

Los cuadernos están en la carpeta `notebooks/` del repositorio y se abren directamente en Colab
; la primera celda de cada uno instala la librería.

Hay un cuaderno completo por cada conjunto de datos, con todo el proceso en orden:
**1)** instalación de la librería, **2)** carga de los datos, **3)** análisis descriptivo preliminar
(`dea_df`), **4)** división de la muestra (`split_sample`), **5)** preprocesado (`preproces_df`) y
**6)** entrenamiento y comparación de modelos (`compare_models` y `cv_models`) y **7)** entrenamiento del
modelo elegido y combinación de modelos (`model_train` y `model_ensemble`) y **8)** optimización de
hiperparámetros (`optimize_model`), **9)** predicción y evaluación con la muestra de test
(`predict_model` y `evaluate_predict`) y **10)** análisis de las predictoras: selección (`variable_selection`), importancia
(`variable_importance`) y valores de Shapley (`shapley_values`) y **11)** patrones de predicción
(`predict_pattern` y `predict_subject`). El de vehículos añade **12)** agrupación con K-medias
(`Kmeans_selected_k`, `silhouette_plot` y `validate_clusters`), comparando los grupos con el tipo de vehículo.

| Cuaderno | Datos | Problema | Colab |
|---|---|---|---|
| `ejemplo_ictus_clasificacion.ipynb` | Ictus (`stroke`) | Clasificación binaria desequilibrada | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_ictus_clasificacion.ipynb) |
| `ejemplo_vehiculos_multiclase.ipynb` | Siluetas de vehículos (`class`) | Clasificación multiclase (4 clases) | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_vehiculos_multiclase.ipynb) |
| `ejemplo_viviendas_regresion.ipynb` | Viviendas de California (`median_house_value`) | Regresión | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_viviendas_regresion.ipynb) |

Cuaderno temático (fuera del proceso anterior, de momento):

| Cuaderno | Contenido | Colab |
|---|---|---|
| `04_componentes_principales_y_manifold.ipynb` | PCA, otras variantes de componentes, manifold learning y escalado multidimensional (vinos y distancias entre ciudades). | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/04_componentes_principales_y_manifold.ipynb) |

## Conjuntos de datos de prueba

| Conjunto | Fichero | Objetivo | Tipo de problema |
|---|---|---|---|
| Ictus | `datos/kaggle_uci/healthcare-dataset-stroke-data.csv` | `stroke` | Clasificación binaria desequilibrada (4.9 % de positivos) |
| Siluetas de vehículos (Statlog) | `datos/kaggle_uci/vehicle.csv` | `class` | Clasificación multiclase: bus, opel, saab, van (846 casos, 18 numéricas) |
| Viviendas de California | `datos/kaggle_uci/housing.csv` | `median_house_value` | Regresión |

El catálogo completo de datos está en `datos/catalogo.json`.

| Vinos | `datos/kaggle_uci/Wine.csv` | `Class` | 3 cultivares, 13 variables químicas (reducción de dimensión) |
