# Example notebooks

The notebooks are in the `notebooks/` folder of the repository and open directly in Colab;
the first cell of each one installs the library.

There is a complete notebook for each dataset, with the whole process in order:
**1)** installing the library, **2)** loading the data, **3)** preliminary descriptive analysis
(`dea_df`), **4)** splitting the sample (`split_sample`), **5)** preprocessing (`preproces_df`),
**6)** training and comparing models (`compare_models` and `cv_models`), **7)** training the
chosen model and combining models (`model_train` and `model_ensemble`), **8)** hyperparameter tuning
(`optimize_model`), **9)** prediction and evaluation on the test sample
(`predict_model` and `evaluate_predict`), **10)** analysis of the predictors: selection (`variable_selection`), importance
(`variable_importance`) and Shapley values (`shapley_values`) and **11)** prediction patterns
(`predict_pattern` and `predict_subject`). The vehicles notebook adds **12)** K-means clustering
(`Kmeans_selected_k`, `silhouette_plot` and `validate_clusters`), comparing the clusters with the vehicle type.

| Notebook | Data | Problem | Colab |
|---|---|---|---|
| `ejemplo_ictus_clasificacion.ipynb` | Stroke (`stroke`) | Imbalanced binary classification | [Open](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_ictus_clasificacion.ipynb) |
| `ejemplo_vehiculos_multiclase.ipynb` | Vehicle silhouettes (`class`) | Multiclass classification (4 classes) | [Open](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_vehiculos_multiclase.ipynb) |
| `ejemplo_viviendas_regresion.ipynb` | California housing (`median_house_value`) | Regression | [Open](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/ejemplo_viviendas_regresion.ipynb) |

Thematic notebook (outside the process above, for now):

| Notebook | Contents | Colab |
|---|---|---|
| `04_componentes_principales_y_manifold.ipynb` | PCA, other component variants, manifold learning and multidimensional scaling (wines and distances between cities). | [Open](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/04_componentes_principales_y_manifold.ipynb) |

## Test datasets

| Dataset | File | Target | Type of problem |
|---|---|---|---|
| Stroke | `datos/kaggle_uci/healthcare-dataset-stroke-data.csv` | `stroke` | Imbalanced binary classification (4.9 % positives) |
| Vehicle silhouettes (Statlog) | `datos/kaggle_uci/vehicle.csv` | `class` | Multiclass classification: bus, opel, saab, van (846 cases, 18 numeric variables) |
| California housing | `datos/kaggle_uci/housing.csv` | `median_house_value` | Regression |
| Wines | `datos/kaggle_uci/Wine.csv` | `Class` | 3 cultivars, 13 chemical variables (dimensionality reduction) |

The full data catalogue is in `datos/catalogo.json`.
