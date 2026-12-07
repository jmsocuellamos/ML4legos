# Preprocesado

Imputación de valores perdidos, estandarización de las numéricas y codificación de los factores.
Módulo `ml4legos.preprocessing`.

- `preproces_df` preprocesa entrenamiento y test **en una llamada** y devuelve los datos ya
  transformados (`X_train, X_test, y_train, y_test`) y el pipeline ajustado.
- `make_preprocessor` y `build_preprocessor` devuelven el pipeline **sin ajustar**, para ponerlo delante
  de un modelo (por ejemplo en `compare_models`, donde se ajusta dentro de cada pliegue).

Las dos formas admiten las mismas opciones:

| Parámetro | Opciones (por defecto en negrita) |
|---|---|
| `numeric_imputation` | **`median`**, `mean`, `most_frequent`, `constant`, `knn`, `iterative`, `none` |
| `scaling` | **`standard`**, `minmax`, `maxabs`, `robust`, `quantile-uniform`, `quantile-normal`, `yeo-johnson`, `box-cox`, `none` |
| `categorical_imputation` | **`most_frequent`**, `constant`, `none` |
| `encoding` | **`onehot`**, `ordinal`, `target` |
| `onehot_drop` | **`first`**, `if_binary`, `None` |

::: ml4legos.preprocessing.preproces_df

::: ml4legos.preprocessing.PreprocessResult

::: ml4legos.preprocessing.make_preprocessor

::: ml4legos.preprocessing.build_preprocessor

::: ml4legos.preprocessing.numeric_pipeline

::: ml4legos.preprocessing.categorical_pipeline

::: ml4legos.preprocessing.infer_column_types
