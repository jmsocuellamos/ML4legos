# Preprocessing

Imputation of missing values, scaling of the numeric variables and encoding of the factors.
Module `ml4legos.preprocessing`.

- `preproces_df` preprocesses training and test **in one call** and returns the transformed data
  (`X_train, X_test, y_train, y_test`) and the fitted pipeline.
- `make_preprocessor` and `build_preprocessor` return the **unfitted** pipeline, to put it in front
  of a model (for example in `compare_models`, where it is fitted inside each fold).

Both accept the same options:

| Parameter | Options (default in bold) |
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
