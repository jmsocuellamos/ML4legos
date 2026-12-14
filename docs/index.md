# ML4legos

**ML4legos** is a Python library for building *machine learning* models **piece by piece** on top of
[scikit-learn](https://scikit-learn.org), designed for teaching. It borrows ideas from PyCaret (comparing
many models with a single call, task workflows) without depending on PyCaret, and every piece is a
standard scikit-learn object (`Pipeline`, `ColumnTransformer`, estimators).

Tasks: classification, regression, clustering, dimensionality reduction (linear and *manifold learning*)
and time series.

## Typical workflow

The order of the example notebooks, with the functions of each step:

```python
import pandas as pd
from ml4legos import (dea_df, split_sample, preproces_df, compare_models, cv_models, model_train,
                      model_ensemble, optimize_model, prune_tree, predict_model, evaluate_predict,
                      variable_selection, variable_importance, shapley_values, predict_pattern,
                      predict_subject)

df = pd.read_csv("data.csv")
df["label"] = df["label"].astype("category")                 # 1. set the types
report = dea_df(df, target="label")                          # 2. descriptive analysis
train, test = split_sample(df, "label", train_size=0.8, seed=42)   # 3. split BEFORE preprocessing
r = preproces_df(train, test, "label")                       # 4. preprocessing (fitted on train only)
X_tr, y_tr = train.drop(columns="label"), train["label"]
X_te, y_te = test.drop(columns="label"), test["label"]

comp = compare_models(r.X_train, r.y_train)                  # 5. all the models on the 80 % train sample
cv = cv_models(X_tr, y_tr, preprocessor=r.pipeline, metric="Recall")   #    cross-validation

model = model_train(X_tr, y_tr, "gbc", preprocessor=r.pipeline)        # 6. train the chosen one
stacked = model_ensemble([model, "ridge", "svm_linear"], X_tr, y_tr,   #    or combine several
                         method="stacking", preprocessor=r.pipeline)
opt = optimize_model(model, X_tr, y_tr, method="random")     # 7. tune hyperparameters
tree = model_train(X_tr, y_tr, "dt", preprocessor=r.pipeline)
pruned = prune_tree(tree, X_tr, y_tr, rule="one_se")         #    cost-complexity pruning (trees)

pred = predict_model(opt, X_te, y_te)                        # 8. predict and evaluate on test
ev = evaluate_predict(opt, X_tr, y_tr, X_te, y_te)

sel = variable_selection(opt, X_tr, y_tr)                    # 9. predictor selection (RFE)
imp = variable_importance(opt)                               #    the model's own importance
sh = shapley_values(opt, X_te)                               #    Shapley values
pat = predict_pattern(opt, X_te, X_tr)                       # 10. prediction patterns (radar)
subj = predict_subject(opt, X_te, X_tr, n=9, y_test=y_te)
```

K-means or hierarchical clustering, without a response variable (the known class is only used for validation):

```python
from ml4legos import (Kmeans_selected_k, silhouette_plot, validate_clusters,
                      Hclust_selected_k, plot_dendrogram)

sk = Kmeans_selected_k(X, k_values=range(2, 11))   # elbow, silhouette, CH and DB by k; proposed k in sk.k
sil = silhouette_plot(X, k=sk.k)                   # silhouette of each observation by cluster
val = validate_clusters(y, sil.labels, X)          # matching, Accuracy/ARI/NMI and radar charts with CIs

# hierarchical clustering: same criteria, dendrogram, and the same silhouette and validation
hk = Hclust_selected_k(X, k_values=range(2, 11), linkage="ward")
den = plot_dendrogram(hk.models[hk.k], X)          # dendrogram cut at k clusters
val_h = validate_clusters(y, hk.labels[hk.k], X)
```

Or with the task workflow, which does the splitting and preprocessing internally:

```python
from ml4legos import Classification

clf = Classification(target="label", train_size=0.8, folds=5, seed=42).setup(df)
board = clf.compare_models(n_select=3)
```

## Principles

- **No information leakage**: first split, then fit the preprocessing on the training sample.
- **scikit-learn pieces**: everything the library returns can be used directly with scikit-learn.
- **No global state**: each function receives what it needs and returns a result.
- **English throughout**: function and parameter names, descriptions, messages, plots and this
  documentation are in English.

## Help inside Python

The whole reference on this website comes from the descriptions of the functions, which can also be seen in Python:

```python
from ml4legos import split_sample
help(split_sample)     # or split_sample? in Jupyter/Colab
```

## How to cite

If you use ML4legos in a project or your teaching, see [How to cite](citar.md).
