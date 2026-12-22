# Predict and evaluate

Module `ml4legos.prediction`. It works with the basic model (`model_train`), the tuned one
(`optimize_model` or `model_train(..., params=...)`) and ensembles (`model_ensemble`).

## Predict: `predict_model`

```python
from ml4legos import predict_model

X_te, y_te = test.drop(columns="stroke"), test["stroke"]

pred = predict_model(model, X_te, y_te)    # test sample
pred.metrics                               # Train, Test and difference (Test - Train)
pred.predictions                           # Observed, Prediction and Prob <class>

predict_model(model, X_te.iloc[0].to_dict())         # profile of a new observation
predict_model(opt, X_te, y_te)                       # result of optimize_model
predict_model(model, X_te, y_te, threshold=0.6,      # binary: another threshold
              X_train=X_tr, y_train=y_tr)
```

The new data have the same columns as in training, unpreprocessed if the model includes
its own preprocessing (`preprocessor=` in `model_train`). Without `y` only the predictions are given.

## Evaluate: `evaluate_predict`

```python
ev = evaluate_predict(model, X_tr, y_tr, X_te, y_te, n_jobs=-1)
ev.metrics            # metrics on training and test
ev.confusion          # confusion matrix in % of each actual class (train and test)
ev.report             # classification report (train and test)
ev.learning_curve     # learning curve
ev.threshold_summary  # highlighted thresholds (binary)
ev.plot_confusion(); ev.plot_roc(); ev.plot_learning_curve(); ev.plot_thresholds()
```

| Output | Binary | Multiclass | Regression |
|---|---|---|---|
| Train/test comparison of metrics | yes | yes | yes |
| Confusion matrix in % (shades of blue), train and test | yes | yes | |
| Train/test classification report | yes | yes | |
| ROC curve (train and test) | yes | one per class, against the rest | |
| Probability given to the true class (`plot_true_class()`) | | yes | |
| Train-test learning curve | yes | yes | |
| Sensitivity-specificity curve by threshold | yes | | |

The learning curve trains the model with 10 %, 25 %, 50 %, 75 % and 100 % of the training
sample (`train_sizes=`), with `repeats=3` random subsamples of each size (seed 42), and
computes the metric (`learning_metric=`, by default Balanced Accuracy in classification and SMAPE in regression) on the subsample and on test.

## Theoretical background of the evaluation

**Training versus test.** The training metrics measure how well the model fits the data it has seen, and the test metrics, how well it **generalizes** to new data. The difference Test - Train estimates overfitting: if the model is much more accurate on training than on test, it has learned particularities of the sample that do not repeat. If both are similar and low, the model is too simple (underfitting). The test sample has not taken part in the selection or tuning of the model, so it gives an honest estimate of its performance.

**Confusion matrix.** It crosses the actual class (rows) with the predicted one (columns). Here it is given as a percentage of each actual class: each row adds up to 100 %, the diagonal is the percentage of correct predictions for each class (its recall) and off the diagonal one sees which class each one is confused with.

**Classification report.** For each class $k$, with $TP_k$ the cases of class $k$ correctly classified, $FP_k$ those of other classes assigned to $k$ and $FN_k$ those of class $k$ assigned to another one:

$$
\text{precision}_k = \frac{TP_k}{TP_k + FP_k}, \qquad \text{recall}_k = \frac{TP_k}{TP_k + FN_k}, \qquad F_1 = \frac{2\,\text{precision}_k\,\text{recall}_k}{\text{precision}_k + \text{recall}_k}.
$$

`support` is the number of cases of the class. `macro avg` averages the classes with the same weight and `weighted avg` weights them by their `support`. In binary classification, the recall of the positive class is the **sensitivity** and that of the negative class, the **specificity**.

**ROC curve** (in multiclass, one per class against the rest). The model gives each case a probability (or score) $\hat p$ of being positive, and it predicts positive if $\hat p \ge t$. As the threshold $t$ moves from 1 to 0, the ROC curve plots the true positive rate (sensitivity) against the false positive rate (1 - specificity). The area under the curve (AUC) is the probability that a random positive gets a higher score than a random negative: 0.5 is a random classifier and 1, a perfect one. It does not depend on the chosen threshold.

**Learning curve.** The model is trained with increasing subsamples of the training sample (10 %, 25 %, 50 %, 75 % and 100 %, several random repetitions with a fixed seed) and the metric is computed on that subsample and on test. If both curves converge to a high value, the model is fine. If a large gap remains, there is overfitting and more data (or a more regularized model) would help. If they converge to a low value, the model is too simple and more data will not fix it.

**Classification threshold** (binary only). By default the positive class is predicted if $\hat p \ge 0.5$, but the threshold can be changed: raising it lowers the sensitivity and raises the specificity, and lowering it does the opposite. The sensitivity-specificity curve helps choose it. The threshold where **sensitivity = specificity** and the one that maximizes the **Youden index**, $J(t) = \text{sensitivity}(t) + \text{specificity}(t) - 1$, which is the point of the ROC curve farthest from the diagonal, are highlighted. The threshold should be chosen according to the cost of each error (for stroke, missing a case is more serious than a false alarm) and, strictly speaking, with data other than the test data. Here it is computed on test for illustration; to choose it by cross-validation use [`cv_threshold`](equilibrado.md).

::: ml4legos.prediction.predict_model

::: ml4legos.prediction.PredictionResult

::: ml4legos.prediction.evaluate_predict

::: ml4legos.prediction.EvaluationReport
