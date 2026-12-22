# Class balancing and threshold

When one class is much smaller than the others, a model can be very accurate and still miss almost all of
its cases. There are four ways to correct it:

| Way | How | What it changes |
|---|---|---|
| Class weights | `class_weight=True` (binary, the default) or `"balanced"` | the fit: each case weighs according to its class |
| Resampling | `balance="smote"` | the training sample |
| Equal prior probabilities | `EqualPriorClassifier(model)` | the decision, not the fit; any number of classes |
| Threshold | `cv_threshold` | the decision, binary only |

```python
from ml4legos import EqualPriorClassifier, cv_models, cv_threshold, list_balance_methods, model_train

list_balance_methods()                      # methods of imbalanced-learn available

plain = model_train(X, y, "ridge", preprocessor=prep, class_weight=False)
smote = model_train(X, y, "ridge", preprocessor=prep, balance="smote")
under = model_train(X, y, "ridge", preprocessor=prep, balance="rus")
cv_models(X, y, {"No balancing": plain, "SMOTE": smote, "Under-sampling": under},
          metric="Balanced Accuracy")
```

Resampling is a step of the pipeline placed after the preprocessing. In cross-validation only the
training part of each fold is resampled, and nothing is resampled when predicting: the metrics are always
those of the original data. `balance` also accepts an imbalanced-learn sampler, and it cannot be
combined with class weights, because the classes would be corrected twice. It needs the `balance`
extra (`pip install "ML4legos[balance]"`).

All these ways make the small class more likely, so the **probabilities are no longer calibrated**: they
overestimate the share of that class. [`calibration_curves`](curvas.md) shows it.

## Threshold by cross-validation

`cv_threshold` computes the metrics for each threshold on the held-out part of each fold, so the test
sample does not take part in the choice.

```python
t = cv_threshold(plain, X, y)                       # best Balanced Accuracy
t = cv_threshold(plain, X, y, criterion="equal")    # sensitivity = specificity
t.summary                                           # metrics with 0.5 and with the chosen threshold
evaluate_predict(plain, X, y, X_te, y_te, threshold=t.threshold)
```

## Equal prior probabilities

If the model gives the probabilities $p_k$ and the share of each class in the training sample is $\pi_k$,

$$
q_k = \frac{p_k / \pi_k}{\sum_j p_j / \pi_j}
$$

are the probabilities that it would give if all the classes were equally frequent. With two classes,
deciding with $q_k$ is the same as using the threshold $\pi_1$; with more classes, it plays the role of the
threshold.

## Reference

::: ml4legos.balancing.list_balance_methods

::: ml4legos.balancing.EqualPriorClassifier

::: ml4legos.thresholds.cv_threshold

::: ml4legos.thresholds.ThresholdResult
