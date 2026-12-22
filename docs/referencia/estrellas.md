# Star plots and model review

Star (radar) plots to describe the classes and what a model does with them, and two functions to
close an analysis: the table with all the models and the full review of one of them.

```python
from ml4legos import (actual_vs_predicted, class_profiles, coefficient_star, review_model,
                      summarize_models)

class_profiles(X_tr, y_tr)                 # what the cases of each class are like
actual_vs_predicted(model, X_te, y_te)     # actual class against class assigned by the model
coefficient_star(model)                    # weight of each predictor in a linear model
```

- In `class_profiles` and `actual_vs_predicted` each axis is a numeric predictor and the radius is the
  **percentile** of the group mean within the whole sample: 50 is the median, so that predictors with
  different units can be drawn together. If the model is good, the assigned group
  has the same shape as the actual one.
- In `coefficient_star` the radius is the squared coefficient as a percentage of the total, and the colour
  of the vertex is its sign: green, positive; red, negative. The predictors must be standardised.

## Compare several models: `summarize_models`

```python
summarize_models({"Basic": model, "Selected": sel, "Optimised": opt, "Threshold": (opt, 0.35)},
                 X_tr, y_tr, X_te, y_te)
```

## Full review of a model: `review_model`

A single call gives `evaluate_predict`, the star of coefficients (linear models), the permutation
importance and the comparison between actual and assigned classes (or the decision regions, with two predictors).
`shap=True` adds the Shapley values.

```python
rev = review_model(opt, X_tr, y_tr, X_te, y_te)
rev.metrics; rev.permutation.table
```

## Reference

::: ml4legos.stars.class_profiles

::: ml4legos.stars.actual_vs_predicted

::: ml4legos.stars.coefficient_star

::: ml4legos.summary.summarize_models

::: ml4legos.summary.review_model

::: ml4legos.summary.ModelReview

::: ml4legos._result.PlotResult
