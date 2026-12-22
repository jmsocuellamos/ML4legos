# Discriminant analysis

Tools to check, interpret and draw linear (LDA), quadratic (QDA) and regularized (RDA) discriminant
analysis. The models are in the catalogue as `"lda"`, `"qda"` and `"rda"`.

```python
from ml4legos import canonical_plot, check_discriminant, discriminant_contributions, model_train

check_discriminant(X, y)                    # Mardia and Box's M, with quantile-quantile plots
lda = model_train(X, y, "lda", preprocessor=prep)
canonical_plot(lda, X, y)                   # cases, centroids and arrows on LD1 and LD2
discriminant_contributions(lda)             # weight of each predictor in each function
rda = model_train(X, y, "rda", preprocessor=prep, params={"lam": 0.5, "gamma": 0.1})
```

## Theoretical background

**Assumptions.** All three assume that each class follows a multivariate normal distribution. LDA assumes
moreover that all the classes have the same covariance matrix, which makes the borders linear. Mardia's
test checks the normality (with the multivariate skewness and kurtosis) and Box's M test, the equality
of the covariances. With many cases they reject for irrelevant departures, and Box's M is very sensitive
to the lack of normality.

**Discriminant functions.** LDA looks for the directions $w$ that maximise the variance between classes
relative to the variance within them, $w^\top B w / w^\top W w$. There are at most $\min(p, K-1)$ of them.

**RDA** (Friedman, 1989). The covariance of each class is shrunk towards the pooled one and
towards a multiple of the identity:

$$
\hat\Sigma_k(\lambda) = (1-\lambda)\,\hat\Sigma_k + \lambda\,\hat\Sigma, \qquad
\hat\Sigma_k(\lambda,\gamma) = (1-\gamma)\,\hat\Sigma_k(\lambda) + \gamma\,\frac{\operatorname{tr}\hat\Sigma_k(\lambda)}{p}\,I .
$$

With $\lambda=0,\gamma=0$ it is QDA and with $\lambda=1,\gamma=0$ it is LDA.

### References

- Friedman, J. (1989). Regularized discriminant analysis. *Journal of the American Statistical
  Association*, 84, 165-175.
- Mardia, K. (1970). Measures of multivariate skewness and kurtosis with applications. *Biometrika*, 57, 519-530.
- Box, G. (1949). A general distribution theory for a class of likelihood criteria. *Biometrika*, 36, 317-346.

## Reference

::: ml4legos.discriminant.check_discriminant

::: ml4legos.discriminant.canonical_plot

::: ml4legos.discriminant.CanonicalResult

::: ml4legos.discriminant.discriminant_contributions

::: ml4legos._rda.RegularizedDiscriminantAnalysis
