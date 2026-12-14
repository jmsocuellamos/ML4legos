# Descriptive analysis

Exploratory analysis of the DataFrame with respect to its target variable. Module `ml4legos.eda`.

!!! warning "Variable types"
    Set the types before calling `dea_df`: numeric variables with a numeric type and factors with
    `.astype("category")` (`object`, `string` and `bool` are also accepted). A variable coded 0/1 that is
    a factor must be converted to `category`.

| Target | Predictor | Tables and tests | Plot (target on the y axis) |
|---|---|---|---|
| factor | — | Frequencies and percentages, with missing values | Bars with count and % |
| numeric | — | Mean, median, SD, quartiles, skewness... | Histogram + density + box |
| numeric | numeric | Pearson and Spearman | Scatter plot with fitted line |
| numeric | factor | Summary by level, ANOVA, Kruskal-Wallis | Vertical boxes |
| factor | numeric | Summary by level, ANOVA, Kruskal-Wallis | Horizontal boxes |
| factor | factor | Contingency table with row %, chi-square, Cramér's V | 100 % stacked bars and heatmap in shades of blue |

The box plots show only the box (quartiles), the whiskers, the **median** (line) and the
**mean** (diamond), without the points of the observations or the outliers. The number of outliers of a numeric
target appears in its summary table.

::: ml4legos.eda.dea_df

::: ml4legos.eda.EDAReport

::: ml4legos.eda.Relation

::: ml4legos.eda.is_factor

::: ml4legos.eda.is_numeric
