# Installation

ML4legos needs **Python 3.11 or later**. It installs its dependencies (numpy, pandas, scipy,
scikit-learn and matplotlib) automatically.

## In Google Colab or with pip

ML4legos is published on [PyPI](https://pypi.org/project/ML4legos/):

```python
!pip install ML4legos          # in Colab
```

```bash
pip install ML4legos           # on your computer
```

To install the latest development version, straight from GitHub:

```bash
pip install git+https://github.com/jmsocuellamos/ML4legos.git
```

The example data are read directly from the repository, for example:

```python
import pandas as pd
DATA = "https://raw.githubusercontent.com/jmsocuellamos/ML4legos/main/datos/kaggle_uci"
stroke = pd.read_csv(f"{DATA}/healthcare-dataset-stroke-data.csv")
```

## On your computer, for development

```bash
git clone https://github.com/jmsocuellamos/ML4legos.git
cd ML4legos
python -m venv .venv && source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # checks that everything works
```

## Optional extras

| Extra | Installs | For |
|---|---|---|
| `boosting` | xgboost, lightgbm, catboost | *boosting* models in `compare_models` and `cv_models` |
| `manifold` | umap-learn | UMAP in dimensionality reduction |
| `timeseries` | statsmodels | ETS and ARIMA models for time series |
| `tuning` | optuna | Bayesian search in `optimize_model` (`method="bayes"`) |
| `explain` | shap | Shapley values (`shapley_values`) |
| `balance` | imbalanced-learn | resampling of the classes (`balance=` in `model_train`, `compare_models` and `cv_models`) |
| `all` | all of the above | |
| `docs` | mkdocs-material, mkdocstrings | building this documentation |

`draw_tree` draws the trees with [Graphviz](https://graphviz.org) if it is installed (it is in Google
Colab) and with matplotlib if it is not.

For example: `pip install "ML4legos[boosting,timeseries]"`.
