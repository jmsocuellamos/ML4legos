# Instalación

ML4legos necesita **Python 3.11 o superior**. Instala sus dependencias (numpy, pandas, scipy,
scikit-learn y matplotlib) automáticamente.

## En Google Colab o con pip

El repositorio es público, así que se instala directamente desde GitHub:

```python
!pip install git+https://github.com/jmsocuellamos/ML4legos.git   # en Colab
```

```bash
pip install git+https://github.com/jmsocuellamos/ML4legos.git    # en tu ordenador
```

Los datos de ejemplo se leen directamente del repositorio, por ejemplo:

```python
import pandas as pd
DATOS = "https://raw.githubusercontent.com/jmsocuellamos/ML4legos/main/datos/kaggle_uci"
ictus = pd.read_csv(f"{DATOS}/healthcare-dataset-stroke-data.csv")
```

!!! note "Cuando esté en PyPI"
    Bastará con `pip install ml4legos`.

## En tu ordenador, para desarrollar

```bash
git clone https://github.com/jmsocuellamos/ML4legos.git
cd ML4legos
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                              # comprueba que todo funciona
```

## Extras opcionales

| Extra | Instala | Para |
|---|---|---|
| `boosting` | xgboost, lightgbm, catboost | modelos de *boosting* en `compare_models` y `cv_models` |
| `manifold` | umap-learn | UMAP en reducción de dimensión |
| `timeseries` | statsmodels | modelos ETS y ARIMA en series temporales |
| `tuning` | optuna | búsqueda bayesiana en `optimize_model` (`method="bayes"`) |
| `explain` | shap | valores de Shapley (`shapley_values`) |
| `all` | todo lo anterior | |
| `docs` | mkdocs-material, mkdocstrings | generar esta documentación |

Por ejemplo: `pip install -e ".[boosting,timeseries]"`.
