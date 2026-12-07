# Instalación

ML4legos necesita **Python 3.11 o superior**. Instala sus dependencias (numpy, pandas, scipy,
scikit-learn y matplotlib) automáticamente.

## En Google Colab

Mientras el repositorio sea privado, Colab necesita un token de GitHub de solo lectura:

1. En GitHub: *Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token*.
   Elige solo el repositorio `ML4legos` y el permiso **Contents: Read-only**.
2. En Colab: icono de la llave (*Secrets*) en la barra lateral, añade el secreto `GITHUB_TOKEN` con el
   token y activa *Notebook access*.
3. Ejecuta:

```python
from google.colab import userdata
token = userdata.get("GITHUB_TOKEN")
!git clone --depth 1 -q https://{token}@github.com/jmsocuellamos/ML4legos.git
!pip install -q ./ML4legos
```

La carpeta `ML4legos/datos/` contiene los conjuntos de datos de ejemplo.

!!! note "Cuando el repositorio sea público"
    Bastará con `!pip install git+https://github.com/jmsocuellamos/ML4legos`, y cuando esté en PyPI,
    con `pip install ml4legos`.

## En tu ordenador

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
| `boosting` | xgboost, lightgbm | modelos de *boosting* en `compare_models` |
| `manifold` | umap-learn | UMAP en reducción de dimensión |
| `timeseries` | statsmodels | modelos ETS y ARIMA en series temporales |
| `all` | todo lo anterior | |
| `docs` | mkdocs-material, mkdocstrings | generar esta documentación |

Por ejemplo: `pip install -e ".[boosting,timeseries]"`.
