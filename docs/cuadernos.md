# Cuadernos de ejemplo

Los cuadernos están en la carpeta `notebooks/` del repositorio y se abren directamente en Colab
; la primera celda de cada uno instala la librería.

| Cuaderno | Contenido | Colab |
|---|---|---|
| `01_instalacion_y_split_sample.ipynb` | Instalación, conjuntos de ejemplo (ictus y viviendas de California) y división con `split_sample`. | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/01_instalacion_y_split_sample.ipynb) |
| `02_analisis_descriptivo_dea_df.ipynb` | Análisis descriptivo completo con `dea_df` sobre los dos conjuntos. | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/02_analisis_descriptivo_dea_df.ipynb) |
| `03_preprocesado_preproces_df.ipynb` | Preprocesado con `preproces_df`: opciones por defecto, otras imputaciones, estandarizaciones y codificaciones, y uso del pipeline con un modelo. | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/03_preprocesado_preproces_df.ipynb) |
| `04_componentes_principales_y_manifold.ipynb` | PCA completo (varianza, nº de componentes, cargas, círculo de correlaciones, individuos, biplot), otras variantes de componentes, métodos manifold y escalado multidimensional (vinos y distancias entre ciudades). | [Abrir](https://colab.research.google.com/github/jmsocuellamos/ML4legos/blob/main/notebooks/04_componentes_principales_y_manifold.ipynb) |

## Conjuntos de datos de prueba

| Conjunto | Fichero | Objetivo | Tipo de problema |
|---|---|---|---|
| Ictus | `datos/kaggle_uci/healthcare-dataset-stroke-data.csv` | `stroke` | Clasificación binaria desequilibrada (4.9 % de positivos) |
| Viviendas de California | `datos/kaggle_uci/housing.csv` | `median_house_value` | Regresión |

El catálogo completo de datos está en `datos/catalogo.json`.

| Vinos | `datos/kaggle_uci/Wine.csv` | `Class` | 3 cultivares, 13 variables químicas (reducción de dimensión) |
