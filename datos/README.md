# Conjuntos de datos de ejemplo

Esta carpeta guarda los datos de ejemplo de ML4legos. **No forma parte del paquete de PyPI**: la librería los descarga bajo demanda con `ml4legos.datos.cargar("nombre")`.

| Tamaño | Dónde se guarda |
| --- | --- |
| Menos de 50 MB | Aquí, en `datos/` |
| De 50 MB a 2 GiB | Como asset de una Release del repositorio (comprimido, preferiblemente Parquet) |
| Más de 2 GiB | En Zenodo, con DOI; el catálogo guarda la URL |

No se usa Git LFS: el plan gratuito de GitHub limita la descarga a 10 GiB al mes.

`catalogo.json` describe cada conjunto (nombre, tarea, descripción, fuente, licencia, URL, tamaño, SHA-256). Tras añadir o cambiar ficheros: `python herramientas/actualizar_catalogo.py`.

- `propios/`: conjuntos elaborados para docencia (licencia del repositorio).
- `kaggle_uci/`: conjuntos de terceros. **Antes de hacer público el repositorio hay que revisar la licencia de cada uno** (`licencia` = `POR REVISAR`). `FUENTES.md` recoge descripciones y enlaces de origen.
