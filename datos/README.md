# Example data sets

This folder holds the ML4legos example data. **It is not part of the PyPI package**: the library downloads them on demand with `ml4legos.datos.cargar("name")`.

| Size | Where it is stored |
| --- | --- |
| Less than 50 MB | Here, in `datos/` |
| From 50 MB to 2 GiB | As an asset of a repository Release (compressed, preferably Parquet) |
| More than 2 GiB | On Zenodo, with a DOI; the catalogue stores the URL |

Git LFS is not used: GitHub's free plan limits downloads to 10 GiB per month.

`catalogo.json` describes each data set (name, task, description, source, licence, URL, size, SHA-256). After adding or changing files: `python herramientas/actualizar_catalogo.py`.

- `propios/`: data sets built for teaching (repository licence).
- `kaggle_uci/`: third-party data sets. **Before making the repository public, the licence of each one must be reviewed** (`licencia` = `POR REVISAR`). `FUENTES.md` collects descriptions and source links.
