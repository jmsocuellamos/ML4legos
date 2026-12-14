# How to add functions

Each new function enters the library with these steps, so that the help is always up to date:

1. **Code** in the corresponding module of `src/ml4legos/` (or in a new one).
2. **Description** (*docstring*) in English with this format, which is the one the website reads:

    ```python
    def my_function(df, target, seed=None):
        """Short sentence that says what it does.

        Longer explanation if needed.

        Parameters
        ----------
        df
            What it is and what it must contain.
        target
            Name of the target column.
        seed
            Seed for reproducibility.

        Returns
        -------
        pd.DataFrame
            What it returns.
        """
    ```

    The section titles (`Parameters`, `Returns`, `Attributes`) must be written exactly like this
    because the generator recognises them.

3. **Export it** in `src/ml4legos/__init__.py` (import and `__all__`).
4. **Tests** in `tests/`.
5. **Documentation**: add `::: ml4legos.module.my_function` to the matching page of
   `docs/referencia/` (or create one and add it to `nav` in `mkdocs.yml`), a row in
   the table of `docs/referencia/index.md` and an entry in `docs/novedades.md`.
6. If it has an example, a notebook in `notebooks/` and a row in `docs/cuadernos.md`.

To view the website locally: `pip install -e ".[docs]"` and `mkdocs serve`. When the changes are pushed to
`main`, GitHub publishes it again automatically.
