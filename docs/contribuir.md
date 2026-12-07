# Cómo añadir funciones

Cada función nueva entra en la librería con estos pasos, para que la ayuda esté siempre al día:

1. **Código** en el módulo que le corresponde de `src/ml4legos/` (o en uno nuevo).
2. **Descripción** (*docstring*) en castellano con este formato, que es el que lee la web:

    ```python
    def mi_funcion(df, target, seed=None):
        """Frase corta que dice qué hace.

        Explicación más larga si hace falta.

        Parameters
        ----------
        df
            Qué es y qué debe contener.
        target
            Nombre de la columna objetivo.
        seed
            Semilla para la reproducibilidad.

        Returns
        -------
        pd.DataFrame
            Qué devuelve.
        """
    ```

    Los títulos de sección (`Parameters`, `Returns`, `Attributes`) van en inglés porque los
    reconoce el generador; en la web aparecen traducidos.

3. **Exportarla** en `src/ml4legos/__init__.py` (import y `__all__`).
4. **Tests** en `tests/`.
5. **Documentación**: añadir `::: ml4legos.modulo.mi_funcion` a la página de
   `docs/referencia/` que corresponda (o crear una y añadirla a `nav` en `mkdocs.yml`), una fila en
   la tabla de `docs/referencia/index.md` y una entrada en `docs/novedades.md`.
6. Si tiene ejemplo, un cuaderno en `notebooks/` y una fila en `docs/cuadernos.md`.

Para ver la web en local: `pip install -e ".[docs]"` y `mkdocs serve`. Al subir los cambios a
`main`, GitHub la vuelve a publicar automáticamente.
