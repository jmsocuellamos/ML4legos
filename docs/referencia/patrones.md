# Patrones de predicción

Módulo `ml4legos.profiles`. Dos gráficos de radar para ver **cómo son los sujetos** a los que el modelo da
cada predicción:

- `predict_pattern`: el **patrón** de cada grupo de predicción. Un radar por grupo con el perfil mediano de
  los sujetos de test que caen en él, y barras con los factores.
- `predict_subject`: el perfil de **sujetos concretos** de test (al azar o elegidos), con su predicción y
  el grupo en el que caen, para compararlos con el patrón de ese grupo.

Sirven para cualquier modelo (simples, optimizados, con predictoras seleccionadas y combinaciones),
porque solo usan sus predicciones, y trabajan con las predictoras originales sin preprocesar.

Con el modelo que devuelve [`variable_selection`](seleccion.md) (el resultado o su `.model`) solo se
muestran las **predictoras seleccionadas**, y el título indica cuántas son. Así se pueden comparar los
patrones del modelo con todas las predictoras y con las seleccionadas:

```python
sel = variable_selection(modelo_opt, X_tr, y_tr)
predict_pattern(sel, X_te, X_tr)                    # radares solo con las seleccionadas
predict_subject(sel, X_te, X_tr, n=9, y_test=y_te)  # mismos sujetos (misma semilla) que con modelo_opt
```

```python
from ml4legos import predict_pattern, predict_subject

# patrón: un radar por grupo de predicción (rejilla de 2 columnas)
pat = predict_pattern(modelo, X_te, X_tr)          # en regresión, añadir y_train=y_tr
pat.groups                                         # sujetos de test en cada grupo
pat.numeric                                        # percentil mediano de cada numérica en cada grupo
pat.factors                                        # % de sujetos de cada grupo con cada nivel
pat.plot()

# sujetos: 9 sujetos de test al azar (rejilla de 3 columnas)
suj = predict_subject(modelo, X_te, X_tr, n=9, y_test=y_te)
suj = predict_subject(modelo, X_te, X_tr, subjects=[12, 345, 1020], y_test=y_te)  # sujetos elegidos
suj.subjects                                       # predicción, grupo y observado de cada sujeto
suj.percentiles                                    # percentil de cada numérica en cada sujeto
```

## Fundamento

### Grupos de predicción

Los sujetos de test se reparten en grupos según lo que predice el modelo:

| Problema | Grupos |
|---|---|
| Clasificación binaria | Cuatro tramos de la probabilidad de la clase positiva: [0, 0.25), [0.25, 0.5), [0.5, 0.75) y [0.75, 1] |
| Multiclase | La clase predicha |
| Regresión | Los cuartiles de la respuesta de entrenamiento (`y_train`); sin ella, los de las predicciones en `X_train` |

Con `bins` se pueden dar otros límites (de probabilidad o de predicción). Los grupos sin ningún sujeto de
test no se dibujan.

### Ejes del radar: percentiles

Las predictoras tienen escalas muy distintas, así que cada eje del radar es el **percentil** del valor
respecto a la muestra de **entrenamiento** (0-100). Un valor en el percentil 80 es mayor que el 80 % de los
valores con los que aprendió el modelo. El centro del radar es el mínimo y el borde, el máximo; el
percentil 50 (la mediana de entrenamiento) es el perfil "típico".

En `predict_pattern` la línea de cada grupo es la **mediana** de los percentiles de sus sujetos
(`stat="mean"` usa la media). La mediana es más robusta frente a sujetos extremos.

### Factores

Un factor codificado 0-1 no se lee bien en un radar: su "percentil" solo toma dos valores. Por eso los
factores se muestran aparte:

- en `predict_pattern`, en barras con el **porcentaje de sujetos** del grupo con cada nivel (en un factor
  de dos niveles solo se muestra el segundo, por ejemplo `hypertension = 1`);
- en `predict_subject`, escritos debajo del radar de cada sujeto (`gender = Male`, ...).

### Cómo leer los gráficos

- Comparando los radares de `predict_pattern` se ve qué predictoras **separan** los grupos: las que cambian
  mucho de un grupo a otro son las que el modelo asocia con la predicción. Es una lectura descriptiva y
  complementa a la [importancia y los valores de Shapley](importancia.md).
- En `predict_subject`, un sujeto cuyo perfil se parece poco al patrón de su grupo es un caso atípico para
  el modelo; si además el valor observado no coincide con la predicción, merece revisarse.
- Con pocas predictoras numéricas el radar es un polígono sencillo (con tres, un triángulo).

## Referencia

::: ml4legos.profiles.predict_pattern

::: ml4legos.profiles.PatternResult

::: ml4legos.profiles.predict_subject

::: ml4legos.profiles.SubjectResult
