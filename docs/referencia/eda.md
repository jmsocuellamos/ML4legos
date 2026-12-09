# Análisis descriptivo

Análisis exploratorio del DataFrame respecto de su variable objetivo. Módulo `ml4legos.eda`.

!!! warning "Tipos de las variables"
    Asigna los tipos antes de llamar a `dea_df`: numéricas con tipo numérico y factores con
    `.astype("category")` (también valen `object`, `string` y `bool`). Una variable codificada 0/1 que es
    un factor debe convertirse a `category`.

| Target | Predictora | Tablas y contrastes | Gráfico (target en el eje y) |
|---|---|---|---|
| factor | — | Frecuencias y porcentajes, con perdidos | Barras con número y % |
| numérico | — | Media, mediana, DT, cuartiles, asimetría... | Histograma + densidad + cajas |
| numérico | numérica | Pearson y Spearman | Dispersión con recta ajustada |
| numérico | factor | Resumen por nivel, ANOVA, Kruskal-Wallis | Cajas verticales |
| factor | numérica | Resumen por nivel, ANOVA, Kruskal-Wallis | Cajas horizontales |
| factor | factor | Contingencia con % de fila, ji-cuadrado, V de Cramer | Barras apiladas al 100 % y mapa de calor en tonos azules |

Los diagramas de cajas muestran solo la caja (cuartiles), los bigotes, la **mediana** (línea) y la
**media** (rombo), sin los puntos de las observaciones ni los atípicos. El número de atípicos del target
numérico aparece en su tabla resumen.

::: ml4legos.eda.dea_df

::: ml4legos.eda.EDAReport

::: ml4legos.eda.Relation

::: ml4legos.eda.is_factor

::: ml4legos.eda.is_numeric
