# Diccionario de Datos — `dataset_clean.csv`

Este diccionario está sincronizado directamente con `src/data/clean.py` y `data/processed/eda_summary.json`. Todas las unidades corresponden a las definiciones originales de **World Bank Enterprise Surveys** y **World Bank Sustainable Energy for All (SE4ALL)** publicadas por **Our World in Data (OWID)**.

---

## Resumen del Panel Limpio

- **Archivo:** `data/processed/dataset_clean.csv`
- **Filas limpias:** `321` observaciones válidas (`155` países con código ISO-3 estándar)
- **Columnas:** `5`
- **Cobertura temporal:** `2006–2023` (18 años con encuestas)
- **Valores nulos:** `0.0 %` en las 5 columnas

---

## Esquema de Columnas

| Columna | Etiqueta Humana | Tipo | Unidad Real | Nulos (%) | Valores Únicos | Rango / Resumen | Descripción |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `entity` | País | `string` | Nombre de país | `0.0%` | `155` | `Afghanistan` … `Zimbabwe` | Nombre estandarizado del país en Our World in Data (sin agregados macro). |
| `code` | Código ISO-3 | `string` | Código ISO 3166-1 alpha-3 | `0.0%` | `155` | `AFG` … `ZWE` | Código estándar de 3 letras; se excluyen filas con código vacío o prefijo `OWID_*`. |
| `year` | Año | `int64` | Año calendario | `0.0%` | `18` | `2006` – `2023` | Año de levantamiento de la encuesta empresarial del Banco Mundial. |
| `ic_elc_outg` | Cortes eléctricos en empresas | `float64` | **Cortes por mes** (promedio en empresas) | `0.0%` | `115` | Mín `0.00`, Mediana `1.60`, Media `5.70`, Máx `100.70` | **Variable objetivo.** Número promedio de interrupciones de suministro eléctrico sufridas por empresas en un mes típico (indicador Banco Mundial `IC.ELC.OUTG`). |
| `people_without_electricity` | Población sin electricidad | `float64` | **Personas** (conteo poblacional) | `0.0%` | `246` | Mín `0.00`, Mediana `376.917`, Media `6.261.925`, Máx `195.529.330` | **Predictor estructural.** Número estimado de habitantes sin acceso a electricidad en el país y año correspondientes (derivado de `eg_elc_accs_zs_without_number` en `owid_people_without_electricity_country.csv`). |

---

## Reglas Exactas de Limpieza (`src/data/clean.py`)

1. **Normalización de encabezados:** Conversión de encabezados de OWID a `snake_case` estricto (`entity`, `code`, `year`, `ic_elc_outg`, `people_without_electricity`).
2. **Anclaje en la variable objetivo:** Se parte exclusivamente de `data/raw/owid_power_outages_in_firms_per_month.csv` (`324` filas crudas) y se conservan solo filas con `ic_elc_outg` no nulo y finito (`>= 0`). Esto evita generar filas vacías (>95 % de nulos) provenientes de cruces externos (`outer join`).
3. **Exclusión de agregados macro y entidades no ISO-3:** Se filtran explícitamente agregados globales/regionales/de ingreso (`World`, `High-income countries`, etc.) y códigos `OWID_*` (en particular las `3` filas de `OWID_KOS`, Kosovo, que no tienen par estándar en el panel ISO-3), dejando `321` observaciones de `155` países.
4. **Eliminación de fuente redundante (`r = 1.0`):** `data/raw/owid_number_without_electricity_by_region.csv` contiene la misma métrica `eg_elc_accs_zs_without_number` que `owid_people_without_electricity_country.csv` sobre las filas de países (correlación de Pearson `r = 1.0`). Se excluye del cruce en `clean.py` para eliminar colinealidad perfecta, conservando el CSV crudo intacto para la verificación SHA-256 del manifiesto.
5. **Orden determinista y deduplicación:** Se eliminan duplicados por `(entity, year)` y se ordena por `(entity, year)` ascendente.

---

## Notas sobre Valores Extremos y Distribución

- `ic_elc_outg` presenta fuerte asimetría a la derecha (`37` observaciones sobre el límite superior IQR de `12.35` cortes/mes; máximo observado `100.7` cortes/mes). Por esta razón, la evaluación de modelado utiliza **MAE** (robusto a colas largas) y el baseline honesto es la **Mediana Global (`1.60` cortes/mes)** junto a transformaciones `log1p` dentro del `Pipeline`.
- `people_without_electricity` abarca varios órdenes de magnitud (`0` hasta `195.5` millones de personas; `35` valores sobre el límite IQR), por lo que recibe transformación `np.log1p` y estandarización dentro de cada fold en `src/features/build_features.py`.
- **Observaciones de Chile (`CHL`):** `2006` (`ic_elc_outg = 0.6`, `people_without_electricity = 99.055`) y `2010` (`ic_elc_outg = 0.7`, `people_without_electricity = 85.907`).
