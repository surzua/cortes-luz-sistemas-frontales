# Datos — Procedencia e Integridad

Todos los archivos de `data/raw/` corresponden a descargas directas de **Our World in Data (OWID)** bajo licencia **CC BY 4.0**, fijadas con hashes criptográficos en [02_data_manifest.json](02_data_manifest.json).

## Archivos Crudos (`data/raw/`)

1. `owid_power_outages_in_firms_per_month.csv` (`324` filas): Variable objetivo `ic_elc_outg` (cortes eléctricos promedio por mes en empresas, World Bank Enterprise Surveys).
2. `owid_people_without_electricity_country.csv` (`7.140` filas): Predictor `eg_elc_accs_zs_without_number` renombrado a `people_without_electricity` en `src/data/clean.py`.
3. `owid_number_without_electricity_by_region.csv` (`5.675` filas): Conservado intacto en `data/raw/` para preservar la verificación SHA-256 del manifiesto, pero **excluido explícitamente del cruce en `src/data/clean.py`** porque replica exactamente la misma serie para países (`r = 1.0`).

## Archivos Procesados (`data/processed/`)

Regenerables en cualquier momento con `make data && make train`:

- `dataset_clean.csv`: `321` filas × `5` columnas (`155` países ISO-3, `2006–2023`, `0 %` nulos).
- `eda_summary.json`: Perfil estadístico estructurado verificado por `tests/test_data_schema.py`.
- `predictions.csv`: Predicciones fuera de muestra (`GroupKFold`, $k = 5$) del baseline (`baseline_pred`) y del modelo ganador (`predicted`) junto al valor real (`actual`).
