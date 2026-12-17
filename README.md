# Benchmark Internacional de Cortes Eléctricos en Empresas (OWID / Banco Mundial)

> **Comparación reproducible entre 155 países de la frecuencia mensual de interrupciones eléctricas en empresas y la brecha estructural de acceso eléctrico (2006–2023), con validación cruzada agrupada por país (`GroupKFold`) libre de fugas.**

[![CI](https://github.com/surzua/cortes-luz-sistemas-frontales/actions/workflows/ci.yml/badge.svg)](https://github.com/surzua/cortes-luz-sistemas-frontales/actions/workflows/ci.yml)
[![Explorador Interactivo](https://img.shields.io/badge/Demo_en_Vivo-Vercel-10b981?style=flat-square)](https://cortes-luz-sistemas-frontales.vercel.app/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-blue?style=flat-square)](LICENSE)

> **Nota sobre alcance y transparencia del repositorio:** Este repositorio conserva el slug `cortes-luz-sistemas-frontales` por estabilidad de enlaces, pero su alcance empírico real es un **benchmark internacional a nivel país** basado en datos abiertos verificados de **Our World in Data (OWID) / World Bank Enterprise Surveys**. **No contiene microdatos de sistemas frontales, comunas ni distribuidoras eléctricas de Chile** (para un estudio subnacional chileno sería necesario integrar registros oficiales de interrupciones de la SEC y meteorología de la DMC/ERA5).

---

## Resumen Ejecutivo

- **Dataset limpio y auditado:** `321` encuestas empresariales reales en `155` países (`2006–2023`), con `0 %` de valores nulos tras anclar el cruce a la variable objetivo y excluir agregados macro (`World`, grupos de ingreso y códigos `OWID_*`) así como el archivo regional duplicado (`r = 1.0`).
- **Hallazgo estadístico clave:** La población sin acceso a electricidad presenta una asociación monótona positiva y estadísticamente significativa con la frecuencia mensual de cortes en empresas (**Spearman $\rho = 0{,}6072$, $p < 0{,}001$**), mientras que el tiempo muestra una tendencia global descendente moderada (**Spearman $\rho = -0{,}2255$, $p < 0{,}001$**).
- **Resultados de modelado fuera de muestra (`GroupKFold`, $k = 5$ agrupado por país):**
  - **Baseline Honesto (`Global Median`):** `MAE = 5,0860` cortes/mes (`RMSE = 12,0294`, `R² = -0,1396`).
  - **Mejor Modelo (`HistGradientBoosting-MAE`):** **`MAE = 4,4682`** cortes/mes (**-12,15 %** de MAE respecto al baseline; `RMSE = 10,7772`, `R² = +0,0853`; prueba pareada de Wilcoxon sobre reducción de error absoluto fuera de muestra $p < 0{,}001$).
- **Contexto de Chile en esta fuente:** Chile cuenta únicamente con **2 encuestas** en el registro original del Banco Mundial: `2006` (`0,6` cortes/mes) y `2010` (`0,7` cortes/mes), muy por debajo de la mediana global (`1,60` cortes/mes; IC 95 % bootstrap `[1,30; 1,90]`).

---

## Comparación Honesta de Modelos (`GroupKFold`, $k = 5$ por país)

Ningún país aparece simultáneamente en entrenamiento y validación. Todo preprocesamiento (`SimpleImputer`, `log1p`, `StandardScaler`) se ajusta estrictamente dentro de cada fold mediante `sklearn.pipeline.Pipeline`.

| Modelo / Enfoque | Rol | MAE (cortes/mes) | RMSE | $R^2$ | Mejora MAE vs. Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| `Global Median (Baseline)` | Baseline Honesto | `5.0860` | `12.0294` | `-0.1396` | `0.00%` |
| `Log-Ridge (GroupKFold)` | Candidato | `4.6660` | `11.1108` | `+0.0278` | `-8.26%` |
| `RandomForest-MAE (GroupKFold)` | Candidato | `4.5124` | `10.6955` | `+0.0991` | `-11.28%` |
| **`HistGradientBoosting-MAE (GroupKFold)`** | **Ganador (OOF MAE)** | **`4.4682`** | **`10.7772`** | **`+0.0853`** | **`-12.15%`** |

### Importancia por Permutación Fuera de Muestra ($\Delta$ MAE)

Calculada promediando `permutation_importance(..., scoring="neg_mean_absolute_error")` sobre los 5 folds de validación del modelo ganador:

1. `people_without_electricity` (Población sin electricidad): **`+1.2944`** cortes/mes de aumento en MAE al permutar.
2. `year` (Año de encuesta): **`+0.0354`** cortes/mes de aumento en MAE al permutar.

---

## Fuentes Abiertas Verificadas (SHA-256)

Todas las fuentes están fijadas en [data/02_data_manifest.json](data/02_data_manifest.json) y verificadas automáticamente en `tests/test_data_schema.py`:

| Archivo Local | Fuente (OWID / Banco Mundial) | Filas Crudas | Uso en `clean.py` | SHA-256 (prefijo) |
| --- | --- | ---: | --- | --- |
| `data/raw/owid_power_outages_in_firms_per_month.csv` | Power outages in firms in a typical month (`IC.ELC.OUTG`) | 324 | Tabla ancla del objetivo (`321` filas válidas tras excluir `OWID_KOS`) | `70f116dfdf35...` |
| `data/raw/owid_people_without_electricity_country.csv` | Number of people without access to electricity (países) | 7.140 | Predictor estructural (`people_without_electricity`) | `565a396c61e2...` |
| `data/raw/owid_number_without_electricity_by_region.csv` | Number of people without access to electricity (regiones/duplicado) | 5.675 | Conservado solo para integridad de manifiesto; excluido del merge por duplicación exacta (`r = 1.0`) | `879540e6b695...` |

---

## Reproducibilidad Extremo a Extremo

```bash
# 1. Crear entorno e instalar dependencias
make setup

# 2. Verificar fuentes crudas y reconstruir el panel limpio (321 filas, 155 países)
make data

# 3. Entrenar modelos GroupKFold(5), validar métricas y reconstruir app/data/bundle.json
make train

# 4. Ejecutar linter (ruff) y suite completa de tests (pytest)
make lint
make test

# 5. Levantar el explorador web interactivo localmente en http://localhost:8000
make app
```

---

## Estructura del Repositorio

```text
├── app/                         # Explorador estático publicado en Vercel
│   ├── index.html               # Interfaz responsiva (escritorio + tarjetas móviles)
│   ├── app.js                   # Gráficos SVG (ranking, predicción vs. real) y filtro CSV
│   ├── vercel.json              # Configuración de despliegue estático
│   └── data/
│       ├── bundle_meta.json     # Metadatos editoriales y etiquetas de columnas
│       ├── app_spec.json        # Especificación declarativa de la app
│       └── bundle.json          # Artefacto generado por `python -m src.app.build_bundle`
├── data/
│   ├── 02_data_manifest.json    # Manifiesto criptográfico SHA-256 de fuentes crudas
│   ├── README.md                # Notas de procedencia y exclusiones
│   ├── raw/                     # CSVs originales de OWID (sin modificar)
│   └── processed/               # `dataset_clean.csv`, `eda_summary.json`, `predictions.csv`
├── docs/
│   ├── DATA_DICTIONARY.md       # Diccionario fiel a `src/data/clean.py` y unidades reales
│   ├── MODEL_CARD.md            # Ficha técnica del modelo, pruebas y limitaciones
│   └── LAUNCH_KIT.md            # Notas de publicación con enlaces canónicos
├── models/                      # `best_model.joblib`, `modeling_metrics.json`, `04/05_*.json`
├── src/
│   ├── data/                    # `fetch.py`, `clean.py`
│   ├── features/                # `build_features.py` (preprocesador unfitted)
│   ├── models/                  # `train.py`, `evaluate.py`, `inference.py`
│   └── app/                     # `build_bundle.py` (reconstruye `app/data/bundle.json`)
├── tests/                       # Pruebas de esquema/SHA-256, modelado y bundle web
├── Makefile
└── pyproject.toml
```

---

## Limitaciones Principales

1. **Alcance geográfico y temático:** Los datos miden cortes eléctricos en empresas a nivel país (World Bank Enterprise Surveys), no eventos meteorológicos, sistemas frontales ni desempeño de distribuidoras o comunas chilenas.
2. **Poder explicativo moderado ($R^2 = +0{,}0853$):** Con solo 2 variables estructurales disponibles en la fuente (`people_without_electricity` y `year`), el modelo es útil como benchmark comparativo entre países, no como predictor operativo de corto plazo.
3. **Baja cobertura temporal para Chile:** Solo existen observaciones para `2006` y `2010`, por lo que cualquier evaluación posterior requiere fuentes nacionales (SEC / CNE / DMC).

---

## Enlaces

- **App interactiva:** https://cortes-luz-sistemas-frontales.vercel.app/
- **Diccionario de datos:** [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)
- **Model Card:** [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Licencia:** [MIT](LICENSE)
