# Model Card — Benchmark Internacional de Cortes Eléctricos en Empresas

## 1. Descripción del Modelo y Uso Previsto

- **Proyecto:** `cortes-luz-sistemas-frontales` (alcance real: benchmark internacional de cortes eléctricos empresariales OWID / Banco Mundial).
- **Tipo de tarea:** Regresión tabular supervisada con estructura de panel por país (`supervised_tabular`).
- **Variable objetivo:** `ic_elc_outg` — frecuencia promedio de interrupciones eléctricas en empresas durante un mes típico (cortes/mes).
- **Predictores (`2`):**
  - `people_without_electricity`: habitantes sin acceso a electricidad en el país/año (transformación `log1p` + `StandardScaler` dentro de `ColumnTransformer`).
  - `year`: año de la encuesta (`StandardScaler` dentro de `ColumnTransformer`).
- **Modelo ganador:** `HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, min_samples_leaf=15, random_state=42)` encapsulado en `sklearn.pipeline.Pipeline` y serializado en `models/best_model.joblib`.
- **Uso previsto:** Exploración comparativa y línea base empírica para contextualizar la confiabilidad eléctrica empresarial entre países frente a brechas estructurales de electrificación.
- **Usos fuera de alcance (prohibidos):** Pronóstico operativo de cortes residenciales en Chile, evaluación de impacto de sistemas frontales, atribución causal a empresas distribuidoras o planificación comunal de emergencias.

---

## 2. Estrategia de Validación y Auditoría Anti-Leakage

- **Esquema de partición:** `GroupKFold(n_splits=5)` agrupado por país (`entity`). Ningún país aparece simultáneamente en entrenamiento y validación, midiendo capacidad de generalización real hacia países no vistos.
- **Prevención de fugas:**
  - Todo el preprocesamiento (`SimpleImputer`, `FunctionTransformer(np.log1p)`, `StandardScaler`) se clona y ajusta exclusivamente dentro de cada fold de entrenamiento.
  - La importancia por permutación (`permutation_importance`, `n_repeats=20`, `scoring="neg_mean_absolute_error"`) se calcula estrictamente sobre los folds de validación fuera de muestra.
  - El ajuste final del `Pipeline` sobre las `321` observaciones se realiza únicamente **después** de concluir la evaluación OOF y generar `data/processed/predictions.csv`.
- **Auditoría determinista AST/estadística:** Aprobada con `0` hallazgos de leakage (`leakage_audit_passed = true`).

---

## 3. Métricas de Evaluación Fuera de Muestra (`n = 321`, `155` países)

| Modelo | Rol | MAE (↓ mejor) | RMSE (↓ mejor) | $R^2$ (↑ mejor) | $\Delta$ MAE vs. Baseline |
| --- | --- | ---: | ---: | ---: | ---: |
| `Global Median (Baseline)` | Baseline Honesto | `5.0860` | `12.0294` | `-0.1396` | `—` |
| `Log-Ridge (GroupKFold)` | Candidato | `4.6660` | `11.1108` | `+0.0278` | `-8.26%` |
| `RandomForest-MAE (GroupKFold)` | Candidato | `4.5124` | `10.6955` | `+0.0991` | `-11.28%` |
| **`HistGradientBoosting-MAE (GroupKFold)`** | **Ganador** | **`4.4682`** | **`10.7772`** | **`+0.0853`** | **`-12.15%`** |

### Pruebas Estadísticas Complementarias (No Degeneradas)

- **Asociación población sin electricidad vs. cortes en empresas:** Spearman $\rho = 0.6072$ ($p < 10^{-6}$).
- **Tendencia temporal (año vs. cortes en empresas):** Spearman $\rho = -0.2255$ ($p = 4.6 \times 10^{-5}$).
- **Reducción pareada de error absoluto OOF (`Global Median` vs. `HistGradientBoosting-MAE`):** Prueba de rangos con signo de Wilcoxon $W = 35008.5$, $p < 10^{-6}$.
- **Intervalos de confianza Bootstrap 95 % (`2.000` remuestras, semilla `42`):**
  - Mediana global de `ic_elc_outg`: `[1.3000, 1.9000]` cortes/mes.
  - Media global de `ic_elc_outg`: `[4.5723, 6.9531]` cortes/mes.

---

## 4. Importancia de Variables (Modelo Ganador)

Calculada por permutación fuera de muestra sobre el propio `HistGradientBoosting-MAE`:

| Variable | Etiqueta | Método | Importancia ($\Delta$ MAE) |
| --- | --- | --- | ---: |
| `people_without_electricity` | Población sin electricidad | `permutation_importance` | `1.294392` |
| `year` | Año de encuesta | `permutation_importance` | `0.035397` |

---

## 5. Limitaciones, Riesgos y Sesgos

1. **Variables omitidas relevantes:** La frecuencia de cortes empresariales depende también de la capacidad instalada, antigüedad de la red, generación hidroeléctrica/térmica, regulación tarifaria y conflictos locales, variables ausentes en este conjunto de 2 predictores. De ahí el $R^2$ moderado (`+0.0853`).
2. **Sesgo de cobertura de World Bank Enterprise Surveys:** Las encuestas se concentran desproporcionadamente en economías emergentes y en desarrollo, con periodicidad irregular (países como Chile tienen solo 2 observaciones, 2006 y 2010, mientras otros aparecen 4–5 veces).
3. **Asimetría extrema:** Países con crisis eléctricas severas (`> 40` cortes/mes) dominan el error cuadrático (`RMSE = 10.78`), por lo que la predicción individual para casos extremos tiene alta incertidumbre.
4. **No causalidad:** La fuerte correlación ($\rho = 0.61$) entre población sin electricidad y cortes empresariales refleja infraestructura eléctrica subdesarrollada compartida, no un efecto causal directo de una variable sobre la otra.
