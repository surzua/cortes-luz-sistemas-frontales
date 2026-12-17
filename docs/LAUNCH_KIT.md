# Kit de Publicación — Benchmark Internacional de Cortes Eléctricos en Empresas

## Enlaces Canónicos

- **Explorador Web Interactivo (Vercel):** https://cortes-luz-sistemas-frontales.vercel.app/
- **Repositorio de Código y Metodología (GitHub):** https://github.com/surzua/cortes-luz-sistemas-frontales

---

## Resumen para LinkedIn / Portafolio (Honesto y Verificable)

> **¿Cómo se relaciona la brecha de acceso eléctrico con los cortes de luz que enfrentan las empresas alrededor del mundo?**
>
> Publicamos un benchmark internacional 100 % reproducible construido sobre datos abiertos verificados con SHA-256 de **Our World in Data / World Bank Enterprise Surveys** (`321` encuestas en `155` países, `2006–2023`):
>
> - **Higiene de datos:** Panel anclado a la variable objetivo (`0 %` nulos), sin agregados macro (`World` / `OWID_*`) ni columnas colineales duplicadas.
> - **Validación sin fugas (`GroupKFold`, $k = 5$ agrupado por país):** `HistGradientBoosting-MAE` reduce el MAE fuera de muestra en **12,15 %** frente al baseline de Mediana Global (`4,4682` vs. `5,0860` cortes/mes; Wilcoxon $p < 0{,}001$).
> - **Transparencia metodológica:** Reportamos abiertamente las limitaciones del conjunto (`R² = +0,0853`, cobertura limitada a 2006 y 2010 para Chile, y ausencia de datos comunales o meteorológicos chilenos).
>
> Explora los datos, rankings interactivos y gráfico de predicción vs. observado aquí: https://cortes-luz-sistemas-frontales.vercel.app/  
> Código fuente, tests y pipeline reproducible: https://github.com/surzua/cortes-luz-sistemas-frontales
