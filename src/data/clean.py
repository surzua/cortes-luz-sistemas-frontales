"""Clean and curate OWID / World Bank firm power outage & electricity access country panel."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

MACRO_AGGREGATE_ENTITIES: frozenset[str] = frozenset(
    {
        "world",
        "oecd",
        "oecd members",
        "high-income countries",
        "low-income countries",
        "upper-middle-income countries",
        "lower-middle-income countries",
        "sub-saharan africa (wb)",
        "european union (27)",
        "latin america and caribbean (wb)",
        "east asia and pacific (wb)",
        "south asia (wb)",
        "middle east and north africa (wb)",
        "north america (wb)",
        "europe and central asia (wb)",
        "africa",
        "asia",
        "europe",
        "north america",
        "south america",
        "oceania",
    }
)


def snake_case(name: str) -> str:
    """Normalize a column name to strict ASCII snake_case."""
    step1 = re.sub(r"(?<!^)(?=[A-Z])", "_", name.strip())
    step2 = re.sub(r"[^a-zA-Z0-9]+", "_", step1)
    return step2.strip("_").lower()


def _convert_to_native(obj: Any) -> Any:
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_convert_to_native(v) for v in obj]
    return obj


def clean_dataset() -> pd.DataFrame:
    """Build a clean, country-only panel anchored on observed firm power outages.

    Notes on data hygiene:
    - Excludes `owid_number_without_electricity_by_region.csv` from the merge because it
      exports the exact same indicator (`eg_elc_accs_zs_without_number`, r=1.0000) as
      `owid_people_without_electricity_country.csv`.
    - Filters out hierarchical macro aggregates (`World`, income groups, and `OWID_*` codes)
      so countries are never mixed with global or regional totals.
    - Uses a left merge anchored to observed firm outage surveys (`ic_elc_outg.notna()`)
      instead of an inflated outer merge that leaves 95.5% missing values in the target.
    """
    outages_df = pd.read_csv(
        RAW_DIR / "owid_power_outages_in_firms_per_month.csv", encoding="utf-8"
    )
    access_df = pd.read_csv(
        RAW_DIR / "owid_people_without_electricity_country.csv", encoding="utf-8"
    )

    outages_df.columns = [snake_case(c) for c in outages_df.columns]
    access_df.columns = [snake_case(c) for c in access_df.columns]

    access_df = access_df.rename(
        columns={"eg_elc_accs_zs_without_number": "people_without_electricity"}
    )

    # Filter out macro aggregates and OWID_* non-ISO codes on both tables
    for frame in (outages_df, access_df):
        frame["entity"] = frame["entity"].astype(str).str.strip()
        frame["code"] = frame["code"].fillna("").astype(str).str.strip()
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")

    def _is_valid_country_row(frame: pd.DataFrame) -> pd.Series:
        code_ok = (frame["code"].str.len() == 3) & (~frame["code"].str.startswith("OWID_"))
        entity_ok = ~frame["entity"].str.lower().isin(MACRO_AGGREGATE_ENTITIES)
        return code_ok & entity_ok

    outages_df = outages_df[_is_valid_country_row(outages_df)].copy()
    access_df = access_df[_is_valid_country_row(access_df)].copy()

    outages_df["ic_elc_outg"] = pd.to_numeric(outages_df["ic_elc_outg"], errors="coerce")
    access_df["people_without_electricity"] = pd.to_numeric(
        access_df["people_without_electricity"], errors="coerce"
    )

    # Anchor strictly on observed firm outage records (0% target missingness)
    outages_df = outages_df.dropna(subset=["ic_elc_outg", "year"])
    access_df = access_df[["entity", "code", "year", "people_without_electricity"]].drop_duplicates(
        subset=["entity", "code", "year"]
    )

    df = outages_df.merge(access_df, on=["entity", "code", "year"], how="left")
    df["year"] = df["year"].astype(int)
    df = df.sort_values(["entity", "year"]).reset_index(drop=True)
    return df[["entity", "code", "year", "ic_elc_outg", "people_without_electricity"]]


def compute_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute honest, deterministic EDA metrics over the clean country panel."""
    row_count_clean = int(df.shape[0])
    column_count = int(df.shape[1])
    years = df["year"].dropna()
    temporal_coverage = f"{int(years.min())}-{int(years.max())}" if not years.empty else None
    missingness_summary = {c: round(float(df[c].isna().mean()), 4) for c in df.columns}

    outlier_notes: list[str] = []
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col == "year":
            continue
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        upper = q3 + 1.5 * iqr
        lower = q1 - 1.5 * iqr
        n_out = int(((df[col] < lower) | (df[col] > upper)).sum())
        if n_out > 0:
            outlier_notes.append(
                f"{col}: {n_out} observaciones fuera del rango IQR [{lower:.2f}, {upper:.2f}] "
                f"(máximo observado: {float(df[col].max()):,.2f})."
            )

    outages = df["ic_elc_outg"]
    chile_rows = df[df["code"] == "CHL"].sort_values("year")
    chile_note = (
        "Chile registra únicamente "
        + ", ".join(f"{int(r.year)}: {r.ic_elc_outg:.1f}" for r in chile_rows.itertuples())
        + " cortes/mes (muy por debajo de la mediana global de "
        f"{float(outages.median()):.2f})."
        if not chile_rows.empty
        else "Sin registros para Chile en el panel."
    )

    spearman_r = float(df["ic_elc_outg"].corr(df["people_without_electricity"], method="spearman"))
    preliminary_findings = [
        (
            f"El panel limpio reúne {row_count_clean} encuestas reales en {df['entity'].nunique()} "
            f"países ({temporal_coverage}), con 0% de nulos en la variable objetivo."
        ),
        (
            f"La distribución es fuertemente asimétrica a la derecha: mediana global de "
            f"{float(outages.median()):.2f} cortes/mes frente a una media de {float(outages.mean()):.2f} "
            f"(máximo: {float(outages.max()):.1f} cortes/mes)."
        ),
        chile_note,
        (
            f"Correlación de Spearman entre población sin acceso eléctrico e interrupciones en empresas: "
            f"rho = {spearman_r:.3f}."
        ),
    ]

    columns: list[dict[str, Any]] = []
    for col in df.columns:
        stats_obj: dict[str, Any] | None = None
        if col in numeric_cols:
            if col == "year":
                stats_obj = {"min": int(df[col].min()), "max": int(df[col].max())}
            else:
                stats_obj = {
                    "min": round(float(df[col].min()), 4),
                    "median": round(float(df[col].median()), 4),
                    "mean": round(float(df[col].mean()), 4),
                    "max": round(float(df[col].max()), 4),
                }
        columns.append(
            {
                "name": col,
                "dtype": str(df[col].dtype),
                "missing_pct": round(float(df[col].isna().mean()), 4),
                "n_unique": int(df[col].nunique(dropna=True)),
                "sample_values": df[col].dropna().head(3).tolist(),
                "stats": stats_obj,
            }
        )

    return _convert_to_native(
        {
            "row_count_clean": row_count_clean,
            "effective_target_rows": int(df["ic_elc_outg"].notna().sum()),
            "column_count": column_count,
            "temporal_coverage": temporal_coverage,
            "missingness_summary": missingness_summary,
            "outlier_notes": outlier_notes,
            "preliminary_findings": preliminary_findings,
            "columns": columns,
        }
    )


def run_cleaning_pipeline() -> pd.DataFrame:
    df = clean_dataset()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DIR / "dataset_clean.csv", index=False)
    summary = compute_eda(df)
    (PROCESSED_DIR / "eda_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return df


if __name__ == "__main__":
    cleaned = run_cleaning_pipeline()
    print(f"Cleaned dataset: {len(cleaned)} rows x {len(cleaned.columns)} cols")
