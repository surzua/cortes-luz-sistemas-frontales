"""Reproducible builder for `app/data/bundle.json` from processed data and model artifacts."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "dataset_clean.csv"
PREDICTIONS_CSV = PROJECT_ROOT / "data" / "processed" / "predictions.csv"
METRICS_JSON = PROJECT_ROOT / "models" / "modeling_metrics.json"
MODELING_RESULT_JSON = PROJECT_ROOT / "models" / "04_modeling_result.json"
MANIFEST_JSON = PROJECT_ROOT / "data" / "02_data_manifest.json"
BUNDLE_META_JSON = PROJECT_ROOT / "app" / "data" / "bundle_meta.json"
BUNDLE_OUT_JSON = PROJECT_ROOT / "app" / "data" / "bundle.json"


def _parse_cell(raw: str | None) -> Any:
    if raw is None or raw == "":
        return None
    text = raw.strip()
    if not text:
        return None
    if len(text) > 1 and text[0] == "0" and text[1].isdigit():
        return text
    try:
        num = float(text)
        return round(num, 4) if math.isfinite(num) else text
    except ValueError:
        return text


def _sample_preserving_categories(
    all_records: list[dict[str, Any]],
    *,
    category_column: str,
    max_records: int = 10_000,
) -> list[dict[str, Any]]:
    if len(all_records) <= max_records or not category_column:
        return all_records[:max_records]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in all_records:
        key = str(row.get(category_column) or "")
        by_cat.setdefault(key, []).append(row)
    queues = {cat: list(reversed(rows)) for cat, rows in by_cat.items()}
    cats = sorted(queues.keys())
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < max_records:
        added_any = False
        for cat in cats:
            q = queues[cat]
            if depth < len(q):
                selected.append(q[depth])
                added_any = True
                if len(selected) >= max_records:
                    break
        if not added_any:
            break
        depth += 1
    return selected


def _compute_rankings(
    all_records: list[dict[str, Any]],
    *,
    columns: list[str],
    category_column: str,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    if not category_column or not all_records:
        return {}
    rankings: dict[str, list[dict[str, Any]]] = {}
    for col in columns:
        if col.strip().lower() in {"year", "anio", "año"}:
            continue
        buckets: dict[str, list[float]] = {}
        for row in all_records:
            cat = row.get(category_column)
            val = row.get(col)
            if cat and isinstance(val, (int, float)) and math.isfinite(val):
                buckets.setdefault(str(cat), []).append(float(val))
        if len(buckets) < 2:
            continue
        ranked = [
            {"name": name, "avg": round(sum(vals) / len(vals), 4), "count": len(vals)}
            for name, vals in buckets.items()
        ]
        ranked.sort(key=lambda item: float(item["avg"]), reverse=True)
        rankings[col] = ranked[:top_n]
    return rankings


def build_bundle(
    root: Path = PROJECT_ROOT,
    *,
    max_records: int = 10_000,
    max_predictions: int = 1000,
) -> dict[str, Any]:
    """Deterministically rebuild `app/data/bundle.json` from repo CSV/JSON artifacts."""
    clean_csv = root / "data" / "processed" / "dataset_clean.csv"
    pred_csv = root / "data" / "processed" / "predictions.csv"
    meta_path = root / "app" / "data" / "bundle_meta.json"
    metrics_path = root / "models" / "modeling_metrics.json"
    modeling_path = root / "models" / "04_modeling_result.json"
    manifest_path = root / "data" / "02_data_manifest.json"
    out_path = root / "app" / "data" / "bundle.json"

    meta: dict[str, Any] = (
        json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    )
    metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.is_file()
        else (
            json.loads(modeling_path.read_text(encoding="utf-8"))
            if modeling_path.is_file()
            else {}
        )
    )
    manifest: dict[str, Any] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    )

    all_records: list[dict[str, Any]] = []
    columns: list[str] = []
    category_column = ""
    if clean_csv.is_file():
        with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            columns = list(reader.fieldnames or [])
            for row in reader:
                all_records.append({k: _parse_cell(v) for k, v in row.items() if k})
        for col in columns:
            vals = [r.get(col) for r in all_records[:200] if r.get(col) is not None]
            if vals and all(isinstance(v, str) for v in vals):
                category_column = col
                break

    predictions: list[dict[str, Any]] = []
    if pred_csv.is_file():
        with pred_csv.open("r", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                if idx >= max_predictions:
                    break
                predictions.append({k: _parse_cell(v) for k, v in row.items() if k})

    unique_categories = (
        sorted({str(r[category_column]) for r in all_records if r.get(category_column)})
        if category_column
        else []
    )
    rankings = _compute_rankings(all_records, columns=columns, category_column=category_column)
    records = _sample_preserving_categories(
        all_records, category_column=category_column, max_records=max_records
    )

    sources = [
        {
            "source_name": vf.get("source_name", ""),
            "source_url": vf.get("source_url", ""),
            "row_count": vf.get("row_count", 0),
            "license": vf.get("license", "Open Data"),
            "sha256": vf.get("sha256", ""),
        }
        for vf in manifest.get("verified_files", [])
    ] or meta.get("sources", [])

    metadata = dict(meta.get("metadata") or {})
    metadata.update(
        {
            "row_count_clean": len(all_records) or metadata.get("row_count_clean", 0),
            "total_records_exported": len(records),
            "unique_category_count": len(unique_categories),
            "column_count": len(columns) or metadata.get("column_count", 0),
            "predictions_exported": len(predictions),
        }
    )

    bundle = {
        "metadata": metadata,
        "comparisons": metrics.get("comparisons") or meta.get("comparisons", []),
        "top_features": (metrics.get("top_features_or_shap") or meta.get("top_features", []))[:12],
        "limitations": meta.get("limitations", []),
        "sources": sources,
        "columns": columns,
        "column_labels": meta.get("column_labels", {}),
        "category_column": category_column,
        "categories": unique_categories,
        "precomputed_rankings": rankings,
        "predictions": predictions,
        "records": records,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(bundle, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return bundle


if __name__ == "__main__":
    result = build_bundle()
    print(
        f"Built app/data/bundle.json ({result['metadata']['total_records_exported']} records, "
        f"{result['metadata']['predictions_exported']} predictions)"
    )
