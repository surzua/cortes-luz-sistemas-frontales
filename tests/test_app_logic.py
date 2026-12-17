"""Non-trivial tests for Vercel static web bundle (cortes-luz-sistemas-frontales)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.app.build_bundle import build_bundle

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "app"


def test_vercel_required_static_files_exist() -> None:
    for rel in ("index.html", "app.js", "vercel.json", "data/bundle.json", "data/bundle_meta.json"):
        target = APP_DIR / rel
        assert target.is_file(), f"Missing static asset: {rel}"
        assert target.stat().st_size > 20


def test_vercel_config_is_valid_json() -> None:
    cfg = json.loads((APP_DIR / "vercel.json").read_text(encoding="utf-8"))
    assert isinstance(cfg, dict)
    assert cfg.get("cleanUrls") is True


def test_vercel_precomputed_bundle_schema_and_provenance() -> None:
    bundle = json.loads((APP_DIR / "data" / "bundle.json").read_text(encoding="utf-8"))
    assert bundle["metadata"]["project_slug"] == "cortes-luz-sistemas-frontales"
    assert len(bundle["comparisons"]) >= 2
    assert len(bundle["sources"]) >= 1
    assert all(len(src["sha256"]) == 64 for src in bundle["sources"])
    assert len(bundle["records"]) == 321
    assert len(bundle["predictions"]) == 321


def test_vercel_bundle_preserves_full_category_coverage() -> None:
    bundle = json.loads((APP_DIR / "data" / "bundle.json").read_text(encoding="utf-8"))
    cat_col = bundle.get("category_column")
    clean_csv = ROOT / "data" / "processed" / "dataset_clean.csv"
    with clean_csv.open("r", encoding="utf-8", errors="replace") as fh:
        expected_cats = {row[cat_col] for row in csv.DictReader(fh) if row.get(cat_col)}
    exported_cats = {str(r[cat_col]) for r in bundle["records"] if r.get(cat_col)}
    assert exported_cats == expected_cats, (
        f"Category truncation detected: exported {len(exported_cats)} of {len(expected_cats)} entities."
    )


def test_build_bundle_is_reproducible() -> None:
    """Verify `build_bundle` produces a consistent schema matching on-disk bundle.json."""
    rebuilt = build_bundle(ROOT)
    on_disk = json.loads((APP_DIR / "data" / "bundle.json").read_text(encoding="utf-8"))
    assert len(rebuilt["records"]) == len(on_disk["records"]) == 321
    assert len(rebuilt["predictions"]) == len(on_disk["predictions"]) == 321
    assert len(rebuilt["comparisons"]) == len(on_disk["comparisons"])
    assert rebuilt["metadata"]["best_model_name"] == on_disk["metadata"]["best_model_name"]
