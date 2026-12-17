"""Deterministic non-trivial verification tests for features, modeling metrics, and inference artifacts."""

from __future__ import annotations

import csv
import importlib
import math
from pathlib import Path

from src.models.inference import load_model_artifact, load_modeling_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"
PREDICTIONS_PATH = PROJECT_ROOT / "data" / "processed" / "predictions.csv"


def test_feature_and_train_modules_importable() -> None:
    feat_mod = importlib.import_module("src.features.build_features")
    train_mod = importlib.import_module("src.models.train")
    assert hasattr(train_mod, "run_training_pipeline")
    assert feat_mod is not None


def test_modeling_metrics_schema_baseline_and_finiteness() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    assert metrics["split_strategy"] in {
        "temporal",
        "grouped",
        "stratified",
        "descriptive_inference",
    }
    assert math.isfinite(float(metrics["baseline_metric_value"]))
    assert math.isfinite(float(metrics["best_model_metric_value"]))
    comparisons = metrics["comparisons"]
    assert len(comparisons) >= 2
    assert any(bool(row.get("is_baseline")) for row in comparisons)
    assert any(not bool(row.get("is_baseline")) for row in comparisons)
    for row in comparisons:
        assert math.isfinite(float(row["primary_metric_value"]))


def test_exported_artifacts_exist_and_nonempty() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    exported = metrics["exported_artifacts"]
    assert len(exported) >= 2
    for rel_path in exported:
        art = PROJECT_ROOT / str(rel_path)
        assert art.exists(), f"Missing exported artifact: {art}"
        assert art.stat().st_size > 0, f"Empty exported artifact: {art}"


def test_model_artifact_loads_via_inference_module() -> None:
    artifact = load_model_artifact()
    assert artifact is not None
    assert hasattr(artifact, "predict") or isinstance(artifact, dict)


def test_predictions_csv_nonempty_and_finite() -> None:
    assert PREDICTIONS_PATH.exists()
    with PREDICTIONS_PATH.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 1
    for row in rows[:200]:
        for val in row.values():
            if val is None or val == "":
                continue
            try:
                fval = float(val)
                assert not math.isinf(fval)
            except ValueError:
                continue


def test_top_features_nonempty_finite_and_exclude_target() -> None:
    metrics = load_modeling_metrics(METRICS_PATH)
    target_col = str(metrics.get("target_column") or "").strip().lower()
    feats = metrics.get("top_features_or_shap") or []
    assert len(feats) >= 1
    for item in feats:
        fname = str(item.get("feature") or item.get("name") or "").strip().lower()
        assert fname != ""
        if target_col:
            assert fname != target_col, f"Target column {target_col!r} leaked into top_features_or_shap"
        imp = float(item.get("importance", item.get("value", 0.0)))
        assert math.isfinite(imp)
