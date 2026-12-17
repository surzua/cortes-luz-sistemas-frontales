"""Deterministic inference loader for saved model and metrics artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"


def load_model_artifact(model_path: Path = MODEL_PATH) -> Any:
    """Load the persisted model/pipeline artifact from disk."""
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model artifact: {model_path}")
    return joblib.load(model_path)


def load_modeling_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load `models/modeling_metrics.json`."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing modeling metrics file: {metrics_path}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def predict_records(records: Any, model_path: Path = MODEL_PATH) -> list[Any]:
    """Run deterministic predictions using the loaded model artifact (supports predict/predict_proba)."""
    artifact = load_model_artifact(model_path)
    if hasattr(artifact, "predict"):
        preds = artifact.predict(records)
        return preds.tolist() if hasattr(preds, "tolist") else list(preds)
    if isinstance(artifact, dict) and "model" in artifact and hasattr(artifact["model"], "predict"):
        preds = artifact["model"].predict(records)
        return preds.tolist() if hasattr(preds, "tolist") else list(preds)
    raise TypeError("Loaded artifact does not expose a `.predict(...)` method.")
