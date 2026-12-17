"""Deterministic evaluation verifier for saved modeling metrics and artifacts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "models" / "modeling_metrics.json"


def load_and_validate_metrics(metrics_path: Path = METRICS_PATH) -> dict[str, Any]:
    """Load `models/modeling_metrics.json` and assert schema, finiteness, and artifact integrity."""
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing modeling metrics file: {metrics_path}")

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    required = [
        "split_strategy",
        "primary_metric_name",
        "baseline_metric_value",
        "best_model_name",
        "best_model_metric_value",
        "beats_baseline",
        "comparisons",
        "exported_artifacts",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"modeling_metrics.json missing required keys: {missing}")

    for num_key in ("baseline_metric_value", "best_model_metric_value"):
        val = float(payload[num_key])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite metric value for {num_key}: {val}")

    comparisons = payload["comparisons"]
    if not isinstance(comparisons, list) or len(comparisons) < 2:
        raise ValueError("comparisons must include at least one baseline and one candidate model.")

    has_baseline = any(bool(row.get("is_baseline")) for row in comparisons)
    if not has_baseline:
        raise ValueError("comparisons must contain at least one row with is_baseline=True.")

    for row in comparisons:
        val = float(row["primary_metric_value"])
        if not math.isfinite(val):
            raise ValueError(f"Non-finite primary_metric_value for {row.get('model_name')}")
        for sec_k, sec_v in (row.get("secondary_metrics") or {}).items():
            if sec_v is None:
                continue
            if not math.isfinite(float(sec_v)):
                raise ValueError(f"Non-finite secondary metric {sec_k} for {row.get('model_name')}")

    for rel_art in payload["exported_artifacts"]:
        art_path = PROJECT_ROOT / str(rel_art)
        if not art_path.exists() or art_path.stat().st_size == 0:
            raise FileNotFoundError(f"Exported artifact missing or empty: {art_path}")

    return payload


if __name__ == "__main__":
    summary = load_and_validate_metrics()
    print(
        f"Evaluated {len(summary['comparisons'])} models | "
        f"split={summary['split_strategy']} | "
        f"baseline({summary['primary_metric_name']})={summary['baseline_metric_value']:.4f} | "
        f"best={summary['best_model_name']}({summary['best_model_metric_value']:.4f}) | "
        f"beats_baseline={summary['beats_baseline']}"
    )
