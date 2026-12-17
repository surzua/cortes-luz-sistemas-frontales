#!/usr/bin/env python
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def test_manifest_sha256():
    manifest_path = DATA_DIR / "02_data_manifest.json"
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    for item in manifest["verified_files"]:
        local_path = PROJECT_ROOT / item["local_path"]
        assert local_path.exists(), f"Missing file {local_path}"
        assert file_sha256(local_path) == item["sha256"], f"SHA mismatch {local_path}"

def test_cleaned_csv_exists_and_rows():
    csv_path = PROCESSED_DIR / "dataset_clean.csv"
    assert csv_path.exists(), "dataset_clean.csv not found"
    df = pd.read_csv(csv_path)
    assert len(df) >= 15, "Less than 15 rows"
    # Check snake_case: lowercase, only alphanumeric and underscore, not starting/ending with underscore
    snake_pattern = re.compile(r'^[a-z0-9]+(_[a-z0-9]+)*$')
    for col in df.columns:
        assert col.islower(), f"Column {col} not lowercase"
        assert snake_pattern.match(col), f"Column {col} not valid snake_case"

def test_no_all_null_columns():
    df = pd.read_csv(PROCESSED_DIR / "dataset_clean.csv")
    for col in df.columns:
        assert not df[col].isna().all(), f"Column {col} all null"

def test_eda_summary_consistency():
    csv_path = PROCESSED_DIR / "dataset_clean.csv"
    json_path = PROCESSED_DIR / "eda_summary.json"
    df = pd.read_csv(csv_path)
    with open(json_path, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["row_count_clean"] == len(df), "Row count mismatch"
    assert summary["column_count"] == len(df.columns), "Column count mismatch"

def test_no_infinite_values():
    df = pd.read_csv(PROCESSED_DIR / "dataset_clean.csv")
    assert not np.isinf(df.select_dtypes(include=[np.number])).values.any(), "Infinite values present"
