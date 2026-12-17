"""Feature engineering for cross-country firm power-outage benchmarking (OWID / World Bank)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_clean.csv"
TARGET_COL = "ic_elc_outg"
GROUP_COL = "entity"
SKEWED_COUNT_COLS = ("people_without_electricity",)


def load_and_filter(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load clean dataset, drop rows with null target, and return a deterministic frame."""
    df = pd.read_csv(path)
    df = df.dropna(subset=[TARGET_COL])
    return df.reset_index(drop=True)


def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Separate X, y, and country groups without leaking target or identifiers."""
    y = df[TARGET_COL].astype(float).copy()
    groups = df[GROUP_COL].astype(str).copy()
    drop_cols = {TARGET_COL, GROUP_COL, "code"}
    feature_df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Drop features with >80% missingness
    null_pct = feature_df.isnull().mean()
    feature_df = feature_df.loc[:, null_pct <= 0.80]

    # Retain only numeric predictors with strictly positive variance
    num_cols = feature_df.select_dtypes(include=[np.number]).columns
    if len(num_cols) > 0:
        var_mask = feature_df[num_cols].var() > 0
        feature_df = feature_df[num_cols[var_mask]].copy()

    return feature_df, y, groups


def build_preprocessor(feature_df: pd.DataFrame) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer (must only be fitted inside CV folds)."""
    num_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    skewed_cols = [c for c in num_cols if c in SKEWED_COUNT_COLS]
    linear_cols = [c for c in num_cols if c not in skewed_cols]

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if skewed_cols:
        skewed_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("skewed_num", skewed_pipe, skewed_cols))
    if linear_cols:
        linear_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("linear_num", linear_pipe, linear_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")
