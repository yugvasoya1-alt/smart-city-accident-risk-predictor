"""Data loading, validation, feature engineering, encoding and temporal sequencing.

All transformations are fitted ONLY on training data; no hardcoded statistics or labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils.common import (
    CANONICAL_COLUMNS,
    CATEGORICAL_COLUMNS,
    DATA_DIR,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    read_json,
)

# Common column aliases accepted when users upload genuine CSVs (US Accidents, custom feeds).
COLUMN_ALIASES: dict[str, list[str]] = {
    "timestamp": ["Start_Time", "crash_date", "datetime", "date_time", "time", "date"],
    "segment_id": ["segment", "road_id", "location_id", "link_id", "site_id"],
    "district": ["State", "borough", "city", "region", "zone", "area"],
    "latitude": ["Latitude", "lat", "y"],
    "longitude": ["Longitude", "lon", "lng", "x"],
    "road_type": ["Roadway_Description", "road_class", "highway_type"],
    "speed_limit": ["Speed_Limit", "speedLimit", "posted_speed_limit"],
    "weather_condition": ["Weather_Condition", "weather", "condition"],
    "temperature_c": ["Temperature(F)", "temperature", "temp_c"],
    "precipitation_mm": ["Precipitation(in)", "precipitation", "rain_mm"],
    "visibility_km": ["Visibility(mi)", "visibility", "vis_km"],
    "wind_speed_kmh": ["Wind_Speed(mph)", "wind_speed", "wind_kmh"],
    "accident_risk": ["Severity", "accident", "crash", "label", "target", "high_risk"],
}

FALLBACK_CATEGORICALS = ["segment_id", "district", "road_type", "weather_condition"]


@dataclass
class DatasetBundle:
    """Canonical dataframe plus provenance metadata."""

    df: pd.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)
    source_name: str = "uploaded_csv"

    @property
    def is_synthetic(self) -> bool:
        return self.provenance.get("dataset_kind") == "synthetic_demo"


def load_dataset(
    path: str | Path, provenance_path: Path | None = None, require_target: bool = True
) -> DatasetBundle:
    """Load a CSV, coerce it to the canonical schema and attach provenance if present."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, low_memory=False)
    canon = coerce_to_canonical(df, require_target=require_target)
    prov_file = provenance_path or path.with_name(path.stem + "_provenance.json")
    prov = read_json(prov_file) if prov_file.exists() else {
        "dataset_name": path.name,
        "dataset_kind": "user_upload_unverified",
        "rows": len(canon),
        "license": "User-supplied CSV; user is responsible for licensing and provenance",
    }
    return DatasetBundle(df=canon, provenance=prov, source_name=path.name)


def coerce_to_canonical(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Map aliases onto canonical names, fill missing canonical columns with NaN."""
    out = df.copy()
    out.columns = [str(c).strip() for c in out.columns]

    for target, aliases in COLUMN_ALIASES.items():
        if target in out.columns:
            continue
        for alias in aliases:
            if alias in out.columns:
                out[target] = out[alias]
                break

    if "timestamp" not in out.columns:
        raise ValueError(
            "CSV must contain a 'timestamp' column (or a recognised alias such as "
            "'Start_Time', 'crash_date', 'datetime')."
        )
    if require_target and TARGET_COLUMN not in out.columns:
        raise ValueError(
            "CSV must contain a binary 'accident_risk' column (or an alias such as "
            "'Severity', 'accident', 'label', 'target')."
        )

    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)

    # US Accidents Severity is 1..4; convert to binary high-risk (Severity >= 3).
    if TARGET_COLUMN in out.columns and set(out[TARGET_COLUMN].dropna().unique()) - {0, 1}:
        numeric_target = pd.to_numeric(out[TARGET_COLUMN], errors="coerce")
        if numeric_target.notna().any() and numeric_target.max() > 1:
            out[TARGET_COLUMN] = (numeric_target >= 3).astype(int)
    drop_subset = ["timestamp", TARGET_COLUMN] if require_target else ["timestamp"]
    if require_target:
        out[TARGET_COLUMN] = pd.to_numeric(out[TARGET_COLUMN], errors="coerce")
    out = out.dropna(subset=drop_subset).copy()
    if require_target:
        out[TARGET_COLUMN] = out[TARGET_COLUMN].astype(int)

    for col in CANONICAL_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
        elif col in NUMERIC_COLUMNS:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in FALLBACK_CATEGORICALS:
        out[col] = out[col].astype("string").fillna("unknown").replace("", "unknown")

    out["timestamp"] = out["timestamp"].astype("datetime64[ns]")
    cols = CANONICAL_COLUMNS if require_target else [c for c in CANONICAL_COLUMNS if c != TARGET_COLUMN]
    out = out[cols].sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if require_target and out[TARGET_COLUMN].nunique() < 2:
        raise ValueError("Target column must contain both classes (0 and 1) for supervised training.")
    return out


def engineer_features(df: pd.DataFrame, add_panel_lags: bool = True) -> pd.DataFrame:
    """Create time, weather, traffic and interaction features from canonical rows."""
    out = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()
    ts = out["timestamp"]

    # Calendar & cyclical encodings
    hour = ts.dt.hour
    dow = ts.dt.day_of_week
    month = ts.dt.month
    doy = ts.dt.day_of_year
    out["hour"] = hour
    out["day_of_week"] = dow
    out["month"] = month
    out["day_of_year"] = doy
    out["is_weekend"] = (dow >= 5).astype(int)
    out["is_night"] = ((hour >= 21) | (hour <= 5)).astype(int)
    out["is_rush_hour"] = (
        ((hour >= 7) & (hour <= 9)) | (((hour >= 16) & (hour <= 18)) & (dow < 5))
    ).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    out["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * month / 12.0)

    # Traffic / road / weather derived features (NaN-safe)
    speed_limit = out["speed_limit"].replace(0, np.nan)
    out["speed_to_limit"] = out["avg_speed"] / speed_limit
    out["speeding_excess"] = (out["avg_speed"] - 0.85 * speed_limit).clip(lower=0) / speed_limit
    capacity = (out["lanes"].fillna(2) * 850.0).replace(0, np.nan)
    out["volume_to_capacity"] = out["traffic_volume"] / capacity
    out["low_visibility"] = (out["visibility_km"].fillna(16) < 4.0).astype(int)
    out["wet_weather"] = (
        out["weather_condition"].isin(["rain", "snow"]).astype(int)
        + (out["precipitation_mm"].fillna(0) > 0.2).astype(int)
    ).clip(0, 1)
    out["congestion_x_rain"] = out["congestion_index"].fillna(0) * out["wet_weather"]
    out["congestion_x_night"] = out["congestion_index"].fillna(0) * out["is_night"]
    out["night_x_low_vis"] = out["is_night"] * out["low_visibility"]
    out["weather_severity"] = out["weather_condition"].map(
        {"clear": 0, "cloudy": 1, "fog": 2, "rain": 3, "snow": 4}
    ).fillna(0)

    # Temporal context: past-only lag/rolling statistics within each segment.
    # No target-derived features are used, and no future values are touched.
    if add_panel_lags and "segment_id" in out.columns:
        lag_cols = ["congestion_index", "avg_speed", "traffic_volume", "precipitation_mm", "visibility_km"]
        grouped = out.groupby("segment_id", sort=False)
        for col in lag_cols:
            if col in out.columns:
                out[f"{col}_lag1"] = grouped[col].shift(1)
                out[f"{col}_roll6_mean"] = grouped[col].transform(
                    lambda s: s.rolling(6, min_periods=1).mean()
                )
        out["congestion_roll6_delta"] = out["congestion_index"] - out["congestion_index_roll6_mean"]
        out["precip_roll6_sum"] = grouped["precipitation_mm"].transform(
            lambda s: s.rolling(6, min_periods=1).sum()
        )
    return out


def infer_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split engineered columns into numeric and categorical model features."""
    exclude = {"timestamp", TARGET_COLUMN}
    categorical = [c for c in FALLBACK_CATEGORICALS if c in df.columns]
    numeric = [
        c
        for c in df.columns
        if c not in exclude and c not in categorical and pd.api.types.is_numeric_dtype(df[c])
    ]
    return numeric, categorical


class FeaturePipeline:
    """Sklearn ColumnTransformer: imputation + scaling + one-hot encoding, fit on train only."""

    def __init__(self, numeric_columns: list[str], categorical_columns: list[str], scale: bool = True):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.scale = scale
        self.pipeline: Pipeline | None = None
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "FeaturePipeline":
        numeric_tf: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
        if self.scale:
            numeric_tf.append(("scaler", StandardScaler()))
        transformers: list[tuple[str, Any, list[str]]] = [
            ("num", Pipeline(numeric_tf), self.numeric_columns),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                self.categorical_columns,
            ),
        ]
        self.pipeline = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        self.pipeline.fit(df)
        self.feature_names_ = list(self.pipeline.get_feature_names_out())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("FeaturePipeline must be fitted before transform().")
        return np.asarray(self.pipeline.transform(df), dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def input_columns(self) -> list[str]:
        return self.numeric_columns + self.categorical_columns

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "FeaturePipeline":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FeaturePipeline in {path}, got {type(obj)}")
        return obj


def stratified_split(
    y: np.ndarray,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices for stratified train/validation/test split (no overlap)."""
    n = len(y)
    idx = np.arange(n)
    train_val, test = train_test_split(
        idx, test_size=test_size, stratify=y, random_state=seed, shuffle=True
    )
    y_tv = y[train_val]
    val_relative = val_size / (1.0 - test_size)
    train_rel, val_rel = train_test_split(
        np.arange(len(train_val)),
        test_size=val_relative,
        stratify=y_tv,
        random_state=seed + 1,
        shuffle=True,
    )
    return train_val[train_rel], train_val[val_rel], test


def chronological_split(
    timestamps: pd.Series,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Time-ordered split: train earliest, validation middle, test latest."""
    order = np.argsort(timestamps.to_numpy(), kind="mergesort")
    n = len(order)
    cut_val = int(n * (1.0 - val_fraction - test_fraction))
    cut_test = int(n * (1.0 - test_fraction))
    if not (0 < cut_val < cut_test < n):
        raise ValueError("Invalid chronological split fractions.")
    return order[:cut_val], order[cut_val:cut_test], order[cut_test:]


def build_sequences(
    engineered: pd.DataFrame,
    X: np.ndarray,
    y: np.ndarray,
    sequence_length: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding-window samples from each segment's chronological history.

    Sample at row i uses the previous `sequence_length` timesteps [i-L, ..., i-1] of
    features to predict the risk label y[i] at timestep i. No future information is used.
    Returns (X_seq, y_seq, end_row_indices) where end_row_indices maps back to engineered rows.
    """
    seqs: list[np.ndarray] = []
    labels: list[int] = []
    end_indices: list[int] = []
    segment_values = (
        engineered["segment_id"].to_numpy() if "segment_id" in engineered.columns else np.zeros(len(y))
    )
    timestamps = engineered["timestamp"].to_numpy()

    # Group row positions by segment while preserving global chronological order.
    order = np.lexsort((timestamps, segment_values))
    positions_by_segment: dict[Any, list[int]] = {}
    for pos in order:
        segment_values_pos = segment_values[pos]
        positions_by_segment.setdefault(segment_values_pos, []).append(pos)

    for positions in positions_by_segment.values():
        # sort by timestamp within segment
        positions.sort(key=lambda p: timestamps[p])
        for k in range(sequence_length, len(positions)):
            window_positions = positions[k - sequence_length : k]
            seqs.append(X[window_positions])
            labels.append(int(y[positions[k]]))
            end_indices.append(positions[k])

    if not seqs:
        raise ValueError(
            f"Not enough rows per segment to build sequences of length {sequence_length}. "
            "Reduce sequence_length or provide more timestamps per segment."
        )
    return np.asarray(seqs, dtype=np.float32), np.asarray(labels, dtype=np.int32), np.asarray(end_indices)


def prepare_datasets(
    path: str | Path = DATA_DIR / "smart_city_demo.csv",
    add_panel_lags: bool = True,
) -> tuple[DatasetBundle, pd.DataFrame, list[str], list[str]]:
    """Convenience loader returning (bundle, engineered_df, numeric_cols, categorical_cols)."""
    bundle = load_dataset(path)
    engineered = engineer_features(bundle.df, add_panel_lags=add_panel_lags)
    numeric, categorical = infer_feature_columns(engineered)
    return bundle, engineered, numeric, categorical
