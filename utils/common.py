"""Shared paths, seeding, provenance and small helpers used across the project."""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
TESTS_DIR = ROOT / "tests"

CANONICAL_COLUMNS = [
    "timestamp",
    "segment_id",
    "district",
    "latitude",
    "longitude",
    "road_type",
    "speed_limit",
    "lanes",
    "traffic_volume",
    "avg_speed",
    "congestion_index",
    "weather_condition",
    "temperature_c",
    "precipitation_mm",
    "visibility_km",
    "wind_speed_kmh",
    "holiday",
    "school_zone",
    "signalized",
    "accident_risk",
]

NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "speed_limit",
    "lanes",
    "traffic_volume",
    "avg_speed",
    "congestion_index",
    "temperature_c",
    "precipitation_mm",
    "visibility_km",
    "wind_speed_kmh",
    "holiday",
    "school_zone",
    "signalized",
]

CATEGORICAL_COLUMNS = ["segment_id", "district", "road_type", "weather_condition"]
TARGET_COLUMN = "accident_risk"

# Authoritative public data sources; no API keys required for download.
GENUINE_SOURCES = {
    "NYC Motor Vehicle Collisions": {
        "provider": "NYC Open Data / NYPD",
        "url": "https://data.cityofnewyork.us/Transportation/Motor-Vehicle-Collisions-Crashes/h9gi-nx95",
        "csv_endpoint": "https://data.cityofnewyork.us/resource/h9gi-nx95.csv",
        "license": "NYC Open Data Terms of Use / Open Government Licence (public domain municipal data)",
        "notes": (
            "Real crash records (date, time, borough, lat/lon, contributing factors, injuries). "
            "Weather/traffic sensor features are NOT included; run 'python utils/fetch_real_data.py' "
            "to download a genuine sample with documented provenance."
        ),
    },
    "US Accidents (2016-2023)": {
        "provider": "Sobhan Moosavi / Kaggle",
        "url": "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents",
        "license": "CC0 1.0 Universal (Public Domain Dedication)",
        "notes": (
            "Real US traffic accidents with weather, visibility, temperature and road details. "
            "Download the CSV manually from Kaggle and use CSV upload in the app; no API key is "
            "needed by this project itself."
        ),
    },
    "UK Road Accident Data (STATS19)": {
        "provider": "UK Department for Transport / data.gov.uk",
        "url": "https://data.gov.uk/dataset/road-accidents-safety-data",
        "license": "Open Government Licence v3.0",
        "notes": "Real GB reported road accidents with severity, road class, weather and light conditions.",
    },
}


def set_seed(seed: int = 42) -> None:
    """Set reproducible random seeds for Python, NumPy, TensorFlow (if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
    except Exception:  # TensorFlow not needed for ML-only commands
        pass


def ensure_dirs() -> None:
    for directory in (DATA_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def provenance_stamp(name: str, kind: str, rows: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_name": name,
        "dataset_kind": kind,  # "synthetic_demo" or "genuine"
        "rows": int(rows),
        "generated_at_utc": utc_now_iso(),
    }
    if extra:
        payload.update(extra)
    return payload
