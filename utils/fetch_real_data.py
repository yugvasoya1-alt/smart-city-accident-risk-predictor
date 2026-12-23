"""Download and normalise GENUINE public crash datasets (no API keys required).

Supported sources:
  1. nyc   - NYC Open Data Motor Vehicle Collisions (Socrata CSV endpoint, public, no key).
  2. us    - Local CSV from Kaggle 'US Accidents (2016-2023)' (CC0 1.0), downloaded by the user.

Every output is accompanied by a *_provenance.json describing source, URL and licence.
Target definition is always explicit (e.g. injury/fatality or Severity >= 3).

Usage:
    python utils/fetch_real_data.py --source nyc --limit 20000
    python utils/fetch_real_data.py --source us --input path/to/US_Accidents_March23.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import io

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from utils.common import CANONICAL_COLUMNS, DATA_DIR, GENUINE_SOURCES, provenance_stamp, write_json


def normalise_nyc(df: pd.DataFrame) -> pd.DataFrame:
    """Map NYC Motor Vehicle Collisions columns onto the canonical schema."""
    date_part = pd.to_datetime(df["crash_date"].astype(str).str.slice(0, 10), format="%Y-%m-%d", errors="coerce")
    time_part = pd.to_datetime(df["crash_time"].astype(str).str.slice(0, 5), format="%H:%M", errors="coerce")
    ts = date_part + pd.to_timedelta(time_part.dt.hour, unit="h") + pd.to_timedelta(time_part.dt.minute, unit="m")
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    injured = pd.to_numeric(df.get("number_of_persons_injured", 0), errors="coerce").fillna(0)
    killed = pd.to_numeric(df.get("number_of_persons_killed", 0), errors="coerce").fillna(0)

    out = pd.DataFrame(index=df.index)
    out["timestamp"] = ts
    # Spatial grid cell as pseudo road segment (lat/lon rounded to ~1.1 km)
    out["segment_id"] = (
        lat.round(2).fillna(-99).astype(str) + "_" + lon.round(2).fillna(-99).astype(str)
    )
    out["district"] = df["borough"].fillna("UNKNOWN").astype(str).str.upper()
    out["latitude"] = lat
    out["longitude"] = lon
    out["road_type"] = "urban_street"
    for col in [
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
    ]:
        out[col] = np.nan
    out["weather_condition"] = "unknown"
    out["accident_risk"] = ((injured + killed) > 0).astype(int)
    return out[CANONICAL_COLUMNS].dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def normalise_us_accidents(df: pd.DataFrame) -> pd.DataFrame:
    """Map Kaggle US Accidents (CC0) columns onto the canonical schema."""
    rename = {
        "Start_Time": "timestamp",
        "State": "district",
        "County": "county",
        "Latitude": "latitude",
        "Longitude": "longitude",
        "Weather_Condition": "weather_condition",
        "Temperature(F)": "temperature_f",
        "Precipitation(in)": "precipitation_in",
        "Visibility(mi)": "visibility_mi",
        "Wind_Speed(mph)": "wind_mph",
        "Speed_Limit": "speed_limit",
    }
    out = df.rename(columns=rename).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True).dt.tz_localize(None)
    if "temperature_f" in out:
        out["temperature_c"] = (pd.to_numeric(out["temperature_f"], errors="coerce") - 32) * 5 / 9
    if "precipitation_in" in out:
        out["precipitation_mm"] = pd.to_numeric(out["precipitation_in"], errors="coerce") * 25.4
    if "visibility_mi" in out:
        out["visibility_km"] = pd.to_numeric(out["visibility_mi"], errors="coerce") * 1.60934
    if "wind_mph" in out:
        out["wind_speed_kmh"] = pd.to_numeric(out["wind_mph"], errors="coerce") * 1.60934

    out["segment_id"] = (
        pd.to_numeric(out["latitude"], errors="coerce").round(2).fillna(-99).astype(str)
        + "_"
        + pd.to_numeric(out["longitude"], errors="coerce").round(2).fillna(-99).astype(str)
    )
    for col in ["district", "weather_condition"]:
        if col not in out:
            out[col] = "unknown"
        out[col] = out[col].fillna("unknown").astype(str)
    for col in [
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
    ]:
        if col not in out:
            out[col] = np.nan
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    road_col = out["Roadway_Description"] if "Roadway_Description" in out.columns else "unknown"
    out["road_type"] = pd.Series(road_col, index=out.index).fillna("unknown").astype(str)
    if "Severity" not in df:
        raise ValueError("US Accidents CSV must contain a 'Severity' column.")
    out["accident_risk"] = (pd.to_numeric(df["Severity"], errors="coerce") >= 3).astype(int)
    return out[CANONICAL_COLUMNS].dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def fetch_nyc(limit: int, output: Path) -> tuple[pd.DataFrame, dict]:
    url = f"{GENUINE_SOURCES['NYC Motor Vehicle Collisions']['csv_endpoint']}?$limit={limit}&$order=crash_date"
    response = requests.get(url, timeout=90)  # requests bundles certifi CA roots; no API key required
    response.raise_for_status()
    df = pd.read_csv(io.BytesIO(response.content), low_memory=False)
    normalised = normalise_nyc(df)
    meta = GENUINE_SOURCES["NYC Motor Vehicle Collisions"]
    prov = provenance_stamp(
        "NYC Motor Vehicle Collisions (GENUINE)",
        "genuine",
        len(normalised),
        {
            "provider": meta["provider"],
            "source_url": meta["url"],
            "download_endpoint": url,
            "license": meta["license"],
            "target_definition": "accident_risk = 1 if number_of_persons_injured + number_of_persons_killed > 0 else 0",
            "feature_caveat": (
                "NYC crash records do not include weather/traffic sensor measurements; "
                "these columns are NaN and imputed by preprocessing. Post-crash contributing "
                "factors are intentionally excluded to avoid target leakage."
            ),
        },
    )
    return normalised, prov


def main() -> None:
    parser = argparse.ArgumentParser(description="Download/normalise genuine public crash data.")
    parser.add_argument("--source", choices=["nyc", "us"], default="nyc")
    parser.add_argument("--limit", type=int, default=20000, help="NYC row limit (max ~1.9M)")
    parser.add_argument("--input", type=Path, help="Local CSV path for --source us")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.source == "nyc":
        out_path = args.output or DATA_DIR / "nyc_motor_vehicle_collisions.csv"
        frame, prov = fetch_nyc(args.limit, out_path)
    else:
        if args.input is None or not args.input.exists():
            raise SystemExit("--input path to a downloaded US Accidents CSV is required for --source us")
        out_path = args.output or DATA_DIR / "us_accidents_genuine.csv"
        raw = pd.read_csv(args.input, low_memory=False)
        frame = normalise_us_accidents(raw)
        meta = GENUINE_SOURCES["US Accidents (2016-2023)"]
        prov = provenance_stamp(
            "US Accidents 2016-2023 (GENUINE)",
            "genuine",
            len(frame),
            {
                "provider": meta["provider"],
                "source_url": meta["url"],
                "license": meta["license"],
                "target_definition": "accident_risk = 1 if Severity >= 3 else 0",
            },
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    write_json(out_path.with_name(out_path.stem + "_provenance.json"), prov)
    print(f"Wrote {len(frame):,} genuine rows to {out_path}")
    print(f"Positive rate: {frame['accident_risk'].mean():.3%}")


if __name__ == "__main__":
    main()
