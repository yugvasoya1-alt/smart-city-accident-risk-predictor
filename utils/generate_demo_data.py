"""Generate a clearly labelled SYNTHETIC demo dataset for the Smart City Accident Risk Predictor.

The data is produced by an explicit spatio-temporal latent risk process (not real crashes).
It is intended ONLY for demonstration, testing and pipeline verification. Real deployments
must use genuine, licensed datasets via CSV upload or `utils/fetch_real_data.py`.

Usage:
    python utils/generate_demo_data.py --days 90 --segments 45 --seed 42
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from utils.common import DATA_DIR, provenance_stamp, set_seed, write_json

DISTRICTS = [
    ("Central", 37.7750, -122.4190),
    ("North", 37.8000, -122.4350),
    ("East", 37.7700, -122.3900),
    ("South", 37.7400, -122.4100),
    ("West", 37.7800, -122.4600),
    ("Harbor", 37.7550, -122.3850),
]
ROAD_TYPES = ["highway", "arterial", "residential", "expressway"]
WEATHER_STATES = ["clear", "cloudy", "rain", "fog", "snow"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_demo_panel(
    days: int = 90,
    segments: int = 45,
    start_date: str = "2023-03-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Build hourly panel: (timestamp x road segment) with engineered ground-truth risk."""
    set_seed(seed)
    rng = np.random.default_rng(seed)

    hours = pd.date_range(start_date, periods=days * 24, freq="h")
    n_hours = len(hours)
    n_rows = n_hours * segments

    # --- Segment (static) attributes -------------------------------------------------
    seg_ids = np.array([f"SEG-{i:03d}" for i in range(segments)])
    districts = np.array([DISTRICTS[i % len(DISTRICTS)][0] for i in range(segments)])
    road_types = np.array([ROAD_TYPES[i % len(ROAD_TYPES)] for i in range(segments)])
    district_centers = np.array([DISTRICTS[i % len(DISTRICTS)][1:] for i in range(segments)])
    speed_limit = np.array(
        [{"highway": 105, "arterial": 65, "residential": 45, "expressway": 90}[r] for r in road_types],
        dtype=float,
    ) + rng.integers(-10, 11, size=segments)
    lanes = np.array(
        [{"highway": 4, "arterial": 3, "residential": 2, "expressway": 3}[r] for r in road_types],
        dtype=int,
    ) + rng.integers(-1, 2, size=segments)
    lanes = np.clip(lanes, 1, 6)
    signalized = np.array([1 if r in ("arterial", "residential") else 0 for r in road_types])
    school_zone = rng.binomial(1, 0.25, size=segments)
    seg_effect = rng.normal(0.0, 0.30, size=segments)
    lat = district_centers[:, 0] + rng.normal(0.0, 0.012, size=segments)
    lon = district_centers[:, 1] + rng.normal(0.0, 0.014, size=segments)

    # --- City-wide hourly weather (AR(1) state switching) ----------------------------
    hour_of_day = hours.hour.to_numpy()
    day_of_week = hours.day_of_week.to_numpy()
    month = hours.month.to_numpy()
    is_holiday = ((hours.month == 12) & (hours.day.isin([24, 25, 31]))) | (
        (hours.month == 1) & (hours.day == 1)
    )
    seasonal_temp = 16.0 + 9.0 * np.sin(2 * np.pi * (hours.day_of_year.to_numpy() - 100) / 365.25)
    diurnal_temp = 5.0 * np.sin(2 * np.pi * (hour_of_day - 9) / 24.0)
    temperature = seasonal_temp + diurnal_temp + rng.normal(0, 2.0, n_hours)

    states = np.empty(n_hours, dtype=object)
    current = 0
    transition = np.array(
        [
            [0.94, 0.05, 0.01, 0.00, 0.00],
            [0.10, 0.76, 0.12, 0.02, 0.00],
            [0.05, 0.20, 0.68, 0.06, 0.01],
            [0.08, 0.14, 0.08, 0.68, 0.02],
            [0.10, 0.20, 0.15, 0.05, 0.50],
        ]
    )
    for t in range(n_hours):
        if rng.random() < 0.06:
            current = int(rng.choice(len(WEATHER_STATES), p=transition[current]))
        states[t] = WEATHER_STATES[current]

    precip = np.zeros(n_hours)
    precip[states == "rain"] = rng.gamma(2.0, 1.8, size=(states == "rain").sum())
    precip[states == "snow"] = rng.gamma(1.5, 1.0, size=(states == "snow").sum())
    precip = np.clip(precip, 0, 30)

    visibility = np.full(n_hours, 14.0)
    visibility[states == "cloudy"] -= rng.uniform(0.5, 2.0, size=(states == "cloudy").sum())
    visibility[states == "rain"] -= rng.uniform(3.0, 8.0, size=(states == "rain").sum())
    visibility[states == "fog"] -= rng.uniform(9.0, 12.5, size=(states == "fog").sum())
    visibility[states == "snow"] -= rng.uniform(6.0, 11.0, size=(states == "snow").sum())
    visibility = np.clip(visibility + rng.normal(0, 0.4, n_hours), 0.3, 16.0)

    wind = np.clip(
        8.0 + 5.0 * (states == "rain") + 3.0 * (states == "snow") + rng.normal(0, 3.0, n_hours),
        0.0,
        45.0,
    )

    # --- Expand hourly weather to segment-hour grid ---------------------------------
    ts = np.repeat(hours, segments)
    seg_idx = np.tile(np.arange(segments), n_hours)
    weather = np.repeat(states, segments)
    temp = np.repeat(temperature, segments)
    rain_amt = np.repeat(precip, segments)
    vis = np.repeat(visibility, segments)
    wind_sp = np.repeat(wind, segments)
    hod = np.repeat(hour_of_day, segments)
    dow = np.repeat(day_of_week, segments)
    mon = np.repeat(month, segments)
    hol = np.repeat(is_holiday.astype(int), segments)

    # --- Traffic volume, speed and congestion ---------------------------------------
    commute = np.exp(-0.5 * ((hod - 8) / 1.7) ** 2) + 0.9 * np.exp(-0.5 * ((hod - 17.5) / 2.0) ** 2)
    weekend_factor = np.where(dow >= 5, 0.68, 1.0)
    holiday_factor = np.where(hol == 1, 0.78, 1.0)
    capacity = lanes[seg_idx] * 850.0
    base_volume = capacity * (0.22 + 0.55 * commute) * weekend_factor * holiday_factor
    weather_volume_factor = np.where(
        weather == "fog", 0.86, np.where((weather == "rain") | (weather == "snow"), 0.90, 1.0)
    )
    traffic_volume = np.clip(
        base_volume * weather_volume_factor + rng.normal(0, capacity * 0.05, n_rows),
        50,
        capacity * 1.25,
    )
    congestion = np.clip(traffic_volume / capacity, 0.05, 1.35)
    free_flow = speed_limit[seg_idx] * 0.95
    weather_speed_penalty = np.select(
        [weather == "rain", weather == "fog", weather == "snow"], [0.84, 0.78, 0.70], default=1.0
    )
    avg_speed = np.clip(
        free_flow * weather_speed_penalty / (1.0 + 0.95 * np.maximum(congestion - 0.25, 0) ** 1.45)
        + rng.normal(0, 3.0, n_rows),
        8.0,
        130.0,
    )
    speeding = np.clip((avg_speed - speed_limit[seg_idx] * 0.85) / (speed_limit[seg_idx] * 0.35), 0, 2)

    # --- Latent accident risk process (true data-generating mechanism) ----------------
    night = ((hod >= 21) | (hod <= 5)).astype(float)
    rain_flag = (weather == "rain").astype(float)
    fog_flag = (weather == "fog").astype(float)
    snow_flag = (weather == "snow").astype(float)
    arterial = (road_types[seg_idx] == "arterial").astype(float)
    highway = ((road_types[seg_idx] == "highway") | (road_types[seg_idx] == "expressway")).astype(float)

    # Smooth temporal shock so risk clusters in time (realistic, non-i.i.d.)
    time_shock = np.interp(
        np.arange(n_rows) / segments,
        np.arange(0, n_hours, 6),
        rng.normal(0, 0.22, size=len(np.arange(0, n_hours, 6))),
    )

    logit = (
        -4.20
        + 1.25 * congestion
        + 0.85 * congestion ** 2
        + 1.35 * rain_flag
        + 1.70 * fog_flag
        + 1.90 * snow_flag
        + 1.15 * (1.0 - vis / 16.0)
        + 0.035 * np.maximum(rain_amt - 1.0, 0)
        + 0.55 * night
        + 0.85 * night * (1.0 - vis / 16.0)
        + 0.85 * speeding
        + 0.45 * arterial * congestion
        + 0.40 * highway * speeding
        + 0.28 * signalized[seg_idx]
        + 0.35 * school_zone[seg_idx] * (((hod >= 7) & (hod <= 9)) | ((hod >= 14) & (hod <= 16)))
        - 0.22 * (dow >= 5)
        - 0.008 * np.abs(temp - 18.0)
        + 0.015 * wind_sp
        + seg_effect[seg_idx]
        + time_shock
        + rng.normal(0, 0.28, n_rows)
    )
    prob = _sigmoid(logit)
    accident_risk = rng.binomial(1, prob).astype(int)

    frame = pd.DataFrame(
        {
            "timestamp": ts,
            "segment_id": seg_ids[seg_idx],
            "district": districts[seg_idx],
            "latitude": lat[seg_idx].round(5),
            "longitude": lon[seg_idx].round(5),
            "road_type": road_types[seg_idx],
            "speed_limit": speed_limit[seg_idx],
            "lanes": lanes[seg_idx],
            "traffic_volume": traffic_volume.round(1),
            "avg_speed": avg_speed.round(1),
            "congestion_index": congestion.round(3),
            "weather_condition": weather,
            "temperature_c": temp.round(1),
            "precipitation_mm": rain_amt.round(2),
            "visibility_km": vis.round(2),
            "wind_speed_kmh": wind_sp.round(1),
            "holiday": hol,
            "school_zone": school_zone[seg_idx],
            "signalized": signalized[seg_idx],
            "accident_risk": accident_risk,
        }
    )
    frame = frame.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate labelled synthetic smart-city demo panel.")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--segments", type=int, default=45)
    parser.add_argument("--start-date", type=str, default="2023-03-01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "smart_city_demo.csv")
    args = parser.parse_args()

    df = generate_demo_panel(args.days, args.segments, args.start_date, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    write_json(
        args.output.with_name(args.output.stem + "_provenance.json"),
        provenance_stamp(
            "Smart City SYNTHETIC Demo Panel",
            "synthetic_demo",
            len(df),
            {
                "warning": "SYNTHETIC DATA FOR DEMONSTRATION ONLY - NOT REAL ACCIDENT RECORDS",
                "generation_process": "hourly spatio-temporal latent logistic risk model with weather, traffic and road effects",
                "days": args.days,
                "segments": args.segments,
                "start_date": args.start_date,
                "seed": args.seed,
                "positive_rate": round(float(df["accident_risk"].mean()), 5),
                "source": "utils/generate_demo_data.py",
                "license": "Generated locally by this project; freely usable for demonstration",
            },
        ),
    )
    print(f"Wrote {len(df):,} synthetic demo rows to {args.output}")
    print(f"Positive (high-risk) rate: {df['accident_risk'].mean():.3%}")


if __name__ == "__main__":
    main()
