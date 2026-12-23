"""End-to-end tests for data generation, preprocessing, training, evaluation and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from evaluation import compute_metrics, cross_validate_estimator
from predictor import AccidentRiskPredictor, assign_risk_level
from preprocessing import (
    FeaturePipeline,
    build_sequences,
    chronological_split,
    coerce_to_canonical,
    engineer_features,
    infer_feature_columns,
    stratified_split,
)
from train_dl import train_dl
from train_ml import train_ml
from utils.common import CANONICAL_COLUMNS, TARGET_COLUMN
from utils.generate_demo_data import generate_demo_panel
from utils.fetch_real_data import normalise_nyc, normalise_us_accidents


@pytest.fixture(scope="module")
def small_panel() -> pd.DataFrame:
    return generate_demo_panel(days=10, segments=8, seed=7)


def test_demo_panel_schema_and_reproducibility(small_panel: pd.DataFrame) -> None:
    assert len(small_panel) == 10 * 24 * 8
    assert list(small_panel.columns) == CANONICAL_COLUMNS
    assert set(small_panel[TARGET_COLUMN].unique()) == {0, 1}
    assert small_panel["timestamp"].is_monotonic_increasing
    again = generate_demo_panel(days=10, segments=8, seed=7)
    pd.testing.assert_frame_equal(small_panel, again)


def test_coerce_aliases_and_optional_target() -> None:
    raw = pd.DataFrame(
        {
            "Start_Time": ["2024-01-01 08:00:00", "2024-01-01 09:00:00", "2024-01-01 10:00:00"],
            "Severity": [1, 3, 4],
            "Weather_Condition": ["Clear", "Rain", "Fog"],
            "Latitude": [37.7, 37.8, 37.9],
        }
    )
    out = coerce_to_canonical(raw)
    assert list(out[TARGET_COLUMN]) == [0, 1, 1]
    assert "traffic_volume" in out.columns and out["traffic_volume"].isna().all()
    no_target = coerce_to_canonical(raw.drop(columns=["Severity"]), require_target=False)
    assert TARGET_COLUMN not in no_target.columns
    assert len(no_target) == 3


def test_feature_engineering_and_splits(small_panel: pd.DataFrame) -> None:
    eng = engineer_features(small_panel)
    assert "hour_sin" in eng.columns and "congestion_index_lag1" in eng.columns
    assert "congestion_x_rain" in eng.columns
    num, cat = infer_feature_columns(eng)
    assert "speed_limit" in num and "weather_condition" in cat
    assert TARGET_COLUMN not in num + cat

    y = eng[TARGET_COLUMN].to_numpy()
    tr, va, te = stratified_split(y, seed=42)
    assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0 and len(set(va) & set(te)) == 0
    assert abs(y[tr].mean() - y.mean()) < 0.05

    ctr, cva, cte = chronological_split(eng["timestamp"])
    assert eng["timestamp"].iloc[ctr].max() <= eng["timestamp"].iloc[cva].min()
    assert eng["timestamp"].iloc[cva].max() <= eng["timestamp"].iloc[cte].min()

    X = np.zeros((len(eng), 3), dtype=np.float32)
    X_seq, y_seq, end_idx = build_sequences(eng, X, y, sequence_length=4)
    assert X_seq.shape == (len(y_seq), 4, 3)
    assert len(end_idx) == len(y_seq)
    # Target at sequence end index must be the returned label
    np.testing.assert_array_equal(y[end_idx], y_seq)


def test_metrics_computed_correctly() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.3, 0.7, 0.9])
    m = compute_metrics(y_true, y_prob)
    assert m["confusion_matrix"] == [[2, 0], [1, 2]]
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1_score"] == pytest.approx(0.8)
    assert 0.0 <= m["pr_auc"] <= 1.0
    assert np.all(assign_risk_level(y_prob) == np.array(["Low", "Moderate", "Moderate", "High", "Critical"]))


def test_ml_training_and_shap(tmp_path, small_panel: pd.DataFrame) -> None:
    csv = tmp_path / "tiny.csv"
    small_panel.to_csv(csv, index=False)
    meta = train_ml(data_path=csv, output_dir=tmp_path / "models", cv_folds=2, seed=7)
    assert set(meta["models"]) == {"RandomForest", "XGBoost"}
    for name, info in meta["models"].items():
        assert 0.0 <= info["test"]["pr_auc"] <= 1.0
        assert 0.0 <= info["test"]["f1_score"] <= 1.0
        assert info["cv"]["pr_auc"]["mean"] >= 0.0

    predictor = AccidentRiskPredictor(tmp_path / "models", load_deep=False)
    preds = predictor.predict_tabular(small_panel.head(50), model_name="best")
    assert preds["risk_probability"].between(0, 1).all()
    assert len(preds) == 50
    imp = predictor.global_importance(small_panel.head(30), max_samples=30)
    assert imp["mean_abs_shap"].ge(0).all() and len(imp) > 10
    local = predictor.feature_contributions(small_panel.head(5), row_index=2)
    assert len(local) == len(imp)
    hotspots = predictor.hotspots(preds)
    assert "mean_risk" in hotspots.columns


def test_dl_training_smoke(tmp_path, small_panel: pd.DataFrame) -> None:
    pytest.importorskip("tensorflow")
    csv = tmp_path / "tiny.csv"
    small_panel.to_csv(csv, index=False)
    meta = train_dl(
        data_path=csv,
        output_dir=tmp_path / "dl_models",
        sequence_length=4,
        epochs=1,
        batch_size=64,
        seed=7,
    )
    assert meta["split"]["train_sequences"] > 0
    assert meta["split"]["validation_sequences"] > 0
    assert meta["split"]["test_sequences"] > 0
    assert 0.0 <= meta["test"]["pr_auc"] <= 1.0
    assert meta["chronological_cutoffs"]["validation_from"] <= meta["chronological_cutoffs"]["test_from"]


def test_real_data_normalisers() -> None:
    nyc = pd.DataFrame(
        {
            "crash_date": ["2024-01-01", "2024-01-02"],
            "crash_time": ["08:00", "09:30"],
            "borough": ["QUEENS", "BROOKLYN"],
            "latitude": ["40.70", "40.68"],
            "longitude": ["-73.90", "-73.95"],
            "number_of_persons_injured": ["0", "2"],
            "number_of_persons_killed": ["0", "0"],
        }
    )
    out = normalise_nyc(nyc)
    assert list(out[TARGET_COLUMN]) == [0, 1]
    assert out["weather_condition"].iloc[0] == "unknown"

    us = pd.DataFrame(
        {
            "Start_Time": ["2023-01-01 08:00:00", "2023-01-01 09:00:00"],
            "State": ["CA", "CA"],
            "Latitude": [37.7, 37.8],
            "Longitude": [-122.4, -122.5],
            "Severity": [2, 4],
            "Temperature(F)": [50.0, 68.0],
        }
    )
    us_out = normalise_us_accidents(us)
    assert list(us_out[TARGET_COLUMN]) == [0, 1]
    assert us_out["temperature_c"].iloc[0] == pytest.approx(10.0)
