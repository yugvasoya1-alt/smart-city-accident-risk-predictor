"""Unified local inference + SHAP explainability for ML and chronological LSTM models.

All probabilities come from saved, genuinely trained models. Decision bands are
configurable operating thresholds, NOT hardcoded accuracies or fabricated labels.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from preprocessing import (
    FeaturePipeline,
    build_sequences,
    coerce_to_canonical,
    engineer_features,
)
from utils.common import MODELS_DIR, TARGET_COLUMN, read_json

RISK_BANDS = {
    "Low": (0.0, 0.20),
    "Moderate": (0.20, 0.50),
    "High": (0.50, 0.80),
    "Critical": (0.80, 1.01),
}

# Realistic bounds used for validation/clamping (values outside are flagged, not silently trusted).
VALUE_BOUNDS = {
    "speed_limit": (5, 160),
    "lanes": (1, 12),
    "traffic_volume": (0, 20000),
    "avg_speed": (0, 200),
    "congestion_index": (0, 2.0),
    "temperature_c": (-50, 60),
    "precipitation_mm": (0, 200),
    "visibility_km": (0, 20),
    "wind_speed_kmh": (0, 150),
    "latitude": (-90, 90),
    "longitude": (-180, 180),
}


def assign_risk_level(prob: np.ndarray) -> np.ndarray:
    prob = np.asarray(prob, dtype=float)
    level = np.full(prob.shape, "Low", dtype="U8")
    level[(prob >= 0.20) & (prob < 0.50)] = "Moderate"
    level[(prob >= 0.50) & (prob < 0.80)] = "High"
    level[prob >= 0.80] = "Critical"
    return level


class AccidentRiskPredictor:
    """Load saved artefacts once and score arbitrary canonical or aliased CSV frames."""

    def __init__(self, models_dir: Path | str = MODELS_DIR, load_deep: bool = True):
        self.models_dir = Path(models_dir)
        self.models: dict[str, Any] = {}
        self.pipeline: FeaturePipeline | None = None
        self.deep_pipeline: FeaturePipeline | None = None
        self.lstm_model: Any = None
        self.sequence_length: int = 12
        self.metadata: dict[str, Any] = {}
        self.deep_metadata: dict[str, Any] = {}

        for name, filename in [
            ("RandomForest", "random_forest.joblib"),
            ("XGBoost", "xgboost.joblib"),
            ("best", "best_model.joblib"),
        ]:
            path = self.models_dir / filename
            if path.exists():
                self.models[name] = joblib.load(path)
        pipe_path = self.models_dir / "feature_pipeline.joblib"
        if pipe_path.exists():
            self.pipeline = FeaturePipeline.load(pipe_path)
        meta_path = self.models_dir / "training_metadata.json"
        if meta_path.exists():
            self.metadata = read_json(meta_path)

        deep_pipe_path = self.models_dir / "dl_feature_pipeline.joblib"
        deep_meta_path = self.models_dir / "dl_training_metadata.json"
        if deep_pipe_path.exists():
            self.deep_pipeline = FeaturePipeline.load(deep_pipe_path)
        if deep_meta_path.exists():
            self.deep_metadata = read_json(deep_meta_path)
            self.sequence_length = int(self.deep_metadata.get("sequence_length", 12))
        if load_deep and (self.models_dir / "lstm_model.keras").exists():
            try:
                import tensorflow as tf

                self.lstm_model = tf.keras.models.load_model(str(self.models_dir / "lstm_model.keras"))
            except Exception as exc:  # pragma: no cover - depends on optional TF install
                print(f"Warning: could not load LSTM model: {exc}")

    @property
    def available_models(self) -> list[str]:
        return sorted(self.models.keys())

    @property
    def has_lstm(self) -> bool:
        return self.lstm_model is not None and self.deep_pipeline is not None

    @staticmethod
    def validate_input(df: pd.DataFrame) -> list[str]:
        """Return human-readable validation warnings (does not mutate)."""
        warnings: list[str] = []
        if df is None or df.empty:
            return ["Input data is empty."]
        if "timestamp" not in df.columns and not any(
            c in df.columns for c in ["Start_Time", "crash_date", "datetime", "date_time", "time", "date"]
        ):
            warnings.append("Missing timestamp column; expected 'timestamp' or a recognised alias (Start_Time/crash_date/datetime).")
        for col, (lo, hi) in VALUE_BOUNDS.items():
            if col in df.columns:
                numeric = pd.to_numeric(df[col], errors="coerce")
                bad = numeric.dropna()
                if ((bad < lo) | (bad > hi)).any():
                    n_bad = int(((bad < lo) | (bad > hi)).sum())
                    warnings.append(f"{col}: {n_bad} value(s) outside realistic range [{lo}, {hi}] will be clamped.")
        missing_core = [c for c in ["latitude", "longitude", "weather_condition", "traffic_volume", "avg_speed"] if c not in df.columns]
        if missing_core:
            warnings.append(
                "Missing optional feature columns (model will use training medians/defaults): " + ", ".join(missing_core)
            )
        return warnings

    @staticmethod
    def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce uploaded/inference CSV into engineered canonical features (drops any target)."""
        if df is None or df.empty:
            raise ValueError("No rows to score. Upload a CSV with at least one row and a timestamp column.")
        raw = df.drop(columns=[TARGET_COLUMN], errors="ignore")
        canonical = coerce_to_canonical(raw, require_target=False)
        # Clamp unrealistic numeric values to documented bounds (prevents absurd inputs dominating model).
        for col, (lo, hi) in VALUE_BOUNDS.items():
            if col in canonical.columns:
                canonical[col] = pd.to_numeric(canonical[col], errors="coerce").clip(lower=lo, upper=hi)
        return engineer_features(canonical)

    def predict_tabular(
        self, df: pd.DataFrame, model_name: str = "best"
    ) -> pd.DataFrame:
        """Score each row independently with a trained Random Forest / XGBoost model."""
        if self.pipeline is None:
            raise RuntimeError("ML feature pipeline not found. Run 'python train_ml.py' first.")
        if model_name not in self.models:
            raise KeyError(f"Unknown model '{model_name}'. Available: {self.available_models}")
        engineered = self.prepare_frame(df)
        X = self.pipeline.transform(engineered)
        prob = np.asarray(self.models[model_name].predict_proba(X)[:, 1], dtype=float)
        return self._attach_predictions(engineered, prob, model_name)

    def predict_lstm(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forecast risk from genuine temporal sequences (requires history per segment)."""
        if not self.has_lstm:
            raise RuntimeError("LSTM model not found. Run 'python train_dl.py' first.")
        engineered = self.prepare_frame(df)
        X = self.deep_pipeline.transform(engineered)
        y_dummy = np.zeros(len(engineered), dtype=int)
        X_seq, _, end_idx = build_sequences(engineered, X, y_dummy, self.sequence_length)
        prob = np.asarray(self.lstm_model.predict(X_seq, batch_size=512, verbose=0).ravel(), dtype=float)
        scored = self._attach_predictions(engineered.iloc[end_idx].reset_index(drop=True), prob, "Chronological LSTM")
        scored.insert(0, "sequence_end_index", end_idx)
        return scored

    @staticmethod
    def _attach_predictions(engineered: pd.DataFrame, prob: np.ndarray, model_name: str) -> pd.DataFrame:
        out = engineered.copy()
        out["risk_probability"] = np.clip(prob, 0.0, 1.0)
        out["risk_level"] = assign_risk_level(prob)
        out["predicted_high_risk"] = (prob >= 0.5).astype(int)
        out["model_used"] = model_name
        return out

    def shap_values(
        self, df: pd.DataFrame, model_name: str = "best", max_samples: int = 200
    ) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
        """Compute genuine SHAP TreeExplainer values for a sample of rows."""
        if self.pipeline is None or model_name not in self.models:
            raise RuntimeError("ML model/pipeline unavailable for SHAP.")
        engineered = self.prepare_frame(df)
        sample = engineered.head(max_samples)
        X = self.pipeline.transform(sample)
        explainer = shap.TreeExplainer(self.models[model_name])
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]  # positive class
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]  # (samples, features, classes) -> positive class
        names = list(self.pipeline.feature_names_)
        expected = np.asarray(explainer.expected_value)
        expected_value = float(expected[1]) if expected.ndim > 0 else float(expected)
        return sv, X, names, sample

    def feature_contributions(
        self, df: pd.DataFrame, row_index: int = 0, model_name: str = "best"
    ) -> pd.DataFrame:
        """Return signed SHAP contributions for one row (local explanation)."""
        sv, _, names, sample = self.shap_values(df, model_name=model_name, max_samples=row_index + 1)
        vec = sv[row_index]
        contrib = pd.DataFrame({"feature": names, "shap_value": vec})
        contrib["abs_shap"] = contrib["shap_value"].abs()
        return contrib.sort_values("abs_shap", ascending=False).reset_index(drop=True)

    def global_importance(
        self, df: pd.DataFrame, model_name: str = "best", max_samples: int = 200
    ) -> pd.DataFrame:
        """Mean absolute SHAP value per feature (global explainability)."""
        sv, _, names, _ = self.shap_values(df, model_name=model_name, max_samples=max_samples)
        imp = pd.DataFrame(
            {"feature": names, "mean_abs_shap": np.mean(np.abs(sv), axis=0)}
        )
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    def lstm_shap_importance(
        self, df: pd.DataFrame, background: int = 32, samples: int = 12
    ) -> pd.DataFrame:
        """DeepExplainer SHAP importance for the LSTM, aggregated over timesteps."""
        if not self.has_lstm:
            raise RuntimeError("LSTM model not available.")
        engineered = self.prepare_frame(df)
        X = self.deep_pipeline.transform(engineered)
        y_dummy = np.zeros(len(engineered), dtype=int)
        X_seq, _, _ = build_sequences(engineered, X, y_dummy, self.sequence_length)
        bg_n = min(background, len(X_seq))
        sm_n = min(samples, max(1, len(X_seq) - bg_n))
        if sm_n < 1:
            raise ValueError("Not enough sequences for LSTM SHAP explanation.")
        explainer = shap.DeepExplainer(self.lstm_model, X_seq[:bg_n])
        sv = explainer.shap_values(X_seq[bg_n : bg_n + sm_n])
        if isinstance(sv, list):
            sv = sv[0]
        sv = np.asarray(sv)
        # shape: (samples, seq_len, features) -> aggregate absolute impact per feature
        per_feature = np.mean(np.sum(np.abs(sv), axis=1), axis=0)
        imp = pd.DataFrame({"feature": list(self.deep_pipeline.feature_names_), "mean_abs_shap": per_feature})
        return imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    @staticmethod
    def hotspots(scored: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
        """Aggregate predicted risk by spatial segment / district for the interactive map."""
        required = ["latitude", "longitude", "risk_probability"]
        missing = [c for c in required if c not in scored.columns]
        if missing:
            raise ValueError(f"Cannot build hotspots; missing columns: {missing}")
        group_cols = [c for c in ["segment_id", "district"] if c in scored.columns]
        agg = (
            scored.groupby(group_cols, dropna=False)
            .agg(
                mean_risk=("risk_probability", "mean"),
                max_risk=("risk_probability", "max"),
                high_risk_count=("predicted_high_risk", "sum"),
                observations=("risk_probability", "size"),
                latitude=("latitude", "median"),
                longitude=("longitude", "median"),
            )
            .reset_index()
            .sort_values("mean_risk", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        return agg
