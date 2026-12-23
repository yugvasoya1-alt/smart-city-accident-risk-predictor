"""Genuine chronological TensorFlow/Keras LSTM training for accident risk forecasting.

Unlike the tabular models, the LSTM learns from ordered temporal sequences:
    X[i] = engineered features of the previous `sequence_length` hours for one road segment
    y[i] = accident risk label at hour i (never included in X[i])

Train / validation / test are separated strictly by timestamp (earliest / middle / latest),
so the model is validated and tested on future time periods.

Usage:
    python train_dl.py --data data/smart_city_demo.csv --sequence-length 12 --epochs 20
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from evaluation import compute_metrics, save_evaluation_json
from preprocessing import (
    FeaturePipeline,
    build_sequences,
    engineer_features,
    infer_feature_columns,
    load_dataset,
)
from utils.common import DATA_DIR, MODELS_DIR, TARGET_COLUMN, ensure_dirs, set_seed, utc_now_iso


def build_lstm_model(sequence_length: int, n_features: int, learning_rate: float = 1e-3) -> keras.Model:
    inputs = keras.Input(shape=(sequence_length, n_features), name="hourly_history")
    x = layers.LSTM(64, return_sequences=True, dropout=0.2, name="lstm_1")(inputs)
    x = layers.LSTM(32, dropout=0.2, name="lstm_2")(x)
    x = layers.Dense(32, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.25, name="dropout")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="risk_probability")(x)
    model = keras.Model(inputs=inputs, outputs=outputs, name="chronological_accident_lstm")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(curve="PR", name="pr_auc"),
        ],
    )
    return model


def split_sequences_chronologically(
    end_timestamps: np.ndarray,
    val_cut: np.datetime64,
    test_cut: np.datetime64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign each sequence to train/val/test using the timestamp of its prediction hour."""
    train = np.flatnonzero(end_timestamps < val_cut)
    val = np.flatnonzero((end_timestamps >= val_cut) & (end_timestamps < test_cut))
    test = np.flatnonzero(end_timestamps >= test_cut)
    if min(len(train), len(val), len(test)) == 0:
        raise ValueError("Chronological sequence split produced an empty set; use more history.")
    return train, val, test


def train_dl(
    data_path: Path = DATA_DIR / "smart_city_demo.csv",
    output_dir: Path = MODELS_DIR,
    sequence_length: int = 12,
    epochs: int = 20,
    batch_size: int = 128,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    ensure_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bundle = load_dataset(data_path)
    engineered = engineer_features(bundle.df)
    numeric, categorical = infer_feature_columns(engineered)
    y = engineered[TARGET_COLUMN].to_numpy(dtype=int)
    timestamps = engineered["timestamp"].to_numpy()

    order = np.argsort(timestamps, kind="mergesort")
    n = len(order)
    val_cut = timestamps[order[int(n * (1.0 - val_fraction - test_fraction))]]
    test_cut = timestamps[order[int(n * (1.0 - test_fraction))]]
    train_row_idx = order[timestamps[order] < val_cut]

    # Preprocessing fitted strictly on the training time period.
    pipeline = FeaturePipeline(numeric, categorical, scale=True).fit(engineered.iloc[train_row_idx])
    X = pipeline.transform(engineered)
    X_seq, y_seq, end_idx = build_sequences(engineered, X, y, sequence_length=sequence_length)
    end_ts = timestamps[end_idx]
    tr_seq, va_seq, te_seq = split_sequences_chronologically(end_ts, val_cut, test_cut)

    X_tr, y_tr = X_seq[tr_seq], y_seq[tr_seq]
    X_va, y_va = X_seq[va_seq], y_seq[va_seq]
    X_te, y_te = X_seq[te_seq], y_seq[te_seq]

    pos = int(np.sum(y_tr == 1))
    neg = int(np.sum(y_tr == 0))
    class_weight = {0: 1.0, 1: float(neg / max(pos, 1))}
    model = build_lstm_model(sequence_length, X_seq.shape[2])
    checkpoint = output_dir / "lstm_model.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc", mode="max", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ModelCheckpoint(
            str(checkpoint), monitor="val_pr_auc", mode="max", save_best_only=True, verbose=0
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=1),
    ]
    history = model.fit(
        X_tr,
        y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    # Reload epoch with the best validation PR-AUC before final test evaluation.
    if checkpoint.exists():
        model = keras.models.load_model(str(checkpoint))

    val_prob = model.predict(X_va, batch_size=512, verbose=0).ravel()
    test_prob = model.predict(X_te, batch_size=512, verbose=0).ravel()
    val_metrics = compute_metrics(y_va, val_prob)
    test_metrics = compute_metrics(y_te, test_prob)

    pipeline.save(output_dir / "dl_feature_pipeline.joblib")
    metadata = {
        "trained_at_utc": utc_now_iso(),
        "model_type": "TensorFlow/Keras two-layer LSTM",
        "dataset": bundle.provenance,
        "sequence_length": sequence_length,
        "n_features": int(X_seq.shape[2]),
        "feature_names": pipeline.feature_names_,
        "chronological_cutoffs": {"validation_from": str(val_cut), "test_from": str(test_cut)},
        "split": {
            "strategy": "strict chronological (train earliest, validation middle, test latest)",
            "train_sequences": int(len(X_tr)),
            "validation_sequences": int(len(X_va)),
            "test_sequences": int(len(X_te)),
            "train_positive_rate": float(y_tr.mean()),
            "validation_positive_rate": float(y_va.mean()),
            "test_positive_rate": float(y_te.mean()),
        },
        "epochs_run": int(len(history.history["loss"])),
        "batch_size": batch_size,
        "class_weight": class_weight,
        "validation": {k: v for k, v in val_metrics.items() if k != "classification_report"},
        "test": test_metrics,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "total_seconds": round(time.time() - t0, 2),
    }
    (output_dir / "dl_training_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    save_evaluation_json(
        {
            "dataset": bundle.provenance,
            "model": "Chronological LSTM",
            "split": metadata["split"],
            "validation": val_metrics,
            "test": test_metrics,
            "history": metadata["history"],
        },
        output_dir / "dl_evaluation_report.json",
    )
    print(f"[Chronological LSTM] Val PR-AUC={val_metrics['pr_auc']:.4f} | "
          f"Test PR-AUC={test_metrics['pr_auc']:.4f} | Test F1={test_metrics['f1_score']:.4f}")
    print(f"Total training time: {metadata['total_seconds']}s | checkpoint: {checkpoint}")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train chronological Keras LSTM for accident risk.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "smart_city_demo.csv")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--sequence-length", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_dl(
        data_path=args.data,
        output_dir=args.output_dir,
        sequence_length=args.sequence_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
