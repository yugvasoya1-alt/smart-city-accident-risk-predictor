"""Train and evaluate genuine tabular ML models: Random Forest and XGBoost.

Workflow:
  1. Load + engineer features from a labelled CSV (synthetic demo or genuine licensed data).
  2. Fit preprocessing (imputation / scaling / one-hot) on TRAIN ONLY.
  3. Stratified train / validation / test split; cross-validation on train only.
  4. Optional hyperparameter search (RandomizedSearchCV) scored on CV folds.
  5. Select best model by VALIDATION PR-AUC, report untouched TEST metrics once.

Usage:
    python train_ml.py --data data/smart_city_demo.csv
    python train_ml.py --data data/nyc_motor_vehicle_collisions.csv --tune
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBClassifier

from evaluation import compute_metrics, cross_validate_estimator, save_evaluation_json
from preprocessing import (
    FeaturePipeline,
    engineer_features,
    infer_feature_columns,
    load_dataset,
    stratified_split,
)
from utils.common import DATA_DIR, MODELS_DIR, TARGET_COLUMN, ensure_dirs, provenance_stamp, set_seed, utc_now_iso


def build_estimators(y_train: np.ndarray, seed: int = 42) -> dict[str, object]:
    """Create unfitted Random Forest and XGBoost classifiers with class-imbalance handling."""
    pos = int(np.sum(y_train == 1))
    neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(neg / max(pos, 1))
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=180,
            max_depth=14,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.8,
            min_child_weight=3,
            reg_lambda=2.0,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        ),
    }


RF_SEARCH_SPACE = {
    "n_estimators": [120, 200, 300],
    "max_depth": [8, 12, 16, None],
    "min_samples_leaf": [2, 5, 10],
    "max_features": ["sqrt", 0.5],
}
XGB_SEARCH_SPACE = {
    "n_estimators": [200, 350, 500],
    "max_depth": [4, 5, 7],
    "learning_rate": [0.03, 0.06, 0.1],
    "min_child_weight": [2, 5, 10],
    "subsample": [0.8, 1.0],
}


def train_ml(
    data_path: Path = DATA_DIR / "smart_city_demo.csv",
    output_dir: Path = MODELS_DIR,
    test_size: float = 0.15,
    val_size: float = 0.15,
    cv_folds: int = 3,
    tune: bool = False,
    n_iter: int = 8,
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
    train_idx, val_idx, test_idx = stratified_split(y, val_size=val_size, test_size=test_size, seed=seed)

    pipeline = FeaturePipeline(numeric, categorical, scale=True).fit(engineered.iloc[train_idx])
    X = pipeline.transform(engineered)
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    estimators = build_estimators(y_train, seed=seed)
    metadata: dict = {
        "trained_at_utc": utc_now_iso(),
        "dataset": bundle.provenance,
        "data_path": str(data_path),
        "rows": int(len(engineered)),
        "feature_count": int(X.shape[1]),
        "numeric_input_columns": numeric,
        "categorical_input_columns": categorical,
        "feature_names": pipeline.feature_names_,
        "split": {
            "strategy": "stratified train/validation/test",
            "train": int(len(train_idx)),
            "validation": int(len(val_idx)),
            "test": int(len(test_idx)),
            "train_positive_rate": float(y_train.mean()),
            "validation_positive_rate": float(y_val.mean()),
            "test_positive_rate": float(y_test.mean()),
        },
        "cv_folds": cv_folds,
        "hyperparameter_tuning": tune,
        "models": {},
    }
    evaluation: dict = {"dataset": bundle.provenance, "split": metadata["split"], "models": {}}

    trained_models: dict[str, object] = {}
    for name, base_est in estimators.items():
        fold_start = time.time()
        cv_res = cross_validate_estimator(base_est, X_train, y_train, cv=cv_folds, seed=seed)
        est = base_est
        if tune:
            space = RF_SEARCH_SPACE if name == "RandomForest" else XGB_SEARCH_SPACE
            search = RandomizedSearchCV(
                estimator=base_est,
                param_distributions=space,
                n_iter=n_iter,
                scoring="average_precision",
                cv=cv_folds,
                random_state=seed,
                n_jobs=1,
                refit=True,
                verbose=0,
            )
            search.fit(X_train, y_train)
            est = search.best_estimator_
            cv_res["best_params"] = search.best_params_
            cv_res["best_cv_pr_auc"] = float(search.best_score_)

        est.fit(X_train, y_train)
        trained_models[name] = est
        val_pred = est.predict_proba(X_val)[:, 1]
        test_pred = est.predict_proba(X_test)[:, 1]
        val_metrics = compute_metrics(y_val, val_pred)
        test_metrics = compute_metrics(y_test, test_pred)
        metadata["models"][name] = {
            "cv": cv_res,
            "validation": {k: v for k, v in val_metrics.items() if k != "classification_report"},
            "test": test_metrics,
            "fit_seconds": round(time.time() - fold_start, 2),
            "estimator_params": est.get_params(),
        }
        evaluation["models"][name] = {"validation": val_metrics, "test": test_metrics, "cv": cv_res}
        joblib.dump(est, output_dir / f"{name.lower().replace(' ', '_')}.joblib")
        print(
            f"[{name}] CV PR-AUC={cv_res['pr_auc']['mean']:.4f} | "
            f"Val PR-AUC={val_metrics['pr_auc']:.4f} | "
            f"Test PR-AUC={test_metrics['pr_auc']:.4f} | "
            f"Test F1={test_metrics['f1_score']:.4f}"
        )

    # Model selection uses VALIDATION only; test remains untouched for final reporting.
    best_name = max(metadata["models"], key=lambda n: metadata["models"][n]["validation"]["pr_auc"])
    metadata["best_model"] = best_name
    metadata["selection_criterion"] = "highest validation PR-AUC"
    metadata["total_seconds"] = round(time.time() - t0, 2)

    pipeline.save(output_dir / "feature_pipeline.joblib")
    joblib.dump(trained_models[best_name], output_dir / "best_model.joblib")
    joblib.dump(
        {"X_test": X_test, "y_test": y_test, "test_indices": test_idx},
        output_dir / "test_holdout.joblib",
    )
    save_evaluation_json(evaluation, output_dir / "evaluation_report.json")
    (output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    print(f"Best model (by validation PR-AUC): {best_name} | total {metadata['total_seconds']}s")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RandomForest and XGBoost accident risk models.")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "smart_city_demo.csv")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--tune", action="store_true", help="Enable RandomizedSearchCV hyperparameter search")
    parser.add_argument("--n-iter", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_ml(
        data_path=args.data,
        output_dir=args.output_dir,
        test_size=args.test_size,
        val_size=args.val_size,
        cv_folds=args.cv_folds,
        tune=args.tune,
        n_iter=args.n_iter,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
