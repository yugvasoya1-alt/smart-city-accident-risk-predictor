""" genuine model evaluation: classification metrics, PR-AUC, confusion matrix and CV.

No metric is hardcoded; every number is computed from model predictions on held-out data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from utils.common import write_json


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, PR-AUC, ROC-AUC and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": cm.tolist(),
        "support": {"class_0": int(tn + fn), "class_1": int(fp + tp)},
        "predicted_positive_rate": float(y_pred.mean()),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["low_risk", "high_risk"], output_dict=True, zero_division=0
        ),
    }


def cross_validate_estimator(
    estimator: Any,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray,
    cv: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified K-fold CV on training data; reports mean +/- std for key metrics."""
    cv = min(cv, int(np.min(np.bincount(np.asarray(y, dtype=int)))))
    if cv < 2:
        raise ValueError("Not enough samples per class for cross-validation.")
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)
    scores = cross_validate(
        clone(estimator),
        X,
        np.asarray(y, dtype=int),
        cv=splitter,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
        },
        n_jobs=1,
        return_train_score=False,
    )
    out: dict[str, Any] = {"folds": cv}
    for key in ("accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"):
        vals = np.asarray(scores[f"test_{key}"], dtype=float)
        out[key] = {"mean": float(vals.mean()), "std": float(vals.std()), "fold_scores": vals.tolist()}
    return out


def confusion_matrix_figure(cm: list[list[int]] | np.ndarray, title: str = "Confusion Matrix") -> go.Figure:
    cm = np.asarray(cm, dtype=int)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted Low", "Predicted High"],
            y=["Actual Low", "Actual High"],
            colorscale="Blues",
            text=cm.astype(str),
            texttemplate="%{text}",
            textfont={"size": 18},
            colorbar={"title": "Count"},
        )
    )
    fig.update_layout(title=title, xaxis_title="Prediction", yaxis_title="Ground truth", height=420)
    return fig


def metrics_comparison_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build a tidy comparison table from {model_name: evaluation_dict}."""
    rows = []
    for name, res in results.items():
        rows.append(
            {
                "Model": name,
                "Accuracy": res.get("accuracy", np.nan),
                "Precision": res.get("precision", np.nan),
                "Recall": res.get("recall", np.nan),
                "F1-score": res.get("f1_score", np.nan),
                "PR-AUC": res.get("pr_auc", np.nan),
                "ROC-AUC": res.get("roc_auc", np.nan),
            }
        )
    return pd.DataFrame(rows).set_index("Model")


def save_evaluation_json(
    results: dict[str, Any], path: Path | str = Path("models/evaluation_report.json")
) -> None:
    write_json(Path(path), results)
