"""Train and evaluate a patient-level-split sepsis risk baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

TARGET = "SepsisLabel"


def load_patients(data_dir: Path) -> pd.DataFrame:
    files = sorted(data_dir.rglob("*.psv"))
    if not files:
        raise FileNotFoundError(f"No .psv patient files found under {data_dir}")
    frames = []
    for file in files:
        frame = pd.read_csv(file, sep="|")
        if TARGET not in frame:
            raise ValueError(f"{file} is missing required column {TARGET}")
        frame["_patient_id"] = file.stem
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    data = data.dropna(subset=[TARGET])
    data[TARGET] = data[TARGET].astype("int8")
    return data


def patient_split(X: pd.DataFrame, y: pd.Series, groups: pd.Series):
    # First reserve 20% of patients for the final test set; split the rest
    # into training and validation patients (75% / 25%).
    outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    trainval_idx, test_idx = next(outer.split(X, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=43)
    train_rel, val_rel = next(inner.split(X.iloc[trainval_idx], y.iloc[trainval_idx],
                                          groups.iloc[trainval_idx]))
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]
    return train_idx, val_idx, test_idx


def metrics(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "rows": int(len(y_true)),
        "positive_rows": int(np.sum(y_true)),
        "threshold": float(threshold),
        "average_precision_pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) > 1 else None,
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp": confusion_matrix(y_true, predictions, labels=[0, 1]).tolist(),
        "classification_report": classification_report(y_true, predictions, zero_division=0,
                                                        output_dict=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Folder containing Challenge .psv files (including nested folders)")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    data = load_patients(args.data_dir)
    feature_names = [c for c in data.columns if c not in (TARGET, "_patient_id")]
    X = data[feature_names].apply(pd.to_numeric, errors="coerce")
    y = data[TARGET]
    groups = data["_patient_id"]
    train_idx, val_idx, test_idx = patient_split(X, y, groups)

    # Explicit indicators retain information about which tests were missing.
    # Median values are learned on training data only by the pipeline.
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                       max_leaf_nodes=31, l2_regularization=1.0,
                                       random_state=42),
    )
    train_y = y.iloc[train_idx].to_numpy()
    negatives = int(np.sum(train_y == 0))
    positives = int(np.sum(train_y == 1))
    if positives == 0 or negatives == 0:
        raise ValueError("Training split must contain both SepsisLabel classes. Check dataset and split.")
    # Weighted fitting reduces the effect of the strong class imbalance.
    weights = np.where(train_y == 1, negatives / positives, 1.0)
    model.fit(X.iloc[train_idx], train_y, histgradientboostingclassifier__sample_weight=weights)

    val_probs = model.predict_proba(X.iloc[val_idx])[:, 1]
    thresholds = np.linspace(0.01, 0.99, 99)
    threshold = float(max(thresholds, key=lambda t: f1_score(y.iloc[val_idx], val_probs >= t,
                                                             zero_division=0)))
    test_probs = model.predict_proba(X.iloc[test_idx])[:, 1]
    report = {
        "description": "Hourly-row classification; patient-level train/validation/test separation.",
        "split_patient_counts": {
            "train": int(groups.iloc[train_idx].nunique()),
            "validation": int(groups.iloc[val_idx].nunique()),
            "test": int(groups.iloc[test_idx].nunique()),
        },
        "validation_threshold_selection": "Threshold chosen to maximize validation F1 over 0.01..0.99.",
        "validation": metrics(y.iloc[val_idx].to_numpy(), val_probs, threshold),
        "test": metrics(y.iloc[test_idx].to_numpy(), test_probs, threshold),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": feature_names, "threshold": threshold},
                args.output_dir / "sepsis_model.joblib")
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(args.output_dir / "sepsis_model.joblib"),
                      "metrics": str(args.output_dir / "metrics.json"),
                      "validation": report["validation"], "test": report["test"]}, indent=2))


if __name__ == "__main__":
    main()
