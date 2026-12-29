"""Train and evaluate a customer churn classification pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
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
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from pipeline_preprocessing import normalize_column_name, prepare_features


DEFAULT_TRAIN_DATA = Path("dataset/churn-bigml-80.csv")
DEFAULT_TEST_DATA = Path("dataset/churn-bigml-20.csv")
DEFAULT_OUTPUT_DIR = Path("artifacts")


def normalize_target(values: pd.Series, source: Path) -> pd.Series:
    """Convert supported boolean-like churn labels to integer 0/1 labels."""
    label_map = {
        "0": 0,
        "1": 1,
        "false": 0,
        "true": 1,
        "no": 0,
        "yes": 1,
    }
    normalized = values.map(
        lambda value: label_map.get(str(value).strip().lower())
        if pd.notna(value)
        else None
    )
    if normalized.isna().any():
        invalid_values = values[normalized.isna()].unique().tolist()
        raise ValueError(
            f"Target column in {source} contains missing or unsupported labels: "
            f"{invalid_values}"
        )
    return normalized.astype("int8")


def load_dataset(path: Path, target_column: str = "churn") -> tuple[pd.DataFrame, pd.Series]:
    """Load a CSV, normalize its column names, and separate its target."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    if data.empty:
        raise ValueError(f"Dataset is empty: {path}")

    data.columns = [normalize_column_name(column) for column in data.columns]
    if len(set(data.columns)) != len(data.columns):
        raise ValueError(f"Column names are not unique after normalization: {path}")

    normalized_target = normalize_column_name(target_column)
    if normalized_target not in data.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found in {path}. "
            f"Available columns: {data.columns.tolist()}"
        )

    target = normalize_target(data.pop(normalized_target), path)
    if target.nunique() != 2:
        raise ValueError(f"Target column must contain both classes: {path}")
    return data, target


def build_pipeline(
    features: pd.DataFrame, scale_pos_weight: float, random_state: int
) -> Pipeline:
    """Create a leakage-safe preprocessing and classifier pipeline."""
    prepared = prepare_features(features)
    numeric_columns = prepared.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = prepared.select_dtypes(exclude=np.number).columns.tolist()
    if not numeric_columns and not categorical_columns:
        raise ValueError("No usable feature columns were found")

    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "one_hot",
                            OneHotEncoder(drop="first", handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical_columns,
            )
        )

    classifier = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
    )

    return Pipeline(
        steps=[
            ("prepare", FunctionTransformer(prepare_features, validate=False)),
            ("preprocess", ColumnTransformer(transformers=transformers)),
            ("classifier", classifier),
        ]
    )


def evaluate_model(
    pipeline: Pipeline,
    train_features: pd.DataFrame,
    train_target: pd.Series,
    test_features: pd.DataFrame,
    test_target: pd.Series,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Fit the selected pipeline and compute holdout metrics."""
    pipeline.fit(train_features, train_target)
    predictions = pipeline.predict(test_features)
    probabilities = pipeline.predict_proba(test_features)[:, 1]
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(test_target, predictions)),
        "precision": float(precision_score(test_target, predictions, zero_division=0)),
        "recall": float(recall_score(test_target, predictions, zero_division=0)),
        "f1": float(f1_score(test_target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_target, probabilities)),
        "average_precision": float(average_precision_score(test_target, probabilities)),
        "confusion_matrix": confusion_matrix(
            test_target, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            test_target,
            predictions,
            labels=[0, 1],
            target_names=["no_churn", "churn"],
            output_dict=True,
            zero_division=0,
        ),
    }
    return metrics, predictions, probabilities


def train(
    train_path: Path,
    test_path: Path,
    output_dir: Path,
    target_column: str = "churn",
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Cross-validate the selected XGBoost setup, then evaluate on the holdout."""
    train_features, train_target = load_dataset(train_path, target_column)
    test_features, test_target = load_dataset(test_path, target_column)
    if set(train_features.columns) != set(test_features.columns):
        missing = sorted(set(train_features.columns) - set(test_features.columns))
        unexpected = sorted(set(test_features.columns) - set(train_features.columns))
        raise ValueError(
            f"Train and test features differ. Missing from test: {missing}; "
            f"unexpected in test: {unexpected}"
        )
    test_features = test_features[train_features.columns]

    class_counts = train_target.value_counts()
    if cv_folds < 2 or class_counts.min() < cv_folds:
        raise ValueError(
            f"Need at least {cv_folds} samples in each training class for "
            f"{cv_folds}-fold stratified cross-validation; counts: "
            f"{class_counts.sort_index().to_dict()}"
        )
    if test_target.nunique() != 2:
        raise ValueError("Holdout test data must contain both target classes")

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    selected_model = "xgboost"
    scale_pos_weight = float((train_target == 0).sum() / (train_target == 1).sum())
    candidate_scores = {
        selected_model: cross_val_score(
            build_pipeline(train_features, scale_pos_weight, random_state),
            train_features,
            train_target,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
        )
    }
    pipeline = build_pipeline(train_features, scale_pos_weight, random_state)
    holdout_metrics, predictions, probabilities = evaluate_model(
        pipeline, train_features, train_target, test_features, test_target
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / "churn_pipeline.joblib")

    comparison = pd.DataFrame(
        [
            {
                "model": model_name,
                "cv_roc_auc_mean": float(scores.mean()),
                "cv_roc_auc_std": float(scores.std()),
                "cv_roc_auc_folds": scores.tolist(),
                "selected": model_name == selected_model,
            }
            for model_name, scores in candidate_scores.items()
        ]
    ).sort_values("cv_roc_auc_mean", ascending=False)
    comparison.drop(columns="cv_roc_auc_folds").to_csv(
        output_dir / "model_comparison.csv", index=False
    )

    prediction_output = test_features.copy()
    prediction_output["actual_churn"] = test_target.to_numpy()
    prediction_output["predicted_churn"] = predictions.astype(int)
    prediction_output["churn_probability"] = probabilities
    prediction_output.to_csv(output_dir / "test_predictions.csv", index=False)

    results: dict[str, Any] = {
        "selected_model": selected_model,
        "target_column": normalize_column_name(target_column),
        "train_data": str(train_path),
        "test_data": str(test_path),
        "train_rows": len(train_features),
        "test_rows": len(test_features),
        "train_churn_rate": float(train_target.mean()),
        "test_churn_rate": float(test_target.mean()),
        "cv_folds": cv_folds,
        "cv_scoring": "roc_auc",
        "cv_results": {
            model_name: {
                "mean_roc_auc": float(scores.mean()),
                "std_roc_auc": float(scores.std()),
                "fold_roc_auc": scores.tolist(),
            }
            for model_name, scores in candidate_scores.items()
        },
        "holdout_metrics": holdout_metrics,
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the selected XGBoost churn model."
    )
    parser.add_argument("--train-data", type=Path, default=DEFAULT_TRAIN_DATA)
    parser.add_argument("--test-data", type=Path, default=DEFAULT_TEST_DATA)
    parser.add_argument("--target", default="Churn", help="Target column name")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = train(
        train_path=args.train_data,
        test_path=args.test_data,
        output_dir=args.output_dir,
        target_column=args.target,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
    )
    print(f"Selected model: {results['selected_model']}")
    print("Holdout metrics:")
    for metric, value in results["holdout_metrics"].items():
        if metric not in {"confusion_matrix", "classification_report"}:
            print(f"  {metric}: {value:.4f}")
    print(f"Artifacts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
