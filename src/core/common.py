from __future__ import annotations

from dataclasses import dataclass
from math import log2
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class EncodedDataset:
    features: np.ndarray
    labels: np.ndarray | None = None
    row_indices: np.ndarray | None = None


@dataclass
class BenchmarkResult:
    predictions: list[str]
    train_time_seconds: float
    predict_time_seconds: float
    total_time_seconds: float
    extras: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "predictions": self.predictions,
            "train_time_seconds": self.train_time_seconds,
            "predict_time_seconds": self.predict_time_seconds,
            "total_time_seconds": self.total_time_seconds,
            **self.extras,
        }


@dataclass
class ReportResult:
    model_name: str
    config: dict[str, Any]
    artifacts: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "config": self.config,
            "artifacts": self.artifacts,
        }


def read_csv_no_header(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, header=None, dtype=str)


def write_csv_no_header(df: pd.DataFrame, path: str | Path) -> None:
    df.to_csv(path, header=False, index=False)


def majority_vote(labels: np.ndarray) -> int:
    unique_labels, counts = np.unique(labels, return_counts=True)
    max_count = np.max(counts)
    candidate_labels = unique_labels[counts == max_count]
    return int(np.min(candidate_labels))


class DatasetEncoder:
    def __init__(
        self,
        is_assignment: bool = False,
        unknown_testing_value: int | None = None,
        label_order: list[str] | tuple[str, ...] | None = None,
    ) -> None:
        self.is_assignment = is_assignment
        self.unknown_testing_value = unknown_testing_value
        self.label_order = list(label_order) if label_order is not None else None
        self.feature_encoders: list[dict[str, int]] = []
        self.inverse_feature_encoders: list[dict[int, str]] = []
        self.feature_value_sets: list[np.ndarray] = []
        self.label_encoder: dict[str, int] = {}
        self.inverse_label_encoder: dict[int, str] = {}
        self.is_fitted: bool = False

    def fit(self, training_df: pd.DataFrame) -> None:
        self.feature_encoders = []
        self.inverse_feature_encoders = []
        self.feature_value_sets = []
        self.label_encoder = {}
        self.inverse_label_encoder = {}

        feature_columns = training_df.columns[:-1]
        label_column = training_df.columns[-1]

        for col in feature_columns:
            feature_values = list(training_df[col].unique())
            encoder = {value: idx for idx, value in enumerate(feature_values)}
            inverse_encoder = {idx: value for value, idx in encoder.items()}
            self.feature_encoders.append(encoder)
            self.inverse_feature_encoders.append(inverse_encoder)
            self.feature_value_sets.append(np.array(list(encoder.values()), dtype=int))

        label_values = list(training_df[label_column].unique())
        if self.label_order is not None:
            missing_labels = [label for label in label_values if label not in self.label_order]
            if missing_labels:
                raise ValueError(f"label_order is missing labels from training data: {missing_labels}")
            ordered_label_values = list(self.label_order)
        elif self.is_assignment:
            ordered_label_values = ["died", "survived"]
        else:
            ordered_label_values = label_values

        self.label_encoder = {label: idx for idx, label in enumerate(ordered_label_values)}
        self.inverse_label_encoder = {idx: label for label, idx in self.label_encoder.items()}
        self.is_fitted = True

    def transform_training(self, training_df: pd.DataFrame) -> EncodedDataset:
        if not self.is_fitted:
            raise ValueError("DatasetEncoder must be fitted before transform_training().")

        feature_columns = training_df.columns[:-1]
        label_column = training_df.columns[-1]
        if len(feature_columns) != len(self.feature_encoders):
            raise ValueError("Feature column count does not match fitted encoder.")

        features = np.zeros((len(training_df), len(feature_columns)), dtype=int)

        for feature_idx, col in enumerate(feature_columns):
            encoder = self.feature_encoders[feature_idx]
            encoded_column = training_df[col].map(encoder)
            if encoded_column.isnull().any():
                unknown_values = training_df.loc[encoded_column.isnull(), col].unique().tolist()
                raise ValueError(
                    f"Unknown feature values found in training column {col}: {unknown_values}"
                )
            features[:, feature_idx] = encoded_column.to_numpy(dtype=int)

        encoded_labels = training_df[label_column].map(self.label_encoder)
        if encoded_labels.isnull().any():
            unknown_labels = training_df.loc[
                encoded_labels.isnull(), label_column
            ].unique().tolist()
            raise ValueError(f"Unknown label values found in training data: {unknown_labels}")

        labels = encoded_labels.to_numpy(dtype=int)
        row_indices = np.arange(len(training_df), dtype=int)
        return EncodedDataset(features=features, labels=labels, row_indices=row_indices)

    def transform_testing(self, testing_df: pd.DataFrame) -> EncodedDataset:
        if not self.is_fitted:
            raise ValueError("DatasetEncoder must be fitted before transform_testing().")

        feature_columns = testing_df.columns
        if len(feature_columns) != len(self.feature_encoders):
            raise ValueError("Testing feature column count does not match fitted encoder.")

        features = np.zeros((len(testing_df), len(feature_columns)), dtype=int)

        for feature_idx, col in enumerate(feature_columns):
            encoder = self.feature_encoders[feature_idx]
            encoded_column = testing_df[col].map(encoder)
            if encoded_column.isnull().any():
                if self.unknown_testing_value is None:
                    unknown_values = testing_df.loc[encoded_column.isnull(), col].unique().tolist()
                    raise ValueError(
                        f"Unknown feature values found in testing column {col}: {unknown_values}"
                    )
                encoded_column = encoded_column.fillna(self.unknown_testing_value)
            features[:, feature_idx] = encoded_column.to_numpy(dtype=int)

        row_indices = np.arange(len(testing_df), dtype=int)
        return EncodedDataset(features=features, labels=None, row_indices=row_indices)

    def fit_transform_training(self, training_df: pd.DataFrame) -> EncodedDataset:
        self.fit(training_df)
        return self.transform_training(training_df)

    def inverse_transform_labels(self, labels: np.ndarray) -> list[str]:
        if not self.is_fitted:
            raise ValueError("DatasetEncoder must be fitted before inverse_transform_labels().")
        return [self.inverse_label_encoder[int(label)] for label in labels]


def entropy(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)

    value = 0.0
    for p in probabilities:
        if p > 0:
            value -= float(p) * log2(float(p))
    return value


def information_gain_for_encoded_feature(
    features: np.ndarray,
    labels: np.ndarray,
    sample_indices: np.ndarray,
    feature_idx: int,
) -> float:
    subset_labels = labels[sample_indices]
    parent_entropy = entropy(subset_labels)
    feature_values = features[sample_indices, feature_idx]
    total_count = len(sample_indices)

    weighted_child_entropy = 0.0
    for value in np.unique(feature_values):
        child_mask = feature_values == value
        child_indices = sample_indices[child_mask]
        child_labels = labels[child_indices]
        weighted_child_entropy += (len(child_indices) / total_count) * entropy(child_labels)

    return parent_entropy - weighted_child_entropy


def compute_binary_metrics(
    y_true: list[str],
    y_pred: list[str],
    positive_label: str = "died",
) -> dict[str, float | int]:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    tp = tn = fp = fn = 0
    for true_label, pred_label in zip(y_true, y_pred):
        if true_label == positive_label and pred_label == positive_label:
            tp += 1
        elif true_label != positive_label and pred_label != positive_label:
            tn += 1
        elif true_label != positive_label and pred_label == positive_label:
            fp += 1
        else:
            fn += 1

    total = len(y_true)
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def format_seconds(value: float) -> str:
    return f"{value:.6f}"


def summarize_numeric_metrics(values: list[float]) -> dict[str, float]:
    if len(values) == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
    arr = np.array(values, dtype=float)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }
