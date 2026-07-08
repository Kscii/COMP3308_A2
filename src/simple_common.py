from __future__ import annotations

import csv
from dataclasses import dataclass
from math import log2
from pathlib import Path
from typing import Any


ASSIGNMENT_LABEL_ORDER = {"died": 0, "survived": 1}


@dataclass
class SimpleLabeledDataset:
    features: list[list[str]]
    labels: list[str]
    feature_value_sets: list[list[str]]


@dataclass
class SimpleFeatureDataset:
    features: list[list[str]]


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


def read_csv_rows(path: str | Path) -> list[list[str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return [row for row in csv.reader(f)]


def write_csv_rows(path: str | Path, rows: list[list[str]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


def load_labeled_dataset(path: str | Path) -> SimpleLabeledDataset:
    rows = read_csv_rows(path)
    if not rows:
        raise ValueError("Training dataset must not be empty.")
    if len(rows[0]) < 2:
        raise ValueError("Training dataset must contain at least one feature and one label.")

    n_features = len(rows[0]) - 1
    features: list[list[str]] = []
    labels: list[str] = []
    feature_value_sets: list[list[str]] = [[] for _ in range(n_features)]
    seen_values: list[set[str]] = [set() for _ in range(n_features)]

    for row in rows:
        if len(row) != n_features + 1:
            raise ValueError("All training rows must have the same column count.")
        feature_row = row[:-1]
        features.append(feature_row)
        labels.append(row[-1])
        for feature_idx, value in enumerate(feature_row):
            if value not in seen_values[feature_idx]:
                seen_values[feature_idx].add(value)
                feature_value_sets[feature_idx].append(value)

    return SimpleLabeledDataset(
        features=features,
        labels=labels,
        feature_value_sets=feature_value_sets,
    )


def load_feature_dataset(
    path: str | Path,
    expected_feature_count: int | None = None,
) -> SimpleFeatureDataset:
    rows = read_csv_rows(path)
    if expected_feature_count is not None:
        for row in rows:
            if len(row) != expected_feature_count:
                raise ValueError("Testing feature column count does not match training data.")
    return SimpleFeatureDataset(features=rows)


def majority_label(labels: list[str]) -> str:
    if not labels:
        raise ValueError("Cannot take majority vote over an empty label list.")

    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    max_count = max(counts.values())
    candidates = [label for label, count in counts.items() if count == max_count]
    return min(candidates, key=_label_sort_key)


def _label_sort_key(label: str) -> tuple[int, str]:
    return (ASSIGNMENT_LABEL_ORDER.get(label, len(ASSIGNMENT_LABEL_ORDER)), label)


def entropy(labels: list[str]) -> float:
    if not labels:
        return 0.0

    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1

    total = len(labels)
    value = 0.0
    for count in counts.values():
        probability = count / total
        if probability > 0:
            value -= probability * log2(probability)
    return value


def information_gain(
    features: list[list[str]],
    labels: list[str],
    sample_indices: list[int],
    feature_idx: int,
) -> float:
    subset_labels = [labels[i] for i in sample_indices]
    parent_entropy = entropy(subset_labels)
    total_count = len(sample_indices)

    child_labels_by_value: dict[str, list[str]] = {}
    for sample_idx in sample_indices:
        value = features[sample_idx][feature_idx]
        child_labels_by_value.setdefault(value, []).append(labels[sample_idx])

    weighted_child_entropy = 0.0
    for child_labels in child_labels_by_value.values():
        weighted_child_entropy += (len(child_labels) / total_count) * entropy(child_labels)

    return parent_entropy - weighted_child_entropy


def almost_equal(left: float, right: float, tolerance: float = 1e-9) -> bool:
    return abs(left - right) <= tolerance
