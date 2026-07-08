from __future__ import annotations

from math import sqrt
from time import perf_counter

from simple_common import (
    BenchmarkResult,
    SimpleFeatureDataset,
    SimpleLabeledDataset,
    load_feature_dataset,
    load_labeled_dataset,
    majority_label,
)

__all__ = ["SimpleKNNClassifier", "classify_knn_simple", "benchmark_knn_simple"]


class SimpleKNNClassifier:
    """Minimal KNN using csv/list/string comparisons only."""

    def __init__(self, k: int) -> None:
        if k <= 0:
            raise ValueError("k must be a positive integer.")
        self.k = k
        self.training_data: SimpleLabeledDataset | None = None

    def fit(self, dataset: SimpleLabeledDataset) -> None:
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if not dataset.features:
            raise ValueError("Training dataset must not be empty.")
        if self.k > len(dataset.features):
            raise ValueError("k must not be greater than the number of training samples.")
        self.training_data = dataset

    def predict(self, testing_dataset: SimpleFeatureDataset) -> list[str]:
        return [self.predict_one(row) for row in testing_dataset.features]

    def predict_one(self, one_feature_row: list[str]) -> str:
        if self.training_data is None:
            raise ValueError("SimpleKNNClassifier must be fitted before predict_one().")

        distances: list[tuple[float, int]] = []
        for row_idx, train_row in enumerate(self.training_data.features):
            mismatch_count = 0
            for feature_idx, train_value in enumerate(train_row):
                if train_value != one_feature_row[feature_idx]:
                    mismatch_count += 1
            distances.append((sqrt(mismatch_count), row_idx))

        distances.sort(key=lambda item: (item[0], item[1]))
        top_labels = [self.training_data.labels[row_idx] for _, row_idx in distances[: self.k]]
        return majority_label(top_labels)


def classify_knn_simple(training_file: str, testing_file: str, k: int) -> list[str]:
    training_data = load_labeled_dataset(training_file)
    testing_data = load_feature_dataset(testing_file, expected_feature_count=len(training_data.features[0]))

    classifier = SimpleKNNClassifier(k=k)
    classifier.fit(training_data)
    return classifier.predict(testing_data)


def benchmark_knn_simple(training_file: str, testing_file: str, k: int) -> dict:
    training_data = load_labeled_dataset(training_file)
    testing_data = load_feature_dataset(testing_file, expected_feature_count=len(training_data.features[0]))

    classifier = SimpleKNNClassifier(k=k)

    train_start = perf_counter()
    classifier.fit(training_data)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predictions = classifier.predict(testing_data)
    predict_time_seconds = perf_counter() - predict_start

    return BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": "MyKNN-simple",
            "k": k,
            "vote_mode": "uniform_majority",
        },
    ).to_dict()
