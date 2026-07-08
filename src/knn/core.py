from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

import numpy as np

from core.common import (
    BenchmarkResult,
    DatasetEncoder,
    EncodedDataset,
    ReportResult,
    information_gain_for_encoded_feature,
    majority_vote,
    read_csv_no_header,
)

KNN_DEFAULT_K = 5
KNN_PLUS_EPSILON = 1e-9
DEFAULT_LABEL_ORDER = ["died", "survived"]


def _build_encoder(label_order: list[str] | tuple[str, ...] | None = None) -> DatasetEncoder:
    return DatasetEncoder(
        unknown_testing_value=-1,
        label_order=label_order if label_order is not None else DEFAULT_LABEL_ORDER,
    )


class FeatureWeightStrategy(Protocol):
    def compute(self, dataset: EncodedDataset) -> np.ndarray: ...


class VoteStrategy(Protocol):
    def choose_label(
        self,
        training_data: EncodedDataset,
        neighbor_indices: np.ndarray,
        distances: np.ndarray,
    ) -> int: ...


class NoFeatureWeightsStrategy:
    def compute(self, dataset: EncodedDataset) -> np.ndarray:
        return np.ones(dataset.features.shape[1], dtype=float)


class InformationGainFeatureWeightsStrategy:
    def compute(self, dataset: EncodedDataset) -> np.ndarray:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")

        n_features = dataset.features.shape[1]
        gains = np.zeros(n_features, dtype=float)
        sample_indices = np.arange(len(dataset.features), dtype=int)

        for feature_idx in range(n_features):
            gains[feature_idx] = information_gain_for_encoded_feature(
                dataset.features,
                dataset.labels,
                sample_indices,
                feature_idx,
            )

        total_gain = np.sum(gains)
        if np.isclose(total_gain, 0.0):
            return np.ones(n_features, dtype=float)
        return gains / total_gain


class UniformMajorityVoteStrategy:
    def choose_label(
        self,
        training_data: EncodedDataset,
        neighbor_indices: np.ndarray,
        distances: np.ndarray,
    ) -> int:
        if training_data.labels is None:
            raise ValueError("Training labels are not available.")
        topk_labels = training_data.labels[neighbor_indices]
        return majority_vote(topk_labels)


class DistanceWeightedVoteStrategy:
    def __init__(self, epsilon: float = KNN_PLUS_EPSILON) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        self.epsilon = epsilon

    def choose_label(
        self,
        training_data: EncodedDataset,
        neighbor_indices: np.ndarray,
        distances: np.ndarray,
    ) -> int:
        if training_data.labels is None:
            raise ValueError("Training labels are not available.")

        topk_labels = training_data.labels[neighbor_indices]
        topk_distances = distances[neighbor_indices]
        class_weights: dict[int, float] = {}

        for label, distance in zip(topk_labels, topk_distances):
            vote_weight = 1.0 / (float(distance) + self.epsilon)
            label_int = int(label)
            class_weights[label_int] = class_weights.get(label_int, 0.0) + vote_weight

        max_weight = max(class_weights.values())
        candidate_labels = [
            label for label, total_weight in class_weights.items()
            if np.isclose(total_weight, max_weight)
        ]
        return int(min(candidate_labels))


@dataclass
class KNNConfig:
    k: int
    use_feature_weights: bool
    vote_mode: str
    epsilon: float = KNN_PLUS_EPSILON


class BaseKNNClassifier:
    def __init__(
        self,
        config: KNNConfig,
        feature_weight_strategy: FeatureWeightStrategy,
        vote_strategy: VoteStrategy,
    ) -> None:
        if config.k <= 0:
            raise ValueError("k must be a positive integer.")

        self.config = config
        self.feature_weight_strategy = feature_weight_strategy
        self.vote_strategy = vote_strategy
        self.training_data: EncodedDataset | None = None
        self.feature_weights: np.ndarray | None = None

    def fit(self, dataset: EncodedDataset) -> None:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")
        if dataset.row_indices is None:
            raise ValueError("Training dataset must contain row_indices.")
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if len(dataset.features) == 0:
            raise ValueError("Training dataset must not be empty.")
        if self.config.k > len(dataset.features):
            raise ValueError("k must not be greater than the number of training samples.")

        self.training_data = dataset
        self.feature_weights = self.feature_weight_strategy.compute(dataset)

    def predict(self, testing_dataset: EncodedDataset) -> np.ndarray:
        if self.training_data is None:
            raise ValueError("BaseKNNClassifier must be fitted before predict().")

        predictions = np.zeros(len(testing_dataset.features), dtype=int)
        for i, one_feature_row in enumerate(testing_dataset.features):
            predictions[i] = self.predict_one(one_feature_row)
        return predictions

    def predict_one(self, one_feature_row: np.ndarray) -> int:
        if self.training_data is None:
            raise ValueError("BaseKNNClassifier must be fitted before predict_one().")

        distances = self._compute_distances(one_feature_row)
        neighbor_indices = self._sorted_neighbor_indices(distances)
        return self.vote_strategy.choose_label(self.training_data, neighbor_indices, distances)

    def _compute_distances(self, one_feature_row: np.ndarray) -> np.ndarray:
        if self.training_data is None or self.feature_weights is None:
            raise ValueError("Training data or feature weights are not available.")

        diff_matrix = (self.training_data.features != one_feature_row).astype(float)
        weighted_diff = diff_matrix * self.feature_weights
        weighted_sum = np.sum(weighted_diff, axis=1)
        return np.sqrt(weighted_sum)

    def _sorted_neighbor_indices(self, distances: np.ndarray) -> np.ndarray:
        if self.training_data is None or self.training_data.row_indices is None:
            raise ValueError("Training data or row indices are not available.")

        sort_order = np.lexsort((self.training_data.row_indices, distances))
        return sort_order[: self.config.k]


class KNNClassifier(BaseKNNClassifier):
    def __init__(self, k: int) -> None:
        super().__init__(
            config=KNNConfig(k=k, use_feature_weights=False, vote_mode="uniform_majority"),
            feature_weight_strategy=NoFeatureWeightsStrategy(),
            vote_strategy=UniformMajorityVoteStrategy(),
        )


class KNNPlusClassifier(BaseKNNClassifier):
    def __init__(self, k: int, epsilon: float = KNN_PLUS_EPSILON) -> None:
        super().__init__(
            config=KNNConfig(
                k=k,
                use_feature_weights=True,
                vote_mode="distance_weighted",
                epsilon=epsilon,
            ),
            feature_weight_strategy=InformationGainFeatureWeightsStrategy(),
            vote_strategy=DistanceWeightedVoteStrategy(epsilon=epsilon),
        )


def classify_knn(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNClassifier(k=k)
    classifier.fit(encoded_training_data)
    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def classify_knn_plus(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNPlusClassifier(k=k)
    classifier.fit(encoded_training_data)
    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def benchmark_knn(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNClassifier(k=k)

    train_start = perf_counter()
    classifier.fit(encoded_training_data)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predicted_label_ids = classifier.predict(encoded_testing_data)
    predictions = encoder.inverse_transform_labels(predicted_label_ids)
    predict_time_seconds = perf_counter() - predict_start

    result = BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": "MyKNN",
            "k": k,
            "vote_mode": classifier.config.vote_mode,
        },
    )
    return result.to_dict()


def benchmark_knn_plus(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNPlusClassifier(k=k)

    train_start = perf_counter()
    classifier.fit(encoded_training_data)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predicted_label_ids = classifier.predict(encoded_testing_data)
    predictions = encoder.inverse_transform_labels(predicted_label_ids)
    predict_time_seconds = perf_counter() - predict_start

    feature_weights = None
    if classifier.feature_weights is not None:
        feature_weights = classifier.feature_weights.tolist()

    result = BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": "MyKNN+",
            "k": k,
            "vote_mode": classifier.config.vote_mode,
            "feature_weights": feature_weights,
        },
    )
    return result.to_dict()


def report_knn(
    training_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    classifier = KNNClassifier(k=k)
    classifier.fit(encoded_training_data)

    result = ReportResult(
        model_name="MyKNN",
        config={"k": k, "vote_mode": classifier.config.vote_mode},
        artifacts={"feature_weights": None},
    )
    return result.to_dict()


def report_knn_plus(
    training_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    classifier = KNNPlusClassifier(k=k)
    classifier.fit(encoded_training_data)

    feature_weights = None
    if classifier.feature_weights is not None:
        feature_weights = classifier.feature_weights.tolist()

    result = ReportResult(
        model_name="MyKNN+",
        config={
            "k": k,
            "vote_mode": classifier.config.vote_mode,
            "epsilon": classifier.config.epsilon,
        },
        artifacts={"feature_weights": feature_weights},
    )
    return result.to_dict()
