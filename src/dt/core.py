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

DT_PLUS_MAX_DEPTH = 5
DT_PLUS_MIN_SAMPLES_SPLIT = 3
DT_PLUS_MIN_GAIN = 0.01
DEFAULT_LABEL_ORDER = ["died", "survived"]


def _build_encoder(label_order: list[str] | tuple[str, ...] | None = None) -> DatasetEncoder:
    return DatasetEncoder(
        unknown_testing_value=-1,
        label_order=label_order if label_order is not None else DEFAULT_LABEL_ORDER,
    )


@dataclass
class DTNode:
    is_leaf: bool
    predicted_label: int
    split_feature_idx: int | None = None
    children: dict[int, "DTNode"] | None = None


class StoppingPolicy(Protocol):
    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool: ...


class StandardStoppingPolicy:
    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool:
        return False


class PrePruningStoppingPolicy:
    def __init__(self, max_depth: int, min_samples_split: int, min_gain: float) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain

    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool:
        if depth >= self.max_depth:
            return True
        if len(sample_indices) < self.min_samples_split:
            return True
        if best_gain is not None and best_gain < self.min_gain:
            return True
        return False


@dataclass
class DTConfig:
    model_name: str
    split_criterion: str
    stopping_policy_name: str
    max_depth: int | None = None
    min_samples_split: int | None = None
    min_gain: float | None = None


class BaseDecisionTreeClassifier:
    def __init__(self, config: DTConfig, stopping_policy: StoppingPolicy) -> None:
        self.config = config
        self.stopping_policy = stopping_policy
        self.training_data: EncodedDataset | None = None
        self.feature_value_sets: list[np.ndarray] | None = None
        self.root: DTNode | None = None

    def fit(self, dataset: EncodedDataset, feature_value_sets: list[np.ndarray]) -> None:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if len(dataset.features) == 0:
            raise ValueError("Training dataset must not be empty.")

        self.training_data = dataset
        self.feature_value_sets = feature_value_sets

        all_sample_indices = np.arange(len(dataset.features), dtype=int)
        all_feature_indices = np.arange(dataset.features.shape[1], dtype=int)
        default_label = self._majority_label(all_sample_indices)

        self.root = self._build_tree(
            sample_indices=all_sample_indices,
            available_feature_indices=all_feature_indices,
            default_label=default_label,
            depth=0,
        )

    def predict(self, testing_dataset: EncodedDataset) -> np.ndarray:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before predict().")

        predictions = np.zeros(len(testing_dataset.features), dtype=int)
        for i, one_feature_row in enumerate(testing_dataset.features):
            predictions[i] = self.predict_one(one_feature_row)
        return predictions

    def predict_one(self, one_feature_row: np.ndarray) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before predict_one().")

        current = self.root
        while not current.is_leaf:
            if current.split_feature_idx is None or current.children is None:
                raise ValueError("Invalid tree structure: non-leaf node is incomplete.")

            feature_value = int(one_feature_row[current.split_feature_idx])
            if feature_value not in current.children:
                return current.predicted_label
            current = current.children[feature_value]

        return current.predicted_label

    def _build_tree(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        default_label: int,
        depth: int,
    ) -> DTNode:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        if self.feature_value_sets is None:
            raise ValueError("Feature value sets are not available.")

        if len(sample_indices) == 0:
            return DTNode(is_leaf=True, predicted_label=default_label)

        current_majority_label = self._majority_label(sample_indices)

        if self._all_same_label(sample_indices):
            pure_label = int(self.training_data.labels[sample_indices[0]])
            return DTNode(is_leaf=True, predicted_label=pure_label)

        if self._cannot_split_further(sample_indices, available_feature_indices):
            return DTNode(is_leaf=True, predicted_label=current_majority_label)

        best_feature_idx, best_gain = self._choose_best_feature(
            sample_indices=sample_indices,
            available_feature_indices=available_feature_indices,
        )

        if self.stopping_policy.should_stop(
            features=self.training_data.features,
            labels=self.training_data.labels,
            sample_indices=sample_indices,
            available_feature_indices=available_feature_indices,
            depth=depth,
            best_gain=best_gain,
        ):
            return DTNode(is_leaf=True, predicted_label=current_majority_label)

        children: dict[int, DTNode] = {}
        split_result = self._split_indices_by_feature(sample_indices, best_feature_idx)

        next_available_features = available_feature_indices[
            available_feature_indices != best_feature_idx
        ]

        for feature_value in self.feature_value_sets[best_feature_idx]:
            feature_value_int = int(feature_value)
            child_sample_indices = split_result.get(feature_value_int, np.array([], dtype=int))
            child_node = self._build_tree(
                sample_indices=child_sample_indices,
                available_feature_indices=next_available_features,
                default_label=current_majority_label,
                depth=depth + 1,
            )
            children[feature_value_int] = child_node

        return DTNode(
            is_leaf=False,
            predicted_label=current_majority_label,
            split_feature_idx=best_feature_idx,
            children=children,
        )

    def _choose_best_feature(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
    ) -> tuple[int, float]:
        best_feature_idx: int | None = None
        best_gain = -float("inf")

        for feature_idx in available_feature_indices:
            gain = self._information_gain(sample_indices, int(feature_idx))
            if gain > best_gain or (
                np.isclose(gain, best_gain)
                and (best_feature_idx is None or int(feature_idx) < best_feature_idx)
            ):
                best_gain = gain
                best_feature_idx = int(feature_idx)

        if best_feature_idx is None:
            raise ValueError("No valid feature found for splitting.")
        return best_feature_idx, best_gain

    def _information_gain(self, sample_indices: np.ndarray, feature_idx: int) -> float:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        return information_gain_for_encoded_feature(
            self.training_data.features,
            self.training_data.labels,
            sample_indices,
            feature_idx,
        )

    def _split_indices_by_feature(
        self,
        sample_indices: np.ndarray,
        feature_idx: int,
    ) -> dict[int, np.ndarray]:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        feature_values = self.training_data.features[sample_indices, feature_idx]
        split_result: dict[int, list[int]] = {}
        for local_pos, feature_value in enumerate(feature_values):
            feature_value_int = int(feature_value)
            original_sample_idx = int(sample_indices[local_pos])
            split_result.setdefault(feature_value_int, []).append(original_sample_idx)

        return {
            feature_value: np.array(indices, dtype=int)
            for feature_value, indices in split_result.items()
        }

    def _majority_label(self, sample_indices: np.ndarray) -> int:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        subset_labels = self.training_data.labels[sample_indices]
        return majority_vote(subset_labels)

    def _all_same_label(self, sample_indices: np.ndarray) -> bool:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        subset_labels = self.training_data.labels[sample_indices]
        return np.all(subset_labels == subset_labels[0]) # type: ignore

    def _cannot_split_further(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
    ) -> bool:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        if len(available_feature_indices) == 0:
            return True

        for feature_idx in available_feature_indices:
            feature_values = self.training_data.features[sample_indices, int(feature_idx)]
            if not np.all(feature_values == feature_values[0]):
                return False
        return True

    def tree_to_lines(
        self,
        feature_value_decoders: list[dict[int, str]] | None = None,
        label_decoder: dict[int, str] | None = None,
    ) -> list[str]:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before tree_to_lines().")
        lines: list[str] = []
        self._tree_to_lines_recursive(
            node=self.root,
            depth=0,
            lines=lines,
            feature_value_decoders=feature_value_decoders,
            label_decoder=label_decoder,
        )
        return lines

    def _tree_to_lines_recursive(
        self,
        node: DTNode,
        depth: int,
        lines: list[str],
        feature_value_decoders: list[dict[int, str]] | None = None,
        label_decoder: dict[int, str] | None = None,
    ) -> None:
        indent = "  " * depth
        if node.is_leaf:
            leaf_label_text = f"label={node.predicted_label}"
            if label_decoder is not None and node.predicted_label in label_decoder:
                leaf_label_text = f"label={node.predicted_label}[{label_decoder[node.predicted_label]}]"
            lines.append(f"{indent}Leaf({leaf_label_text})")
            return

        if node.split_feature_idx is None or node.children is None:
            raise ValueError("Invalid tree structure: non-leaf node is incomplete.")

        fallback_label_text = f"fallback_label={node.predicted_label}"
        if label_decoder is not None and node.predicted_label in label_decoder:
            fallback_label_text = (
                f"fallback_label={node.predicted_label}[{label_decoder[node.predicted_label]}]"
            )

        lines.append(f"{indent}Node(feature={node.split_feature_idx}, {fallback_label_text})")
        for feature_value in sorted(node.children.keys()):
            value_text = f"value={feature_value}"
            if (
                feature_value_decoders is not None
                and node.split_feature_idx < len(feature_value_decoders)
                and feature_value in feature_value_decoders[node.split_feature_idx]
            ):
                original_value = feature_value_decoders[node.split_feature_idx][feature_value]
                value_text = f"value={feature_value}[{original_value}]"

            lines.append(f"{indent}  {value_text}")
            self._tree_to_lines_recursive(
                node=node.children[feature_value],
                depth=depth + 2,
                lines=lines,
                feature_value_decoders=feature_value_decoders,
                label_decoder=label_decoder,
            )

    def get_tree_depth(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before get_tree_depth().")
        return self._get_tree_depth_recursive(self.root)

    def _get_tree_depth_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 0
        if node.children is None or len(node.children) == 0:
            return 0
        return 1 + max(self._get_tree_depth_recursive(child) for child in node.children.values())

    def count_nodes(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before count_nodes().")
        return self._count_nodes_recursive(self.root)

    def _count_nodes_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 1
        if node.children is None:
            return 1
        return 1 + sum(self._count_nodes_recursive(child) for child in node.children.values())

    def count_leaves(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before count_leaves().")
        return self._count_leaves_recursive(self.root)

    def _count_leaves_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 1
        if node.children is None:
            return 1
        return sum(self._count_leaves_recursive(child) for child in node.children.values())


class DecisionTreeClassifier(BaseDecisionTreeClassifier):
    def __init__(self) -> None:
        super().__init__(
            config=DTConfig(
                model_name="MyDT",
                split_criterion="information_gain",
                stopping_policy_name="standard_id3",
            ),
            stopping_policy=StandardStoppingPolicy(),
        )


class DecisionTreePlusClassifier(BaseDecisionTreeClassifier):
    def __init__(
        self,
        max_depth: int = DT_PLUS_MAX_DEPTH,
        min_samples_split: int = DT_PLUS_MIN_SAMPLES_SPLIT,
        min_gain: float = DT_PLUS_MIN_GAIN,
    ) -> None:
        super().__init__(
            config=DTConfig(
                model_name="MyDT+",
                split_criterion="information_gain",
                stopping_policy_name="pre_pruning",
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_gain=min_gain,
            ),
            stopping_policy=PrePruningStoppingPolicy(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_gain=min_gain,
            ),
        )


def _build_dt_report_dict(
    classifier: BaseDecisionTreeClassifier,
    feature_value_decoders: list[dict[int, str]] | None = None,
    label_decoder: dict[int, str] | None = None,
) -> dict:
    return ReportResult(
        model_name=classifier.config.model_name,
        config={
            "split_criterion": classifier.config.split_criterion,
            "stopping_policy": classifier.config.stopping_policy_name,
            "max_depth": classifier.config.max_depth,
            "min_samples_split": classifier.config.min_samples_split,
            "min_gain": classifier.config.min_gain,
        },
        artifacts={
            "tree_lines": classifier.tree_to_lines(
                feature_value_decoders=feature_value_decoders,
                label_decoder=label_decoder,
            ),
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
        },
    ).to_dict()


def classify_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreeClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)

    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def classify_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreePlusClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)

    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def benchmark_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreeClassifier()

    train_start = perf_counter()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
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
            "model_name": classifier.config.model_name,
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
        },
    )
    return result.to_dict()


def benchmark_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreePlusClassifier()

    train_start = perf_counter()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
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
            "model_name": classifier.config.model_name,
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
            "max_depth": classifier.config.max_depth,
            "min_samples_split": classifier.config.min_samples_split,
            "min_gain": classifier.config.min_gain,
        },
    )
    return result.to_dict()


def report_dt(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)

    classifier = DecisionTreeClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    return _build_dt_report_dict(
        classifier,
        feature_value_decoders=encoder.inverse_feature_encoders,
        label_decoder=encoder.inverse_label_encoder,
    )


def report_dt_plus(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)

    classifier = DecisionTreePlusClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    return _build_dt_report_dict(
        classifier,
        feature_value_decoders=encoder.inverse_feature_encoders,
        label_decoder=encoder.inverse_label_encoder,
    )


def export_dt_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    report = report_dt(training_file, label_order=label_order)
    lines = report["artifacts"]["tree_lines"]
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return lines


def export_dt_plus_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    report = report_dt_plus(training_file, label_order=label_order)
    lines = report["artifacts"]["tree_lines"]
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return lines
