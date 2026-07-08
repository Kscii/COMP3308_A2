from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from simple_common import (
    BenchmarkResult,
    SimpleFeatureDataset,
    SimpleLabeledDataset,
    almost_equal,
    information_gain,
    load_feature_dataset,
    load_labeled_dataset,
    majority_label,
)

__all__ = ["SimpleDecisionTreeClassifier", "classify_dt_simple", "benchmark_dt_simple"]


@dataclass
class SimpleDTNode:
    is_leaf: bool
    predicted_label: str
    split_feature_idx: int | None = None
    children: dict[str, "SimpleDTNode"] | None = None


class SimpleDecisionTreeClassifier:
    """Minimal ID3 decision tree using csv/list/string comparisons only."""

    def __init__(self) -> None:
        self.training_data: SimpleLabeledDataset | None = None
        self.root: SimpleDTNode | None = None

    def fit(self, dataset: SimpleLabeledDataset) -> None:
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if not dataset.features:
            raise ValueError("Training dataset must not be empty.")

        self.training_data = dataset
        sample_indices = list(range(len(dataset.features)))
        available_feature_indices = list(range(len(dataset.features[0])))
        default_label = self._majority_label(sample_indices)
        self.root = self._build_tree(sample_indices, available_feature_indices, default_label)

    def predict(self, testing_dataset: SimpleFeatureDataset) -> list[str]:
        return [self.predict_one(row) for row in testing_dataset.features]

    def predict_one(self, one_feature_row: list[str]) -> str:
        if self.root is None:
            raise ValueError("SimpleDecisionTreeClassifier must be fitted before predict_one().")

        current = self.root
        while not current.is_leaf:
            if current.split_feature_idx is None or current.children is None:
                raise ValueError("Invalid tree structure: non-leaf node is incomplete.")
            feature_value = one_feature_row[current.split_feature_idx]
            if feature_value not in current.children:
                return current.predicted_label
            current = current.children[feature_value]

        return current.predicted_label

    def _build_tree(
        self,
        sample_indices: list[int],
        available_feature_indices: list[int],
        default_label: str,
    ) -> SimpleDTNode:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        if not sample_indices:
            return SimpleDTNode(is_leaf=True, predicted_label=default_label)

        current_majority_label = self._majority_label(sample_indices)

        if self._all_same_label(sample_indices):
            return SimpleDTNode(
                is_leaf=True,
                predicted_label=self.training_data.labels[sample_indices[0]],
            )

        if self._cannot_split_further(sample_indices, available_feature_indices):
            return SimpleDTNode(is_leaf=True, predicted_label=current_majority_label)

        best_feature_idx = self._choose_best_feature(sample_indices, available_feature_indices)
        split_result = self._split_indices_by_feature(sample_indices, best_feature_idx)
        next_available_features = [
            idx for idx in available_feature_indices if idx != best_feature_idx
        ]

        children: dict[str, SimpleDTNode] = {}
        for feature_value in self.training_data.feature_value_sets[best_feature_idx]:
            child_sample_indices = split_result.get(feature_value, [])
            children[feature_value] = self._build_tree(
                child_sample_indices,
                next_available_features,
                current_majority_label,
            )

        return SimpleDTNode(
            is_leaf=False,
            predicted_label=current_majority_label,
            split_feature_idx=best_feature_idx,
            children=children,
        )

    def _choose_best_feature(
        self,
        sample_indices: list[int],
        available_feature_indices: list[int],
    ) -> int:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        best_feature_idx: int | None = None
        best_gain = -float("inf")
        for feature_idx in available_feature_indices:
            gain = information_gain(
                self.training_data.features,
                self.training_data.labels,
                sample_indices,
                feature_idx,
            )
            if gain > best_gain or (
                almost_equal(gain, best_gain)
                and (best_feature_idx is None or feature_idx < best_feature_idx)
            ):
                best_gain = gain
                best_feature_idx = feature_idx

        if best_feature_idx is None:
            raise ValueError("No valid feature found for splitting.")
        return best_feature_idx

    def _split_indices_by_feature(
        self,
        sample_indices: list[int],
        feature_idx: int,
    ) -> dict[str, list[int]]:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        split_result: dict[str, list[int]] = {}
        for sample_idx in sample_indices:
            feature_value = self.training_data.features[sample_idx][feature_idx]
            split_result.setdefault(feature_value, []).append(sample_idx)
        return split_result

    def _majority_label(self, sample_indices: list[int]) -> str:
        if self.training_data is None:
            raise ValueError("Training data is not available.")
        return majority_label([self.training_data.labels[i] for i in sample_indices])

    def _all_same_label(self, sample_indices: list[int]) -> bool:
        if self.training_data is None:
            raise ValueError("Training data is not available.")
        first_label = self.training_data.labels[sample_indices[0]]
        return all(self.training_data.labels[i] == first_label for i in sample_indices)

    def _cannot_split_further(
        self,
        sample_indices: list[int],
        available_feature_indices: list[int],
    ) -> bool:
        if self.training_data is None:
            raise ValueError("Training data is not available.")
        if not available_feature_indices:
            return True

        for feature_idx in available_feature_indices:
            first_value = self.training_data.features[sample_indices[0]][feature_idx]
            if any(self.training_data.features[i][feature_idx] != first_value for i in sample_indices):
                return False
        return True

    def get_tree_depth(self) -> int:
        if self.root is None:
            raise ValueError("SimpleDecisionTreeClassifier must be fitted before get_tree_depth().")
        return self._get_tree_depth_recursive(self.root)

    def _get_tree_depth_recursive(self, node: SimpleDTNode) -> int:
        if node.is_leaf or not node.children:
            return 0
        return 1 + max(self._get_tree_depth_recursive(child) for child in node.children.values())

    def count_nodes(self) -> int:
        if self.root is None:
            raise ValueError("SimpleDecisionTreeClassifier must be fitted before count_nodes().")
        return self._count_nodes_recursive(self.root)

    def _count_nodes_recursive(self, node: SimpleDTNode) -> int:
        if node.is_leaf or node.children is None:
            return 1
        return 1 + sum(self._count_nodes_recursive(child) for child in node.children.values())

    def count_leaves(self) -> int:
        if self.root is None:
            raise ValueError("SimpleDecisionTreeClassifier must be fitted before count_leaves().")
        return self._count_leaves_recursive(self.root)

    def _count_leaves_recursive(self, node: SimpleDTNode) -> int:
        if node.is_leaf or node.children is None:
            return 1
        return sum(self._count_leaves_recursive(child) for child in node.children.values())


def classify_dt_simple(training_file: str, testing_file: str) -> list[str]:
    training_data = load_labeled_dataset(training_file)
    testing_data = load_feature_dataset(testing_file, expected_feature_count=len(training_data.features[0]))

    classifier = SimpleDecisionTreeClassifier()
    classifier.fit(training_data)
    return classifier.predict(testing_data)


def benchmark_dt_simple(training_file: str, testing_file: str) -> dict:
    training_data = load_labeled_dataset(training_file)
    testing_data = load_feature_dataset(testing_file, expected_feature_count=len(training_data.features[0]))

    classifier = SimpleDecisionTreeClassifier()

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
            "model_name": "MyDT-simple",
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
        },
    ).to_dict()
