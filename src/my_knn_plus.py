"""Public interface for the MyKNN+ model."""

from knn.api import benchmark_knn_plus as _benchmark_knn_plus
from knn.api import classify_knn_plus as _classify_knn_plus
from knn.api import report_knn_plus as _report_knn_plus
from knn.core import KNNPlusClassifier

__all__ = ["KNNPlusClassifier", "classify_knn_plus", "benchmark_knn_plus", "report_knn_plus"]


def classify_knn_plus(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return predicted labels for a testing feature CSV using MyKNN+."""
    return _classify_knn_plus(training_file, testing_file, k, label_order=label_order)


def benchmark_knn_plus(
    training_file: str,
    testing_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return MyKNN+ predictions together with timing metadata."""
    return _benchmark_knn_plus(training_file, testing_file, k, label_order=label_order)


def report_knn_plus(
    training_file: str,
    k: int,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return the MyKNN+ configuration summary for a labeled training CSV."""
    return _report_knn_plus(training_file, k, label_order=label_order)
