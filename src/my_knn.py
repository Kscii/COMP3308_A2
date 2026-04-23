"""Public interface for the MyKNN model."""

from knn.api import benchmark_knn as _benchmark_knn
from knn.api import classify_knn as _classify_knn
from knn.api import report_knn as _report_knn
from knn.core import KNNClassifier

__all__ = ["KNNClassifier", "classify_knn", "benchmark_knn", "report_knn"]


def classify_knn(training_file: str, testing_file: str, k: int) -> list[str]:
    """Return predicted labels for a testing feature CSV using MyKNN."""
    return _classify_knn(training_file, testing_file, k)


def benchmark_knn(training_file: str, testing_file: str, k: int) -> dict:
    """Return MyKNN predictions together with timing metadata."""
    return _benchmark_knn(training_file, testing_file, k)


def report_knn(training_file: str, k: int) -> dict:
    """Return the MyKNN configuration summary for a labeled training CSV."""
    return _report_knn(training_file, k)
