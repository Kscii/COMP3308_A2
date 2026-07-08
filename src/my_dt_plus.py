"""Public interface for the MyDT+ model."""

from dt.api import benchmark_dt_plus as _benchmark_dt_plus
from dt.api import classify_dt_plus as _classify_dt_plus
from dt.api import export_dt_plus_tree as _export_dt_plus_tree
from dt.api import report_dt_plus as _report_dt_plus
from dt.core import DecisionTreePlusClassifier

__all__ = [
    "DecisionTreePlusClassifier",
    "classify_dt_plus",
    "benchmark_dt_plus",
    "report_dt_plus",
    "export_dt_plus_tree",
]


def classify_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return predicted labels for a testing feature CSV using MyDT+."""
    return _classify_dt_plus(training_file, testing_file, label_order=label_order)


def benchmark_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return MyDT+ predictions together with timing metadata."""
    return _benchmark_dt_plus(training_file, testing_file, label_order=label_order)


def report_dt_plus(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return the MyDT+ configuration summary for a labeled training CSV."""
    return _report_dt_plus(training_file, label_order=label_order)


def export_dt_plus_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return or export the learned MyDT+ tree for a labeled training CSV."""
    return _export_dt_plus_tree(training_file, output_path, label_order=label_order)
