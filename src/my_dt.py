"""Public interface for the MyDT model."""

from dt.api import benchmark_dt as _benchmark_dt
from dt.api import classify_dt as _classify_dt
from dt.api import export_dt_tree as _export_dt_tree
from dt.api import report_dt as _report_dt
from dt.core import DecisionTreeClassifier

__all__ = ["DecisionTreeClassifier", "classify_dt", "benchmark_dt", "report_dt", "export_dt_tree"]


def classify_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return predicted labels for a testing feature CSV using MyDT."""
    return _classify_dt(training_file, testing_file, label_order=label_order)


def benchmark_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return MyDT predictions together with timing metadata."""
    return _benchmark_dt(training_file, testing_file, label_order=label_order)


def report_dt(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    """Return the MyDT configuration summary for a labeled training CSV."""
    return _report_dt(training_file, label_order=label_order)


def export_dt_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    """Return or export the learned MyDT tree for a labeled training CSV."""
    return _export_dt_tree(training_file, output_path, label_order=label_order)
