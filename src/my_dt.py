"""Public interface for the MyDT model."""

from dt.api import benchmark_dt as _benchmark_dt
from dt.api import classify_dt as _classify_dt
from dt.api import export_dt_tree as _export_dt_tree
from dt.api import report_dt as _report_dt
from dt.core import DecisionTreeClassifier

__all__ = ["DecisionTreeClassifier", "classify_dt", "benchmark_dt", "report_dt", "export_dt_tree"]


def classify_dt(training_file: str, testing_file: str) -> list[str]:
    """Return predicted labels for a testing feature CSV using MyDT."""
    return _classify_dt(training_file, testing_file)


def benchmark_dt(training_file: str, testing_file: str) -> dict:
    """Return MyDT predictions together with timing metadata."""
    return _benchmark_dt(training_file, testing_file)


def report_dt(training_file: str) -> dict:
    """Return the MyDT configuration summary for a labeled training CSV."""
    return _report_dt(training_file)


def export_dt_tree(training_file: str, output_path: str | None = None) -> list[str]:
    """Return or export the learned MyDT tree for a labeled training CSV."""
    return _export_dt_tree(training_file, output_path)
