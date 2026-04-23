from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    folds_file: Path
    training_file: Path
    output_dir: Path
    knn_k: int
    positive_label: str


def _require_mapping(value: object, field_name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a mapping.")
    return value


def _require_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value


def _require_positive_int(value: object, field_name: str) -> int:
    if not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return value


def load_experiment_config(config_path: str | Path) -> ExperimentConfig:
    config_file = Path(config_path).resolve()
    with open(config_file, "r", encoding="utf-8") as f:
        raw_config = yaml.safe_load(f)

    root = _require_mapping(raw_config, "config")
    data_config = _require_mapping(root.get("data"), "data")
    output_config = _require_mapping(root.get("output"), "output")
    model_config = _require_mapping(root.get("models"), "models")

    folds_file = config_file.parent / _require_string(data_config.get("folds_file"), "data.folds_file")
    training_file = (
        config_file.parent
        / _require_string(data_config.get("training_file"), "data.training_file")
    )
    output_dir = config_file.parent / _require_string(output_config.get("output_dir"), "output.output_dir")
    knn_k = _require_positive_int(model_config.get("knn_k"), "models.knn_k")
    positive_label = _require_string(model_config.get("positive_label"), "models.positive_label")

    return ExperimentConfig(
        folds_file=folds_file.resolve(),
        training_file=training_file.resolve(),
        output_dir=output_dir.resolve(),
        knn_k=knn_k,
        positive_label=positive_label,
    )
