from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from core.evaluation import ModelSpec


@dataclass(frozen=True)
class ExperimentConfig:
    folds_file: Path
    training_file: Path
    output_dir: Path
    knn_k: int
    positive_label: str
    model_specs: list[ModelSpec]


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


def _optional_string(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    return _require_string(value, field_name)


def _require_list(value: object, field_name: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list.")
    return value


def _require_model_specs(value: object) -> list[ModelSpec]:
    entries = _require_list(value, "models.entries")
    model_specs: list[ModelSpec] = []

    for idx, raw_entry in enumerate(entries, start=1):
        field_prefix = f"models.entries[{idx}]"
        entry = _require_mapping(raw_entry, field_prefix)
        raw_params = entry.get("params", {})
        params = _require_mapping(raw_params, f"{field_prefix}.params")

        model_specs.append(
            ModelSpec(
                name=_require_string(entry.get("name"), f"{field_prefix}.name"),
                module_name=_require_string(entry.get("module_name"), f"{field_prefix}.module_name"),
                benchmark_function_name=_require_string(
                    entry.get("benchmark_function_name"),
                    f"{field_prefix}.benchmark_function_name",
                ),
                report_function_name=_require_string(
                    entry.get("report_function_name"),
                    f"{field_prefix}.report_function_name",
                ),
                params=dict(params),
                tree_export_function_name=_optional_string(
                    entry.get("tree_export_function_name"),
                    f"{field_prefix}.tree_export_function_name",
                ),
            )
        )

    if not model_specs:
        raise ValueError("models.entries must contain at least one model.")
    return model_specs


def _legacy_model_specs(model_config: dict[str, Any]) -> list[ModelSpec]:
    from core.evaluation import default_model_specs

    return default_model_specs(knn_k=_require_positive_int(model_config.get("knn_k"), "models.knn_k"))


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
    positive_label = _require_string(model_config.get("positive_label"), "models.positive_label")
    model_specs = (
        _require_model_specs(model_config.get("entries"))
        if "entries" in model_config
        else _legacy_model_specs(model_config)
    )
    knn_k = int(model_specs[0].params.get("k", 5)) if model_specs else 5

    return ExperimentConfig(
        folds_file=folds_file.resolve(),
        training_file=training_file.resolve(),
        output_dir=output_dir.resolve(),
        knn_k=knn_k,
        positive_label=positive_label,
        model_specs=model_specs,
    )
