from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import pandas as pd

from core.common import (
    compute_binary_metrics,
    format_seconds,
    summarize_numeric_metrics,
    write_csv_no_header,
)


@dataclass
class ModelSpec:
    name: str
    module_name: str
    benchmark_function_name: str
    report_function_name: str
    params: dict[str, Any]
    tree_export_function_name: str | None = None


def default_model_specs(knn_k: int = 5) -> list[ModelSpec]:
    return [
        ModelSpec(
            name="MyKNN",
            module_name="my_knn",
            benchmark_function_name="benchmark_knn",
            report_function_name="report_knn",
            params={"k": knn_k},
        ),
        ModelSpec(
            name="MyKNN+",
            module_name="my_knn_plus",
            benchmark_function_name="benchmark_knn_plus",
            report_function_name="report_knn_plus",
            params={"k": knn_k},
        ),
        ModelSpec(
            name="MyDT",
            module_name="my_dt",
            benchmark_function_name="benchmark_dt",
            report_function_name="report_dt",
            params={},
            tree_export_function_name="export_dt_tree",
        ),
        ModelSpec(
            name="MyDT+",
            module_name="my_dt_plus",
            benchmark_function_name="benchmark_dt_plus",
            report_function_name="report_dt_plus",
            params={},
            tree_export_function_name="export_dt_plus_tree",
        ),
    ]


def load_folds_from_file(path: str | Path) -> list[pd.DataFrame]:
    with open(path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()

    if not raw_text:
        raise ValueError("fold file is empty.")

    blocks = [block.strip() for block in raw_text.split("\n\n") if block.strip()]
    folds: list[pd.DataFrame] = []

    for expected_idx, block in enumerate(blocks, start=1):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            raise ValueError(f"Fold block {expected_idx} does not contain any data rows.")

        fold_name = lines[0]
        expected_name = f"fold{expected_idx}"
        if fold_name != expected_name:
            raise ValueError(f"Expected fold name {expected_name}, got {fold_name}.")

        rows = [line.split(",") for line in lines[1:]]
        folds.append(pd.DataFrame(rows, dtype=str))

    if len(folds) != 10:
        raise ValueError(f"Expected 10 folds, got {len(folds)}.")

    return folds


def materialize_fold_csvs(
    folds: list[pd.DataFrame],
    output_dir: str | Path,
) -> list[dict[str, str]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    materialized: list[dict[str, str]] = []
    for test_idx in range(len(folds)):
        test_df = folds[test_idx].copy()
        train_df = pd.concat(
            [folds[i] for i in range(len(folds)) if i != test_idx],
            ignore_index=True,
        )

        training_file = output_path / f"train_fold_{test_idx + 1}.csv"
        testing_file = output_path / f"test_fold_{test_idx + 1}.csv"
        testing_features_file = output_path / f"test_fold_{test_idx + 1}_features.csv"

        write_csv_no_header(train_df, training_file)
        write_csv_no_header(test_df, testing_file)
        write_csv_no_header(test_df.iloc[:, :-1], testing_features_file)

        materialized.append(
            {
                "training_file": str(training_file),
                "testing_file": str(testing_file),
                "testing_features_file": str(testing_features_file),
            }
        )

    return materialized


def _load_function(module_name: str, function_name: str):
    module = import_module(module_name)
    return getattr(module, function_name)


def _build_summary(fold_results: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        "accuracy": summarize_numeric_metrics([fold["metrics"]["accuracy"] for fold in fold_results]),
        "precision": summarize_numeric_metrics([fold["metrics"]["precision"] for fold in fold_results]),
        "recall": summarize_numeric_metrics([fold["metrics"]["recall"] for fold in fold_results]),
        "f1": summarize_numeric_metrics([fold["metrics"]["f1"] for fold in fold_results]),
        "train_time_seconds": summarize_numeric_metrics(
            [fold["times"]["train_time_seconds"] for fold in fold_results]
        ),
        "predict_time_seconds": summarize_numeric_metrics(
            [fold["times"]["predict_time_seconds"] for fold in fold_results]
        ),
        "total_time_seconds": summarize_numeric_metrics(
            [fold["times"]["total_time_seconds"] for fold in fold_results]
        ),
    }


def run_cross_validation_for_model(
    model_spec: ModelSpec,
    folds_path: str | Path,
    generated_csv_dir: str | Path,
    positive_label: str = "died",
) -> dict[str, Any]:
    folds = load_folds_from_file(folds_path)
    materialized = materialize_fold_csvs(folds, generated_csv_dir)
    benchmark_fn = _load_function(model_spec.module_name, model_spec.benchmark_function_name)

    fold_results: list[dict[str, Any]] = []

    for fold_idx, fold_info in enumerate(materialized, start=1):
        benchmark_result = benchmark_fn(
            fold_info["training_file"],
            fold_info["testing_features_file"],
            **model_spec.params,
        )

        y_true = folds[fold_idx - 1].iloc[:, -1].astype(str).tolist()
        y_pred = benchmark_result["predictions"]
        metrics = compute_binary_metrics(y_true, y_pred, positive_label=positive_label)

        fold_results.append(
            {
                "fold_index": fold_idx,
                "train_size": sum(len(folds[i]) for i in range(len(folds)) if i != fold_idx - 1),
                "test_size": len(folds[fold_idx - 1]),
                "metrics": metrics,
                "times": {
                    "train_time_seconds": float(benchmark_result["train_time_seconds"]),
                    "predict_time_seconds": float(benchmark_result["predict_time_seconds"]),
                    "total_time_seconds": float(benchmark_result["total_time_seconds"]),
                },
                "extras": {
                    key: value
                    for key, value in benchmark_result.items()
                    if key not in {
                        "predictions",
                        "train_time_seconds",
                        "predict_time_seconds",
                        "total_time_seconds",
                    }
                },
            }
        )

    return {
        "model_name": model_spec.name,
        "module_name": model_spec.module_name,
        "params": model_spec.params,
        "fold_results": fold_results,
        "summary": _build_summary(fold_results),
    }


def run_all_models(
    model_specs: list[ModelSpec],
    folds_path: str | Path,
    generated_root_dir: str | Path,
    positive_label: str = "died",
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    generated_root = Path(generated_root_dir)
    generated_root.mkdir(parents=True, exist_ok=True)

    for spec in model_specs:
        model_dir = generated_root / spec.name
        result = run_cross_validation_for_model(
            model_spec=spec,
            folds_path=folds_path,
            generated_csv_dir=model_dir,
            positive_label=positive_label,
        )
        results.append(result)

    return results


def collect_model_reports(
    model_specs: list[ModelSpec],
    full_training_file: str | Path,
    artifacts_dir: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    report_artifacts: dict[str, dict[str, Any]] = {}
    artifacts_path = Path(artifacts_dir) if artifacts_dir is not None else None
    if artifacts_path is not None:
        artifacts_path.mkdir(parents=True, exist_ok=True)

    for spec in model_specs:
        report_fn = _load_function(spec.module_name, spec.report_function_name)
        report_info = report_fn(str(full_training_file), **spec.params)

        tree_output_path: str | None = None
        if artifacts_path is not None and spec.tree_export_function_name is not None:
            export_fn = _load_function(spec.module_name, spec.tree_export_function_name)
            tree_file = artifacts_path / f"{spec.name}_tree.txt"
            export_fn(str(full_training_file), str(tree_file), **spec.params)
            tree_output_path = str(tree_file)

        report_artifacts[spec.name] = {
            "report": report_info,
            "tree_output_path": tree_output_path,
        }

    return report_artifacts


def run_experiment_bundle(
    model_specs: list[ModelSpec],
    folds_path: str | Path,
    full_training_file: str | Path,
    output_dir: str | Path,
    positive_label: str = "died",
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    generated_csv_root = output_path / "generated_folds"
    artifacts_dir = output_path / "artifacts"
    markdown_path = output_path / "evaluation_report.md"

    results = run_all_models(
        model_specs=model_specs,
        folds_path=folds_path,
        generated_root_dir=generated_csv_root,
        positive_label=positive_label,
    )
    reports = collect_model_reports(
        model_specs=model_specs,
        full_training_file=full_training_file,
        artifacts_dir=artifacts_dir,
    )

    export_markdown_report(
        results=results,
        model_specs=model_specs,
        full_training_file=full_training_file,
        output_path=markdown_path,
        report_artifacts=reports,
        positive_label=positive_label,
    )

    return {
        "results": results,
        "report_artifacts": reports,
        "markdown_path": str(markdown_path),
        "generated_csv_root": str(generated_csv_root),
        "artifacts_dir": str(artifacts_dir),
    }


def print_summary(results: list[dict[str, Any]]) -> None:
    print("=== CROSS VALIDATION SUMMARY ===")
    print(
        "model".ljust(10),
        "acc".rjust(10),
        "prec".rjust(10),
        "rec".rjust(10),
        "f1".rjust(10),
        "train(s)".rjust(12),
        "predict(s)".rjust(12),
        "total(s)".rjust(12),
    )
    for result in results:
        summary = result["summary"]
        print(
            result["model_name"].ljust(10),
            f"{summary['accuracy']['mean']:.6f}".rjust(10),
            f"{summary['precision']['mean']:.6f}".rjust(10),
            f"{summary['recall']['mean']:.6f}".rjust(10),
            f"{summary['f1']['mean']:.6f}".rjust(10),
            format_seconds(summary['train_time_seconds']['mean']).rjust(12),
            format_seconds(summary['predict_time_seconds']['mean']).rjust(12),
            format_seconds(summary['total_time_seconds']['mean']).rjust(12),
        )


def _append_metric_summary(lines: list[str], title: str, summary: dict[str, float]) -> None:
    lines.append(
        f"- **{title}**: "
        f"mean={summary['mean']:.6f}, "
        f"std={summary['std']:.6f}, "
        f"min={summary['min']:.6f}, "
        f"max={summary['max']:.6f}"
    )


def export_markdown_report(
    results: list[dict[str, Any]],
    model_specs: list[ModelSpec],
    full_training_file: str | Path,
    output_path: str | Path,
    report_artifacts: dict[str, dict[str, Any]] | None = None,
    positive_label: str = "died",
) -> None:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    spec_by_name = {spec.name: spec for spec in model_specs}
    if report_artifacts is None:
        report_artifacts = collect_model_reports(model_specs, full_training_file)

    lines: list[str] = []
    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(f"Positive label used for precision/recall/F1: `{positive_label}`")
    lines.append("")
    lines.append("## Summary Table")
    lines.append("")
    lines.append("| Model | Accuracy | Precision | Recall | F1 | Train Time (s) | Predict Time (s) | Total Time (s) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for result in results:
        summary = result["summary"]
        lines.append(
            f"| {result['model_name']} "
            f"| {summary['accuracy']['mean']:.6f} "
            f"| {summary['precision']['mean']:.6f} "
            f"| {summary['recall']['mean']:.6f} "
            f"| {summary['f1']['mean']:.6f} "
            f"| {summary['train_time_seconds']['mean']:.6f} "
            f"| {summary['predict_time_seconds']['mean']:.6f} "
            f"| {summary['total_time_seconds']['mean']:.6f} |"
        )

    for result in results:
        model_name = result["model_name"]
        summary = result["summary"]
        spec = spec_by_name[model_name]
        report_info = report_artifacts[model_name]["report"]
        tree_output_path = report_artifacts[model_name]["tree_output_path"]

        lines.append("")
        lines.append(f"## {model_name}")
        lines.append("")
        lines.append("### Parameters")
        lines.append("")
        if spec.params:
            for key, value in spec.params.items():
                lines.append(f"- `{key}`: `{value}`")
        else:
            lines.append("- No runtime parameters")

        lines.append("")
        lines.append("### Fold Results")
        lines.append("")
        lines.append("| Fold | Train Size | Test Size | Accuracy | Precision | Recall | F1 | Train Time (s) | Predict Time (s) | Total Time (s) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

        for fold in result["fold_results"]:
            lines.append(
                f"| {fold['fold_index']} "
                f"| {fold['train_size']} "
                f"| {fold['test_size']} "
                f"| {fold['metrics']['accuracy']:.6f} "
                f"| {fold['metrics']['precision']:.6f} "
                f"| {fold['metrics']['recall']:.6f} "
                f"| {fold['metrics']['f1']:.6f} "
                f"| {fold['times']['train_time_seconds']:.6f} "
                f"| {fold['times']['predict_time_seconds']:.6f} "
                f"| {fold['times']['total_time_seconds']:.6f} |"
            )

        lines.append("")
        lines.append("### Summary Statistics")
        lines.append("")
        _append_metric_summary(lines, "accuracy", summary["accuracy"])
        _append_metric_summary(lines, "precision", summary["precision"])
        _append_metric_summary(lines, "recall", summary["recall"])
        _append_metric_summary(lines, "f1", summary["f1"])
        _append_metric_summary(lines, "train_time_seconds", summary["train_time_seconds"])
        _append_metric_summary(lines, "predict_time_seconds", summary["predict_time_seconds"])
        _append_metric_summary(lines, "total_time_seconds", summary["total_time_seconds"])

        lines.append("")
        lines.append("### Report Metadata")
        lines.append("")
        lines.append("#### Model Configuration")
        lines.append("")
        for key, value in report_info["config"].items():
            lines.append(f"- `{key}`: `{value}`")

        lines.append("")
        lines.append("#### Artifacts")
        lines.append("")
        artifacts = report_info["artifacts"]
        for key, value in artifacts.items():
            if key == "tree_lines":
                lines.append(f"- `{key}`: see tree file / code block below")
            else:
                lines.append(f"- `{key}`: `{value}`")

        if tree_output_path is not None:
            lines.append(f"- `tree_output_path`: `{tree_output_path}`")

        if "tree_lines" in artifacts:
            lines.append("")
            lines.append("#### Tree Diagram")
            lines.append("")
            lines.append("```text")
            lines.extend(artifacts["tree_lines"])
            lines.append("```")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
