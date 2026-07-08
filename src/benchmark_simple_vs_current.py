from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any, Callable

from simple_common import read_csv_rows, write_csv_rows
from my_dt import benchmark_dt
from my_dt_simple import benchmark_dt_simple
from my_knn import benchmark_knn
from my_knn_simple import benchmark_knn_simple


BenchmarkFn = Callable[..., dict[str, Any]]


def _repeat_rows(rows: list[list[str]], multiplier: int) -> list[list[str]]:
    return [row[:] for _ in range(multiplier) for row in rows]


def _prepare_scaled_files(
    source_file: Path,
    output_dir: Path,
    multipliers: list[int],
) -> tuple[dict[int, Path], Path]:
    rows = read_csv_rows(source_file)
    if not rows:
        raise ValueError(f"{source_file} is empty.")

    output_dir.mkdir(parents=True, exist_ok=True)
    testing_features_file = output_dir / "heart_features.csv"
    write_csv_rows(testing_features_file, [row[:-1] for row in rows])

    training_files: dict[int, Path] = {}
    for multiplier in multipliers:
        training_file = output_dir / f"heart_{multiplier}x.csv"
        write_csv_rows(training_file, _repeat_rows(rows, multiplier))
        training_files[multiplier] = training_file

    return training_files, testing_features_file


def _time_model(
    benchmark_fn: BenchmarkFn,
    training_file: Path,
    testing_features_file: Path,
    repeats: int,
    params: dict[str, Any],
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    wall_times: list[float] = []
    for _ in range(repeats):
        start = perf_counter()
        runs.append(benchmark_fn(str(training_file), str(testing_features_file), **params))
        wall_times.append(perf_counter() - start)

    first = runs[0]
    return {
        "predictions": first["predictions"],
        "train_time_seconds": mean(float(run["train_time_seconds"]) for run in runs),
        "predict_time_seconds": mean(float(run["predict_time_seconds"]) for run in runs),
        "total_time_seconds": mean(float(run["total_time_seconds"]) for run in runs),
        "wall_time_seconds": mean(wall_times),
    }


def _format_seconds(value: float) -> str:
    return f"{value:.6f}"


def _speedup(current_seconds: float, simple_seconds: float) -> str:
    if current_seconds == 0:
        return "n/a"
    return f"{simple_seconds / current_seconds:.2f}x"


def _build_markdown(rows: list[dict[str, Any]], repeats: int) -> str:
    lines = [
        "# Simple vs Current Benchmark",
        "",
        f"Each value is the mean of {repeats} run(s). Training data is scaled from `data/heart.csv`; testing uses the original `heart.csv` feature columns.",
        "",
        "| Algorithm | Training Size | Results Match | Current Train+Predict (s) | Current End-to-End (s) | Simple Train+Predict (s) | Simple End-to-End (s) | Simple/Current End-to-End |",
        "| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in rows:
        lines.append(
            f"| {row['algorithm']} "
            f"| {row['training_size']} "
            f"| {'yes' if row['results_match'] else 'no'} "
            f"| {_format_seconds(row['current_total_time_seconds'])} "
            f"| {_format_seconds(row['current_wall_time_seconds'])} "
            f"| {_format_seconds(row['simple_total_time_seconds'])} "
            f"| {_format_seconds(row['simple_wall_time_seconds'])} "
            f"| {_speedup(row['current_wall_time_seconds'], row['simple_wall_time_seconds'])} |"
        )

    all_match = all(row["results_match"] for row in rows)
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            (
                "The simple implementations produce identical predictions to the current KNN and DT implementations for every tested size."
                if all_match
                else "At least one simple implementation produced different predictions; inspect the table before using the timing comparison."
            ),
            "The current implementations are expected to scale better overall because the hot loops use encoded integer arrays and numpy operations, while the simple versions repeatedly compare raw CSV strings in Python lists.",
        ]
    )
    return "\n".join(lines)


def run_benchmark(
    source_file: Path,
    output_dir: Path,
    multipliers: list[int],
    repeats: int,
    k: int,
) -> tuple[list[dict[str, Any]], Path]:
    training_files, testing_features_file = _prepare_scaled_files(
        source_file=source_file,
        output_dir=output_dir / "generated_data",
        multipliers=multipliers,
    )

    model_pairs: list[tuple[str, BenchmarkFn, BenchmarkFn, dict[str, Any]]] = [
        ("KNN", benchmark_knn, benchmark_knn_simple, {"k": k}),
        ("DT", benchmark_dt, benchmark_dt_simple, {}),
    ]

    rows: list[dict[str, Any]] = []
    for multiplier in multipliers:
        training_file = training_files[multiplier]
        training_size = len(read_csv_rows(training_file))

        for algorithm, current_fn, simple_fn, params in model_pairs:
            current_result = _time_model(
                current_fn,
                training_file,
                testing_features_file,
                repeats,
                params,
            )
            simple_result = _time_model(
                simple_fn,
                training_file,
                testing_features_file,
                repeats,
                params,
            )
            results_match = current_result["predictions"] == simple_result["predictions"]

            rows.append(
                {
                    "algorithm": algorithm,
                    "training_size": training_size,
                    "results_match": results_match,
                    "current_train_time_seconds": current_result["train_time_seconds"],
                    "current_predict_time_seconds": current_result["predict_time_seconds"],
                    "current_total_time_seconds": current_result["total_time_seconds"],
                    "current_wall_time_seconds": current_result["wall_time_seconds"],
                    "simple_train_time_seconds": simple_result["train_time_seconds"],
                    "simple_predict_time_seconds": simple_result["predict_time_seconds"],
                    "simple_total_time_seconds": simple_result["total_time_seconds"],
                    "simple_wall_time_seconds": simple_result["wall_time_seconds"],
                }
            )

            if not results_match:
                raise AssertionError(
                    f"{algorithm} predictions differ for multiplier {multiplier}."
                )

    report_path = output_dir / "simple_vs_current_benchmark.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(_build_markdown(rows, repeats), encoding="utf-8")
    return rows, report_path


def print_table(rows: list[dict[str, Any]], report_path: Path) -> None:
    print("=== SIMPLE VS CURRENT BENCHMARK ===")
    print(
        "algo".ljust(6),
        "train_n".rjust(8),
        "match".rjust(7),
        "current_e2e(s)".rjust(16),
        "simple_e2e(s)".rjust(15),
        "simple/current".rjust(16),
    )
    for row in rows:
        print(
            row["algorithm"].ljust(6),
            str(row["training_size"]).rjust(8),
            ("yes" if row["results_match"] else "no").rjust(7),
            _format_seconds(row["current_wall_time_seconds"]).rjust(16),
            _format_seconds(row["simple_wall_time_seconds"]).rjust(15),
            _speedup(row["current_wall_time_seconds"], row["simple_wall_time_seconds"]).rjust(16),
        )
    print()
    print(f"report: {report_path}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Compare current KNN/DT against csv/list/string simple implementations."
    )
    parser.add_argument("--source-file", type=Path, default=project_root / "data" / "heart.csv")
    parser.add_argument("--output-dir", type=Path, default=project_root / "output" / "simple_benchmark")
    parser.add_argument("--multipliers", type=int, nargs="+", default=[1, 10, 100])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    rows, report_path = run_benchmark(
        source_file=args.source_file,
        output_dir=args.output_dir,
        multipliers=args.multipliers,
        repeats=args.repeats,
        k=args.k,
    )
    print_table(rows, report_path)


if __name__ == "__main__":
    main()
