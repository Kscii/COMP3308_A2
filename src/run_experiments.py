from __future__ import annotations

import argparse
from pathlib import Path

from core.config_loader import load_experiment_config
from core.evaluation import print_summary, run_experiment_bundle


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Run configured classification experiments and export a markdown report."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=project_root / "config" / "experiment.yaml",
        help="Path to an experiment YAML file.",
    )
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    bundle = run_experiment_bundle(
        model_specs=config.model_specs,
        folds_path=config.folds_file,
        full_training_file=config.training_file,
        output_dir=config.output_dir,
        positive_label=config.positive_label,
    )

    print_summary(bundle["results"])
    print()
    print("=== OUTPUT PATHS ===")
    print(f"markdown_report: {bundle['markdown_path']}")
    print(f"generated_csv_root: {bundle['generated_csv_root']}")
    print(f"artifacts_dir: {bundle['artifacts_dir']}")


if __name__ == "__main__":
    main()
