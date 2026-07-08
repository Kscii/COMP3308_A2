# classification-lab

`classification-lab` is a small educational project for implementing, running, and comparing classification algorithms under the same evaluation workflow.

The repository started as a classification assignment, but its useful center is more general: it gives learners a compact lab where they can study reference KNN and decision tree implementations, plug in their own classifier, and compare behavior with shared folds, metrics, timing, and markdown reports.

## What It Includes

- Reference implementations of `MyKNN`, `MyKNN+`, `MyDT`, and `MyDT+`
- A YAML-driven experiment runner
- 10-fold cross-validation from a fold file
- Binary classification metrics: accuracy, precision, recall, and F1
- Runtime measurements for training, prediction, and total execution
- Markdown report generation with per-fold and summary results
- Text export for learned decision trees

The bundled heart-failure dataset is a demo benchmark. The project is not meant to be limited to that dataset; it is meant to be a learning tool for categorical CSV classification experiments.

## Quickstart

Install dependencies with `uv`, then run the default experiment:

```bash
uv sync
uv run python src/run_experiments.py --config config/experiment.yaml
```

The default run prints a summary table and writes a full report to:

```text
outputs/experiment_output/evaluation_report.md
```

The runner also materializes train/test fold CSV files under the configured output directory so each model is evaluated through the same file-based interface.

## Built-In Reference Models

### `MyKNN`

`MyKNN` is the baseline K-nearest neighbors classifier. It encodes categorical feature values as integers, computes categorical mismatch distance, chooses the nearest `k` training samples, and predicts with uniform majority voting.

### `MyKNN+`

`MyKNN+` keeps the same KNN flow but changes two algorithmic choices:

- feature distances are weighted by information gain
- neighbor votes are weighted by inverse distance

This makes it useful for studying how weighting can change the precision/recall trade-off even when overall accuracy does not improve.

### `MyDT`

`MyDT` is an ID3-style decision tree. It uses information gain to choose splits, recursively builds child nodes for categorical feature values, and predicts with leaf labels or node fallback labels for unseen paths.

### `MyDT+`

`MyDT+` adds pre-pruning to the baseline decision tree. It can stop growth early using maximum depth, minimum samples per split, and minimum information gain. This is useful for comparing predictive performance against tree size, interpretability, and runtime.

## Configuring Experiments

Experiments are configured in YAML. The default configuration is `config/experiment.yaml`.

```yaml
data:
  folds_file: ../data/heart-folds.csv
  training_file: ../data/heart.csv
output:
  output_dir: ../outputs/experiment_output
models:
  positive_label: died
  entries:
    - name: MyKNN
      module_name: my_knn
      benchmark_function_name: benchmark_knn
      report_function_name: report_knn
      params:
        k: 5
        label_order:
          - died
          - survived
```

Each model entry tells the runner which Python module and functions to call. `params` are passed directly to that model's benchmark and report functions.

If your labels or parameter values are words such as `yes`, `no`, `on`, or `off`, quote them in YAML so they stay strings instead of being parsed as booleans.

## Adding Your Own Classifier

The easiest way to use this project for learning is to create a new module in `src/`, implement a benchmark function, then register it in `config/experiment.yaml`.

Your benchmark function should accept:

```python
def benchmark_my_model(training_file: str, testing_file: str, **params) -> dict:
    ...
```

It must return:

```python
{
    "predictions": ["died", "survived", "..."],
    "train_time_seconds": 0.001,
    "predict_time_seconds": 0.002,
    "total_time_seconds": 0.003,
}
```

Extra keys are allowed. They will be preserved as model-specific metadata.

For richer reports, also implement:

```python
def report_my_model(training_file: str, **params) -> dict:
    return {
        "model_name": "MyModel",
        "config": {"example_param": 1},
        "artifacts": {"notes": "anything useful to inspect"},
    }
```

Then register the model:

```yaml
models:
  positive_label: died
  entries:
    - name: MyModel
      module_name: my_model
      benchmark_function_name: benchmark_my_model
      report_function_name: report_my_model
      params:
        example_param: 1
```

This lets you compare your classifier against the built-in KNN and decision tree references without editing the experiment runner.

## Metrics

The runner reports these metrics for each fold and as summary statistics:

- **Accuracy**: proportion of all predictions that are correct
- **Precision**: among predictions for the positive label, how many are correct
- **Recall**: among true positive-label samples, how many are found
- **F1**: harmonic mean of precision and recall
- **Train time**: time spent fitting or preparing the model
- **Predict time**: time spent producing predictions
- **Total time**: train time plus predict time

The positive label is configurable. In the bundled demo, it is `died`, which makes recall and F1 useful for checking whether a model misses positive-class examples.

## Project Layout

```text
config/                 experiment configuration
data/                   demo categorical classification dataset and folds
src/core/               shared encoding, metrics, config loading, evaluation
src/knn/                KNN reference implementation
src/dt/                 decision tree reference implementation
src/my_*.py             public compatibility/reference model modules
outputs/                generated experiment reports and artifacts
```

## Current Limitations

This is intentionally a compact learning project, not a full machine learning framework.

- It is currently best suited for categorical CSV data.
- The default fold loader expects the included fold-file format.
- Metrics are binary-classification oriented.
- Model integration is file-based rather than a fitted estimator API.
- The included algorithms are written for readability and study, not production performance.

These limits are part of the project's teaching value: the code is small enough to inspect, modify, and compare.

## Roadmap

Future versions could grow in several useful directions:

- **More flexible datasets**: support CSV headers, configurable label columns, generated stratified folds, and train/test split files.
- **Multiclass metrics**: add macro/micro precision, recall, F1, confusion matrices, and per-class summaries.
- **Cleaner plugin ergonomics**: provide a documented classifier protocol or adapter class while keeping the current function-based entry point.
- **Hyperparameter sweeps**: run several parameter sets for the same algorithm and compare them in one report.
- **Visualization**: export confusion matrices, metric charts, and decision tree diagrams.
- **More reference algorithms**: add Naive Bayes, perceptron/logistic regression, or simple ensemble methods as additional learning targets.
- **Testing templates**: include small toy datasets that help learners check whether their classifier handles ties, unseen feature values, and class imbalance.

The long-term vision is a lightweight algorithm lab: learners can implement a classifier from scratch, register it in YAML, run a reproducible benchmark, and use the report to understand not only whether it works, but what kind of behavior it has.

## Historical Note

Some files in this repository still preserve assignment reports and compatibility entry points. The project README focuses on the reusable classification lab because that is the part intended for future learning and extension.
