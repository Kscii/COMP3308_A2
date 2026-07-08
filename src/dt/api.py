from __future__ import annotations

from time import perf_counter

from core.common import BenchmarkResult, DatasetEncoder, ReportResult, read_csv_no_header

from .core import BaseDecisionTreeClassifier, DecisionTreeClassifier, DecisionTreePlusClassifier


DEFAULT_LABEL_ORDER = ["died", "survived"]


def _build_encoder(label_order: list[str] | tuple[str, ...] | None = None) -> DatasetEncoder:
    return DatasetEncoder(
        unknown_testing_value=-1,
        label_order=label_order if label_order is not None else DEFAULT_LABEL_ORDER,
    )


def _build_dt_report_dict(
    classifier: BaseDecisionTreeClassifier,
    feature_value_decoders: list[dict[int, str]] | None = None,
    label_decoder: dict[int, str] | None = None,
) -> dict:
    return ReportResult(
        model_name=classifier.config.model_name,
        config={
            "split_criterion": classifier.config.split_criterion,
            "stopping_policy": classifier.config.stopping_policy_name,
            "max_depth": classifier.config.max_depth,
            "min_samples_split": classifier.config.min_samples_split,
            "min_gain": classifier.config.min_gain,
        },
        artifacts={
            "tree_lines": classifier.tree_to_lines(
                feature_value_decoders=feature_value_decoders,
                label_decoder=label_decoder,
            ),
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
        },
    ).to_dict()


def classify_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreeClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)

    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def classify_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreePlusClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)

    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def benchmark_dt(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreeClassifier()

    train_start = perf_counter()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predicted_label_ids = classifier.predict(encoded_testing_data)
    predictions = encoder.inverse_transform_labels(predicted_label_ids)
    predict_time_seconds = perf_counter() - predict_start

    result = BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": classifier.config.model_name,
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
        },
    )
    return result.to_dict()


def benchmark_dt_plus(
    training_file: str,
    testing_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = DecisionTreePlusClassifier()

    train_start = perf_counter()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predicted_label_ids = classifier.predict(encoded_testing_data)
    predictions = encoder.inverse_transform_labels(predicted_label_ids)
    predict_time_seconds = perf_counter() - predict_start

    result = BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": classifier.config.model_name,
            "tree_depth": classifier.get_tree_depth(),
            "node_count": classifier.count_nodes(),
            "leaf_count": classifier.count_leaves(),
            "max_depth": classifier.config.max_depth,
            "min_samples_split": classifier.config.min_samples_split,
            "min_gain": classifier.config.min_gain,
        },
    )
    return result.to_dict()


def report_dt(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)

    classifier = DecisionTreeClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    return _build_dt_report_dict(
        classifier,
        feature_value_decoders=encoder.inverse_feature_encoders,
        label_decoder=encoder.inverse_label_encoder,
    )


def report_dt_plus(
    training_file: str,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = _build_encoder(label_order)
    encoded_training_data = encoder.fit_transform_training(training_df)

    classifier = DecisionTreePlusClassifier()
    classifier.fit(encoded_training_data, encoder.feature_value_sets)
    return _build_dt_report_dict(
        classifier,
        feature_value_decoders=encoder.inverse_feature_encoders,
        label_decoder=encoder.inverse_label_encoder,
    )


def export_dt_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    report = report_dt(training_file, label_order=label_order)
    lines = report["artifacts"]["tree_lines"]
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return lines


def export_dt_plus_tree(
    training_file: str,
    output_path: str | None = None,
    label_order: list[str] | tuple[str, ...] | None = None,
) -> list[str]:
    report = report_dt_plus(training_file, label_order=label_order)
    lines = report["artifacts"]["tree_lines"]
    if output_path is not None:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    return lines
