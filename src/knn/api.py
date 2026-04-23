from __future__ import annotations

from time import perf_counter

from core.common import BenchmarkResult, DatasetEncoder, ReportResult, read_csv_no_header

from .core import KNNClassifier, KNNPlusClassifier


def classify_knn(training_file: str, testing_file: str, k: int) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNClassifier(k=k)
    classifier.fit(encoded_training_data)
    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def classify_knn_plus(training_file: str, testing_file: str, k: int) -> list[str]:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNPlusClassifier(k=k)
    classifier.fit(encoded_training_data)
    predicted_label_ids = classifier.predict(encoded_testing_data)
    return encoder.inverse_transform_labels(predicted_label_ids)


def benchmark_knn(training_file: str, testing_file: str, k: int) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNClassifier(k=k)

    train_start = perf_counter()
    classifier.fit(encoded_training_data)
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
            "model_name": "MyKNN",
            "k": k,
            "vote_mode": classifier.config.vote_mode,
        },
    )
    return result.to_dict()


def benchmark_knn_plus(training_file: str, testing_file: str, k: int) -> dict:
    training_df = read_csv_no_header(training_file)
    testing_df = read_csv_no_header(testing_file)

    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    encoded_testing_data = encoder.transform_testing(testing_df)

    classifier = KNNPlusClassifier(k=k)

    train_start = perf_counter()
    classifier.fit(encoded_training_data)
    train_time_seconds = perf_counter() - train_start

    predict_start = perf_counter()
    predicted_label_ids = classifier.predict(encoded_testing_data)
    predictions = encoder.inverse_transform_labels(predicted_label_ids)
    predict_time_seconds = perf_counter() - predict_start

    feature_weights = None
    if classifier.feature_weights is not None:
        feature_weights = classifier.feature_weights.tolist()

    result = BenchmarkResult(
        predictions=predictions,
        train_time_seconds=train_time_seconds,
        predict_time_seconds=predict_time_seconds,
        total_time_seconds=train_time_seconds + predict_time_seconds,
        extras={
            "model_name": "MyKNN+",
            "k": k,
            "vote_mode": classifier.config.vote_mode,
            "feature_weights": feature_weights,
        },
    )
    return result.to_dict()


def report_knn(training_file: str, k: int) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    classifier = KNNClassifier(k=k)
    classifier.fit(encoded_training_data)

    result = ReportResult(
        model_name="MyKNN",
        config={"k": k, "vote_mode": classifier.config.vote_mode},
        artifacts={"feature_weights": None},
    )
    return result.to_dict()


def report_knn_plus(training_file: str, k: int) -> dict:
    training_df = read_csv_no_header(training_file)
    encoder = DatasetEncoder(is_assignment=True, unknown_testing_value=-1)
    encoded_training_data = encoder.fit_transform_training(training_df)
    classifier = KNNPlusClassifier(k=k)
    classifier.fit(encoded_training_data)

    feature_weights = None
    if classifier.feature_weights is not None:
        feature_weights = classifier.feature_weights.tolist()

    result = ReportResult(
        model_name="MyKNN+",
        config={
            "k": k,
            "vote_mode": classifier.config.vote_mode,
            "epsilon": classifier.config.epsilon,
        },
        artifacts={"feature_weights": feature_weights},
    )
    return result.to_dict()
