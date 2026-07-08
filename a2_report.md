# COMP3308 Assignment 2 Part 2: Report

Student 1: `530027564`  
Student 2: `530313995`

## 1. Introduction

The aim of this study is to implement four classifiers on the heart-failure survival prediction task: MyKNN, MyDT, MyKNN+, and MyDT+, and to compare them with a set of Weka baselines and stronger learners under 10-fold stratified cross-validation.

This study is important because the same dataset allows us to evaluate algorithmic trade-offs in a controlled setting: interpretability (decision trees), local instance-based prediction (kNN), model complexity control (DT pruning / pre-pruning), and performance uplift from ensemble methods. The comparison also clarifies whether our custom design choices produce measurable gains on this specific medical risk-prediction problem.

## 2. Data

The dataset is the assignment-provided discretized heart-failure dataset (`heart.csv`).

- Number of examples: 273
- Number of predictive attributes: 11
- Attribute type: all nominal (discrete categories)
- Number of classes: 2
- Class labels: `died`, `survived`

The attributes are:

`age`, `anaemia`, `CPK`, `diabetes`, `ejection_fraction`, `high_blood_pressure`, `platelets`, `serum_creatinine`, `serum_sodium`, `sex`, `smoking`, and `class`.

The first 11 columns are input attributes. The last column, `class`, is the label. In this report, `died` is used as the positive label for precision, recall, and F1-measure, because only using accuracy may hide how many real `died` cases are missed.

The folds file (`heart-folds.csv`) is stratified and size-balanced: fold sizes are `[28, 28, 28, 27, 27, 27, 27, 27, 27, 27]`, class counts are exactly `9 died` in every fold, and `survived` is `19` for the three 28-sized folds and `18` for the remaining seven folds.

## 3. The KNN+ and DT+ Algorithms

### 3.1 Baseline algorithms

MyKNN and MyDT are the standard algorithms implemented for this assignment. They are used as baseline classifiers, so that MyKNN+ and MyDT+ can be compared with them.

MyKNN follows the standard K-nearest neighbour process. It reads the training data, encodes the feature values, calculates the distance between a test sample and each training sample, selects the nearest `k` samples, and then uses majority voting to predict the class. In this experiment, `k=5`.

MyDT follows the standard decision tree process. It uses information gain to choose the best attribute at each split. It then recursively builds the tree until a stopping condition is reached. It does not use pruning. In a decision tree, each internal node tests one attribute, each branch represents an attribute value, and each leaf gives a class prediction.

The Part 1 functions still need to be callable by the automatic tests. Therefore, MyKNN and MyDT keep the required `classify` interfaces. For the report, we also added `benchmark` and `report` interfaces. These extra interfaces are used to collect predictions, runtime, model settings, and tree output. This makes the comparison between the standard and modified algorithms more consistent.

### 3.2 `k=5` and configuration

In this experiment, MyKNN and MyKNN+ both use `k=5`. This value is not hard-coded inside the classifier logic. It is stored in the YAML configuration file as `knn_k: 5`. The experiment runner reads this value and passes it to the KNN classifiers.

This design is useful because `k` is an important parameter in KNN. A smaller `k` is more sensitive to local patterns, but it can also be more sensitive to noise. A larger `k` makes the prediction smoother, but it may also make the classifier more biased towards the majority class. Therefore, `k` should be easy to change when running new experiments.

In this report, all MyKNN and MyKNN+ results are based on `k=5`.

### 3.3 MyKNN+ algorithm

MyKNN+ keeps the main KNN process, but changes two parts of the standard MyKNN:

- it uses feature weights when calculating distance
- it uses distance-weighted voting instead of uniform majority voting

In standard MyKNN, each attribute has the same importance when calculating the distance. This is simple, but it may not be ideal for this dataset. Some attributes may be more useful for separating `died` and `survived`, while some attributes may be less useful. If all attributes have the same weight, weak attributes may still affect the distance calculation.

To reduce this problem, MyKNN+ calculates feature weights using information gain. If an attribute gives more information about the class, it receives a larger weight. If an attribute gives little information, it receives a smaller weight. The aim is to make useful attributes more important in the distance calculation.

The second change is the voting method. Standard MyKNN uses uniform majority voting. This means that each of the nearest neighbours has one vote. MyKNN+ uses distance-weighted voting. A closer neighbour has a larger effect on the final prediction, and a farther neighbour has a smaller effect.

In the code, this is implemented using separate strategies for feature weighting and voting. MyKNN uses normal feature weights and uniform voting. MyKNN+ uses information gain feature weights and distance-weighted voting. The main KNN flow is reused. This makes the comparison clearer, because the main difference is the changed weighting and voting behaviour.

The expectation was that MyKNN+ may not always improve overall accuracy. However, it may improve recall or F1 for the positive class `died`, because it changes how neighbours contribute to the final prediction.

### 3.4 MyDT+ algorithm

MyDT+ keeps the main decision tree process, but changes the stopping rules. Standard MyDT builds the tree until the normal stopping conditions are reached. This can learn many details from the training data, but it can also create a large tree. A very large tree may fit the training data too closely and may not generalise well to new data.

MyDT+ uses pre-pruning. This means that the tree can stop growing earlier during training. MyDT+ uses three extra stopping settings:

- `max_depth = 5`
- `min_samples_split = 3`
- `min_gain = 0.01`

If the tree reaches the maximum depth, it stops splitting. If a node has too few samples, it stops splitting. If the best information gain is too small, it also stops splitting. The aim is to make the tree smaller and reduce the risk of overfitting.

In the code, MyDT and MyDT+ reuse most of the same decision tree building logic. The main difference is the stopping policy. MyDT uses the standard ID3-style stopping rules. MyDT+ uses the pre-pruning stopping policy.

Our expectation was that MyDT+ should have lower tree depth, fewer nodes, fewer leaves, and lower runtime. However, We did not expect it to always have higher accuracy, because pre-pruning may remove some useful splits.

### 3.5 Evaluation setup

The four implemented classifiers were evaluated using the same testing process. The program reads `heart-folds.csv`, generates training and testing files for each fold, runs each classifier, and then calculates the metrics in the same way.

The measured metrics are:

- accuracy
- precision
- recall
- F1-measure
- training time
- prediction time
- total time

This makes the results easier to compare. All implemented classifiers use the same fold split and the same metric calculation. The standard `classify` functions are still kept for the assignment tests, while the `benchmark` and `report` functions are used for the report.

During implementation, we first considered a simpler `csv + list[str]` method. We later used integer encoding with `pandas` and `numpy` because KNN distance calculation and DT splitting both repeatedly compare feature values. Encoding the values made the model internals cleaner and easier to test.

### Appendix requirement

Code for KNN+ and DT+ is included in Appendix A and Appendix B.

## 4. Results and Discussion

### Results

All custom models were evaluated with stratified 10-fold cross-validation using `heart-folds.csv`. Weka models were evaluated with Weka 3.8.7 using 10-fold cross-validation, with these required settings: Bagging and AdaBoostM1 used J48 as base learner, J48 was run in both pruned and unpruned modes, and IBk used `k=5`.

### Predictive performance table

| ZeroR   | 1R      | KNN     | NB      | MLP     | SVM     | MyKNN   | MyKNN+  | DT unpruned | DT pruned | MyDT    | MyDT+   | Bagg    | Boost   | RF      |
| ------- | ------- | ------- | ------- | ------- | ------- | ------- | ------- | ----------- | --------- | ------- | ------- | ------- | ------- | ------- |
| 67.0330 | 71.7949 | 71.0623 | 71.0623 | 63.7363 | 72.5275 | 68.8360 | 63.7566 | 65.9341     | 72.1612   | 64.1005 | 60.8333 | 69.5971 | 67.3993 | 68.1319 |

Accuracy values are percentages.

### Other performance measures

#### Custom models (positive class = `died`)

| Model  | Precision |   Recall |       F1 | Train time (s) | Predict time (s) | Total time (s) |
| ------ | --------: | -------: | -------: | -------------: | ---------------: | -------------: |
| MyKNN  |  0.540952 | 0.322222 | 0.391431 |       0.000005 |         0.000771 |       0.000775 |
| MyKNN+ |  0.441310 | 0.377778 | 0.401286 |       0.000521 |         0.000919 |       0.001440 |
| MyDT   |  0.467734 | 0.500000 | 0.472208 |       0.019618 |         0.000025 |       0.019643 |
| MyDT+  |  0.435855 | 0.466667 | 0.442128 |       0.015243 |         0.000020 |       0.015263 |

#### Weka models (positive class = `died`)

| Model            | Precision | Recall |    F1 | Build time (s) | CV time (s) |
| ---------------- | --------: | -----: | ----: | -------------: | ----------: |
| ZeroR            |         ? |  0.000 |     ? |           0.09 |        0.01 |
| 1R               |     0.582 |  0.511 | 0.544 |           0.08 |        0.01 |
| IBk (k=5)        |     0.612 |  0.333 | 0.432 |           0.09 |        0.01 |
| NB               |     0.585 |  0.422 | 0.490 |           0.09 |        0.01 |
| MLP              |     0.446 |  0.411 | 0.428 |           0.41 |        2.77 |
| SMO              |     0.595 |  0.522 | 0.556 |           0.11 |        0.09 |
| J48 unpruned     |     0.484 |  0.489 | 0.486 |           0.09 |        0.01 |
| J48 pruned       |     0.635 |  0.367 | 0.465 |           0.09 |        0.01 |
| Bagging (J48)    |     0.569 |  0.322 | 0.411 |            0.1 |        0.05 |
| AdaBoostM1 (J48) |     0.506 |  0.478 | 0.491 |           0.11 |        0.08 |
| Random Forest    |     0.524 |  0.367 | 0.431 |           0.12 |        0.15 |

ZeroR does not predict the positive class in this dataset split setup, so precision and F1 for class `died` are undefined (`?`) in Weka output.

### DT diagrams

Text-based diagrams for MyDT and MyDT+ trained on the full dataset are included in Appendix C and Appendix D.

### Discussion

1. Across all classifiers, the best accuracy is `SMO` at `72.5275%`. Among non-ensemble Weka models, SMO (72.5275%) and J48 pruned (72.1612%) are strongest. The weakest model is MyDT+ (60.8333%), while MLP (63.7363%) is also below several simpler Weka baselines. This shows that a more complex model is not always better on this dataset.

2. MyKNN+ does not improve overall accuracy compared with MyKNN. MyKNN has an accuracy of 68.8360%, while MyKNN+ has an accuracy of 63.7566%. This is a decrease of 5.0794 percentage points. MyKNN also has higher precision for the `died` class: 0.540952 compared with 0.441310.

   However, MyKNN+ has higher recall and F1 for `died`. Recall increases from 0.322222 to 0.377778, and F1 increases from 0.391431 to 0.401286. This means MyKNN+ finds more real `died` cases, but it also makes more false positive predictions. This is mostly consistent with the motivation of MyKNN+. Feature weighting and distance-weighted voting did not make the model more accurate overall, but they changed the prediction behaviour towards better positive-class recall.

   MyDT+ also does not improve accuracy compared with MyDT. MyDT has an accuracy of 64.1005%, while MyDT+ has an accuracy of 60.8333%. F1 also decreases from 0.472208 to 0.442128. This suggests that pre-pruning stopped some useful splits too early in this dataset. However, MyDT+ still has value because it reduces model size and runtime. MyDT has depth 9, 236 nodes, and 149 leaves, while MyDT+ has depth 5, 119 nodes, and 81 leaves. This shows that MyDT+ is a smaller and faster tree, even though its predictive performance is lower.

3. Comparing custom implementations with Weka equivalents: IBk(k=5) = 71.0623% vs MyKNN = 68.8360%; J48 pruned = 72.1612% and J48 unpruned = 65.9341% vs MyDT = 64.1005%. Weka implementations are stronger, especially for kNN, likely due to implementation-level optimizations and default handling details.

4. Pruning effect in Weka DT: J48 pruned (72.1612%) outperforms J48 unpruned (65.9341%) by `6.2271` points. This indicates substantial overfitting in the unpruned tree on this task.

5. Tree-based comparison (single vs ensembles): J48 pruned (72.1612%), Bagging(J48) (69.5971%), AdaBoostM1(J48) (67.3993%), RandomForest (68.1319%). In this run, the single pruned J48 is strongest; ensemble methods do not outperform it, suggesting the base tree already captures the dominant patterns and additional variance reduction / boosting does not translate into higher CV accuracy here.

Additional note: MyDT has much higher training time than MyKNN due to recursive split search, while prediction is very fast once the tree is built.

## 5. Conclusion

This study compared four custom classifiers and eleven Weka configurations on heart-failure survival prediction. Weka SMO and pruned J48 produced the highest accuracies, while custom models remained competitive but consistently lower. MyKNN+ and MyDT+ did not improve accuracy relative to their base versions in this dataset setting, despite targeted modifications.

However, the modified classifiers still show useful trade-offs. MyKNN+ improves recall and F1 for the `died` class, although its accuracy is lower. MyDT+ reduces tree depth, node count, leaf count, and runtime, although its predictive performance is lower. Therefore, these modifications are not simply better or worse. They are useful in different situations depending on what measure is more important.

Future work should include systematic hyperparameter tuning (k, pruning thresholds), repeated stratified CV with different random seeds, cost-sensitive evaluation for the `died` class, and calibration analysis to improve clinical usefulness beyond raw accuracy.

## 6. Reflection

### Reflection — Student 1 (`530027564`)

The most important learning outcome for me was turning algorithm definitions into strict, testable behaviour. The tie-breaking rules looked minor at first, but they materially changed outputs and reproducibility. I also learned to separate algorithm ideas from evaluation discipline: without controlled folds and consistent metrics, it is easy to over-claim improvements that are not real.

### Reflection — Student 2 (`530313995`)

The most important thing I learned from this assignment is that different classifiers can share a similar implementation structure, even when their model logic is different. While implementing KNN, KNN+, DT, and DT+, I found that data loading, encoding, cross-validation, metric calculation, and report output could be reused. The main differences were inside the classifiers. KNN mainly changes the distance and voting logic. DT mainly changes how attributes are selected and when the tree stops splitting. This helped me understand that clear interfaces make different algorithms easier to compare under the same testing process.

Another thing I learned is that implementation choices can affect both performance and reliability. I first considered a simpler `csv + list[str]` approach, but later used `pandas`, `numpy`, and integer encoding because KNN and DT repeatedly compare feature values and split data. Encoded integer arrays made these operations cleaner. However, this also introduced a new issue: the testing data must reuse the same encoding as the training data, and unseen testing values need a fallback. This made me think more about the trade-off between speed, code clarity, and robustness. I also found Python type annotations useful because they helped Pylance detect mistakes earlier when passing datasets, predictions, and metric results between modules.

## 7. Acknowledgement of AI Use

### AI Acknowledgement — Student 1 (`530027564`)

No AI tools were used in this assignment.

### AI Acknowledgement — Student 2 (`530313995`)

- I used AI tools in completing this assignment.
- I used the web version of an OpenAI GPT-5.5 model.
- I only used it to ask some questions about Python syntax and language features. A link to the relevant chat will be provided:
- https://chatgpt.com/share/69ff2bfc-c228-83ec-9691-eaa4a08d6dcb



# Appendices

## Appendix A. KNN+ Code

```python
class InformationGainFeatureWeightsStrategy:
    def compute(self, dataset: EncodedDataset) -> np.ndarray:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")

        n_features = dataset.features.shape[1]
        gains = np.zeros(n_features, dtype=float)
        sample_indices = np.arange(len(dataset.features), dtype=int)

        for feature_idx in range(n_features):
            gains[feature_idx] = information_gain_for_encoded_feature(
                dataset.features,
                dataset.labels,
                sample_indices,
                feature_idx,
            )

        total_gain = np.sum(gains)
        if np.isclose(total_gain, 0.0):
            return np.ones(n_features, dtype=float)
        return gains / total_gain


class UniformMajorityVoteStrategy:
    def choose_label(
        self,
        training_data: EncodedDataset,
        neighbor_indices: np.ndarray,
        distances: np.ndarray,
    ) -> int:
        if training_data.labels is None:
            raise ValueError("Training labels are not available.")
        topk_labels = training_data.labels[neighbor_indices]
        return majority_vote(topk_labels)


class DistanceWeightedVoteStrategy:
    def __init__(self, epsilon: float = KNN_PLUS_EPSILON) -> None:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive.")
        self.epsilon = epsilon

    def choose_label(
        self,
        training_data: EncodedDataset,
        neighbor_indices: np.ndarray,
        distances: np.ndarray,
    ) -> int:
        if training_data.labels is None:
            raise ValueError("Training labels are not available.")

        topk_labels = training_data.labels[neighbor_indices]
        topk_distances = distances[neighbor_indices]
        class_weights: dict[int, float] = {}

        for label, distance in zip(topk_labels, topk_distances):
            vote_weight = 1.0 / (float(distance) + self.epsilon)
            label_int = int(label)
            class_weights[label_int] = class_weights.get(label_int, 0.0) + vote_weight

        max_weight = max(class_weights.values())
        candidate_labels = [
            label for label, total_weight in class_weights.items()
            if np.isclose(total_weight, max_weight)
        ]
        return int(min(candidate_labels))


@dataclass
class KNNConfig:
    k: int
    use_feature_weights: bool
    vote_mode: str
    epsilon: float = KNN_PLUS_EPSILON


class BaseKNNClassifier:
    def __init__(
        self,
        config: KNNConfig,
        feature_weight_strategy: FeatureWeightStrategy,
        vote_strategy: VoteStrategy,
    ) -> None:
        if config.k <= 0:
            raise ValueError("k must be a positive integer.")

        self.config = config
        self.feature_weight_strategy = feature_weight_strategy
        self.vote_strategy = vote_strategy
        self.training_data: EncodedDataset | None = None
        self.feature_weights: np.ndarray | None = None

    def fit(self, dataset: EncodedDataset) -> None:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")
        if dataset.row_indices is None:
            raise ValueError("Training dataset must contain row_indices.")
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if len(dataset.features) == 0:
            raise ValueError("Training dataset must not be empty.")
        if self.config.k > len(dataset.features):
            raise ValueError("k must not be greater than the number of training samples.")

        self.training_data = dataset
        self.feature_weights = self.feature_weight_strategy.compute(dataset)

    def predict(self, testing_dataset: EncodedDataset) -> np.ndarray:
        if self.training_data is None:
            raise ValueError("BaseKNNClassifier must be fitted before predict().")

        predictions = np.zeros(len(testing_dataset.features), dtype=int)
        for i, one_feature_row in enumerate(testing_dataset.features):
            predictions[i] = self.predict_one(one_feature_row)
        return predictions

    def predict_one(self, one_feature_row: np.ndarray) -> int:
        if self.training_data is None:
            raise ValueError("BaseKNNClassifier must be fitted before predict_one().")

        distances = self._compute_distances(one_feature_row)
        neighbor_indices = self._sorted_neighbor_indices(distances)
        return self.vote_strategy.choose_label(self.training_data, neighbor_indices, distances)

    def _compute_distances(self, one_feature_row: np.ndarray) -> np.ndarray:
        if self.training_data is None or self.feature_weights is None:
            raise ValueError("Training data or feature weights are not available.")

        diff_matrix = (self.training_data.features != one_feature_row).astype(float)
        weighted_diff = diff_matrix * self.feature_weights
        weighted_sum = np.sum(weighted_diff, axis=1)
        return np.sqrt(weighted_sum)

    def _sorted_neighbor_indices(self, distances: np.ndarray) -> np.ndarray:
        if self.training_data is None or self.training_data.row_indices is None:
            raise ValueError("Training data or row indices are not available.")

        sort_order = np.lexsort((self.training_data.row_indices, distances))
        return sort_order[: self.config.k]


class KNNClassifier(BaseKNNClassifier):
    def __init__(self, k: int) -> None:
        super().__init__(
            config=KNNConfig(k=k, use_feature_weights=False, vote_mode="uniform_majority"),
            feature_weight_strategy=NoFeatureWeightsStrategy(),
            vote_strategy=UniformMajorityVoteStrategy(),
        )


class KNNPlusClassifier(BaseKNNClassifier):
    def __init__(self, k: int, epsilon: float = KNN_PLUS_EPSILON) -> None:
        super().__init__(
            config=KNNConfig(
                k=k,
                use_feature_weights=True,
                vote_mode="distance_weighted",
                epsilon=epsilon,
            ),
            feature_weight_strategy=InformationGainFeatureWeightsStrategy(),
            vote_strategy=DistanceWeightedVoteStrategy(epsilon=epsilon),
        )
```

## Appendix B. DT+ Code

```python
DT_PLUS_MAX_DEPTH = 5
DT_PLUS_MIN_SAMPLES_SPLIT = 3
DT_PLUS_MIN_GAIN = 0.01


@dataclass
class DTNode:
    is_leaf: bool
    predicted_label: int
    split_feature_idx: int | None = None
    children: dict[int, "DTNode"] | None = None


class StoppingPolicy(Protocol):
    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool: ...


class StandardStoppingPolicy:
    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool:
        return False


class PrePruningStoppingPolicy:
    def __init__(self, max_depth: int, min_samples_split: int, min_gain: float) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_gain = min_gain

    def should_stop(
        self,
        *,
        features: np.ndarray,
        labels: np.ndarray,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        depth: int,
        best_gain: float | None,
    ) -> bool:
        if depth >= self.max_depth:
            return True
        if len(sample_indices) < self.min_samples_split:
            return True
        if best_gain is not None and best_gain < self.min_gain:
            return True
        return False


@dataclass
class DTConfig:
    model_name: str
    split_criterion: str
    stopping_policy_name: str
    max_depth: int | None = None
    min_samples_split: int | None = None
    min_gain: float | None = None


class BaseDecisionTreeClassifier:
    def __init__(self, config: DTConfig, stopping_policy: StoppingPolicy) -> None:
        self.config = config
        self.stopping_policy = stopping_policy
        self.training_data: EncodedDataset | None = None
        self.feature_value_sets: list[np.ndarray] | None = None
        self.root: DTNode | None = None

    def fit(self, dataset: EncodedDataset, feature_value_sets: list[np.ndarray]) -> None:
        if dataset.labels is None:
            raise ValueError("Training dataset must contain labels.")
        if len(dataset.features) != len(dataset.labels):
            raise ValueError("Feature row count and label count do not match.")
        if len(dataset.features) == 0:
            raise ValueError("Training dataset must not be empty.")

        self.training_data = dataset
        self.feature_value_sets = feature_value_sets

        all_sample_indices = np.arange(len(dataset.features), dtype=int)
        all_feature_indices = np.arange(dataset.features.shape[1], dtype=int)
        default_label = self._majority_label(all_sample_indices)

        self.root = self._build_tree(
            sample_indices=all_sample_indices,
            available_feature_indices=all_feature_indices,
            default_label=default_label,
            depth=0,
        )

    def predict(self, testing_dataset: EncodedDataset) -> np.ndarray:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before predict().")

        predictions = np.zeros(len(testing_dataset.features), dtype=int)
        for i, one_feature_row in enumerate(testing_dataset.features):
            predictions[i] = self.predict_one(one_feature_row)
        return predictions

    def predict_one(self, one_feature_row: np.ndarray) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before predict_one().")

        current = self.root
        while not current.is_leaf:
            if current.split_feature_idx is None or current.children is None:
                raise ValueError("Invalid tree structure: non-leaf node is incomplete.")

            feature_value = int(one_feature_row[current.split_feature_idx])
            if feature_value not in current.children:
                return current.predicted_label
            current = current.children[feature_value]

        return current.predicted_label

    def _build_tree(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
        default_label: int,
        depth: int,
    ) -> DTNode:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        if self.feature_value_sets is None:
            raise ValueError("Feature value sets are not available.")

        if len(sample_indices) == 0:
            return DTNode(is_leaf=True, predicted_label=default_label)

        current_majority_label = self._majority_label(sample_indices)

        if self._all_same_label(sample_indices):
            pure_label = int(self.training_data.labels[sample_indices[0]])
            return DTNode(is_leaf=True, predicted_label=pure_label)

        if self._cannot_split_further(sample_indices, available_feature_indices):
            return DTNode(is_leaf=True, predicted_label=current_majority_label)

        best_feature_idx, best_gain = self._choose_best_feature(
            sample_indices=sample_indices,
            available_feature_indices=available_feature_indices,
        )

        if self.stopping_policy.should_stop(
            features=self.training_data.features,
            labels=self.training_data.labels,
            sample_indices=sample_indices,
            available_feature_indices=available_feature_indices,
            depth=depth,
            best_gain=best_gain,
        ):
            return DTNode(is_leaf=True, predicted_label=current_majority_label)

        children: dict[int, DTNode] = {}
        split_result = self._split_indices_by_feature(sample_indices, best_feature_idx)

        next_available_features = available_feature_indices[
            available_feature_indices != best_feature_idx
        ]

        for feature_value in self.feature_value_sets[best_feature_idx]:
            feature_value_int = int(feature_value)
            child_sample_indices = split_result.get(feature_value_int, np.array([], dtype=int))
            child_node = self._build_tree(
                sample_indices=child_sample_indices,
                available_feature_indices=next_available_features,
                default_label=current_majority_label,
                depth=depth + 1,
            )
            children[feature_value_int] = child_node

        return DTNode(
            is_leaf=False,
            predicted_label=current_majority_label,
            split_feature_idx=best_feature_idx,
            children=children,
        )

    def _choose_best_feature(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
    ) -> tuple[int, float]:
        best_feature_idx: int | None = None
        best_gain = -float("inf")

        for feature_idx in available_feature_indices:
            gain = self._information_gain(sample_indices, int(feature_idx))
            if gain > best_gain or (
                np.isclose(gain, best_gain)
                and (best_feature_idx is None or int(feature_idx) < best_feature_idx)
            ):
                best_gain = gain
                best_feature_idx = int(feature_idx)

        if best_feature_idx is None:
            raise ValueError("No valid feature found for splitting.")
        return best_feature_idx, best_gain

    def _information_gain(self, sample_indices: np.ndarray, feature_idx: int) -> float:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        return information_gain_for_encoded_feature(
            self.training_data.features,
            self.training_data.labels,
            sample_indices,
            feature_idx,
        )

    def _split_indices_by_feature(
        self,
        sample_indices: np.ndarray,
        feature_idx: int,
    ) -> dict[int, np.ndarray]:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        feature_values = self.training_data.features[sample_indices, feature_idx]
        split_result: dict[int, list[int]] = {}
        for local_pos, feature_value in enumerate(feature_values):
            feature_value_int = int(feature_value)
            original_sample_idx = int(sample_indices[local_pos])
            split_result.setdefault(feature_value_int, []).append(original_sample_idx)

        return {
            feature_value: np.array(indices, dtype=int)
            for feature_value, indices in split_result.items()
        }

    def _majority_label(self, sample_indices: np.ndarray) -> int:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        subset_labels = self.training_data.labels[sample_indices]
        return majority_vote(subset_labels)

    def _all_same_label(self, sample_indices: np.ndarray) -> bool:
        if self.training_data is None or self.training_data.labels is None:
            raise ValueError("Training data is not available.")
        subset_labels = self.training_data.labels[sample_indices]
        return np.all(subset_labels == subset_labels[0]) # type: ignore

    def _cannot_split_further(
        self,
        sample_indices: np.ndarray,
        available_feature_indices: np.ndarray,
    ) -> bool:
        if self.training_data is None:
            raise ValueError("Training data is not available.")

        if len(available_feature_indices) == 0:
            return True

        for feature_idx in available_feature_indices:
            feature_values = self.training_data.features[sample_indices, int(feature_idx)]
            if not np.all(feature_values == feature_values[0]):
                return False
        return True

    def tree_to_lines(
        self,
        feature_value_decoders: list[dict[int, str]] | None = None,
        label_decoder: dict[int, str] | None = None,
    ) -> list[str]:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before tree_to_lines().")
        lines: list[str] = []
        self._tree_to_lines_recursive(
            node=self.root,
            depth=0,
            lines=lines,
            feature_value_decoders=feature_value_decoders,
            label_decoder=label_decoder,
        )
        return lines

    def _tree_to_lines_recursive(
        self,
        node: DTNode,
        depth: int,
        lines: list[str],
        feature_value_decoders: list[dict[int, str]] | None = None,
        label_decoder: dict[int, str] | None = None,
    ) -> None:
        indent = "  " * depth
        if node.is_leaf:
            leaf_label_text = f"label={node.predicted_label}"
            if label_decoder is not None and node.predicted_label in label_decoder:
                leaf_label_text = f"label={node.predicted_label}[{label_decoder[node.predicted_label]}]"
            lines.append(f"{indent}Leaf({leaf_label_text})")
            return

        if node.split_feature_idx is None or node.children is None:
            raise ValueError("Invalid tree structure: non-leaf node is incomplete.")

        fallback_label_text = f"fallback_label={node.predicted_label}"
        if label_decoder is not None and node.predicted_label in label_decoder:
            fallback_label_text = (
                f"fallback_label={node.predicted_label}[{label_decoder[node.predicted_label]}]"
            )

        lines.append(f"{indent}Node(feature={node.split_feature_idx}, {fallback_label_text})")
        for feature_value in sorted(node.children.keys()):
            value_text = f"value={feature_value}"
            if (
                feature_value_decoders is not None
                and node.split_feature_idx < len(feature_value_decoders)
                and feature_value in feature_value_decoders[node.split_feature_idx]
            ):
                original_value = feature_value_decoders[node.split_feature_idx][feature_value]
                value_text = f"value={feature_value}[{original_value}]"

            lines.append(f"{indent}  {value_text}")
            self._tree_to_lines_recursive(
                node=node.children[feature_value],
                depth=depth + 2,
                lines=lines,
                feature_value_decoders=feature_value_decoders,
                label_decoder=label_decoder,
            )

    def get_tree_depth(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before get_tree_depth().")
        return self._get_tree_depth_recursive(self.root)

    def _get_tree_depth_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 0
        if node.children is None or len(node.children) == 0:
            return 0
        return 1 + max(self._get_tree_depth_recursive(child) for child in node.children.values())

    def count_nodes(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before count_nodes().")
        return self._count_nodes_recursive(self.root)

    def _count_nodes_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 1
        if node.children is None:
            return 1
        return 1 + sum(self._count_nodes_recursive(child) for child in node.children.values())

    def count_leaves(self) -> int:
        if self.root is None:
            raise ValueError("BaseDecisionTreeClassifier must be fitted before count_leaves().")
        return self._count_leaves_recursive(self.root)

    def _count_leaves_recursive(self, node: DTNode) -> int:
        if node.is_leaf:
            return 1
        if node.children is None:
            return 1
        return sum(self._count_leaves_recursive(child) for child in node.children.values())


class DecisionTreeClassifier(BaseDecisionTreeClassifier):
    def __init__(self) -> None:
        super().__init__(
            config=DTConfig(
                model_name="MyDT",
                split_criterion="information_gain",
                stopping_policy_name="standard_id3",
            ),
            stopping_policy=StandardStoppingPolicy(),
        )


class DecisionTreePlusClassifier(BaseDecisionTreeClassifier):
    def __init__(
        self,
        max_depth: int = DT_PLUS_MAX_DEPTH,
        min_samples_split: int = DT_PLUS_MIN_SAMPLES_SPLIT,
        min_gain: float = DT_PLUS_MIN_GAIN,
    ) -> None:
        super().__init__(
            config=DTConfig(
                model_name="MyDT+",
                split_criterion="information_gain",
                stopping_policy_name="pre_pruning",
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_gain=min_gain,
            ),
            stopping_policy=PrePruningStoppingPolicy(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_gain=min_gain,
            ),
        )
```

## Appendix C. MyDT Diagram

```text
Node(feature=7, fallback_label=1[survived])
  value=0[high]
    Node(feature=8, fallback_label=0[died])
      value=0[normal]
        Node(feature=5, fallback_label=1[survived])
          value=0[no]
            Node(feature=3, fallback_label=1[survived])
              value=0[yes]
                Node(feature=0, fallback_label=0[died])
                  value=0[[61-70]]
                    Leaf(label=0[died])
                  value=1[[40-50]]
                    Node(feature=10, fallback_label=0[died])
                      value=0[no]
                        Leaf(label=1[survived])
                      value=1[yes]
                        Leaf(label=0[died])
                  value=2[[51-60]]
                    Node(feature=9, fallback_label=1[survived])
                      value=0[M]
                        Leaf(label=1[survived])
                      value=1[F]
                        Leaf(label=0[died])
                  value=3[70plus]
                    Leaf(label=0[died])
              value=1[no]
                Node(feature=10, fallback_label=1[survived])
                  value=0[no]
                    Node(feature=0, fallback_label=1[survived])
                      value=0[[61-70]]
                        Node(feature=4, fallback_label=1[survived])
                          value=0[low]
                            Leaf(label=1[survived])
                          value=1[normal]
                            Node(feature=1, fallback_label=0[died])
                              value=0[yes]
                                Leaf(label=1[survived])
                              value=1[no]
                                Leaf(label=0[died])
                          value=2[borderline]
                            Leaf(label=1[survived])
                          value=3[mildly-low]
                            Leaf(label=1[survived])
                      value=1[[40-50]]
                        Leaf(label=0[died])
                      value=2[[51-60]]
                        Node(feature=1, fallback_label=1[survived])
                          value=0[yes]
                            Node(feature=9, fallback_label=0[died])
                              value=0[M]
                                Leaf(label=0[died])
                              value=1[F]
                                Leaf(label=1[survived])
                          value=1[no]
                            Leaf(label=1[survived])
                      value=3[70plus]
                        Node(feature=2, fallback_label=0[died])
                          value=0[normal]
                            Leaf(label=1[survived])
                          value=1[high]
                            Leaf(label=0[died])
                          value=2[very-high]
                            Leaf(label=0[died])
                          value=3[severely-high]
                            Leaf(label=0[died])
                  value=1[yes]
                    Leaf(label=1[survived])
          value=1[yes]
            Node(feature=0, fallback_label=0[died])
              value=0[[61-70]]
                Leaf(label=0[died])
              value=1[[40-50]]
                Leaf(label=0[died])
              value=2[[51-60]]
                Node(feature=1, fallback_label=1[survived])
                  value=0[yes]
                    Node(feature=9, fallback_label=0[died])
                      value=0[M]
                        Leaf(label=1[survived])
                      value=1[F]
                        Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=3[70plus]
                Leaf(label=0[died])
      value=1[low]
        Node(feature=6, fallback_label=0[died])
          value=0[normal]
            Node(feature=4, fallback_label=0[died])
              value=0[low]
                Node(feature=0, fallback_label=0[died])
                  value=0[[61-70]]
                    Node(feature=3, fallback_label=0[died])
                      value=0[yes]
                        Leaf(label=0[died])
                      value=1[no]
                        Node(feature=5, fallback_label=1[survived])
                          value=0[no]
                            Leaf(label=1[survived])
                          value=1[yes]
                            Leaf(label=0[died])
                  value=1[[40-50]]
                    Node(feature=9, fallback_label=0[died])
                      value=0[M]
                        Leaf(label=1[survived])
                      value=1[F]
                        Leaf(label=0[died])
                  value=2[[51-60]]
                    Node(feature=1, fallback_label=0[died])
                      value=0[yes]
                        Leaf(label=0[died])
                      value=1[no]
                        Node(feature=3, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=1[survived])
                          value=1[no]
                            Leaf(label=0[died])
                  value=3[70plus]
                    Node(feature=3, fallback_label=0[died])
                      value=0[yes]
                        Node(feature=5, fallback_label=0[died])
                          value=0[no]
                            Leaf(label=1[survived])
                          value=1[yes]
                            Leaf(label=0[died])
                      value=1[no]
                        Leaf(label=0[died])
              value=1[normal]
                Leaf(label=1[survived])
              value=2[borderline]
                Leaf(label=1[survived])
              value=3[mildly-low]
                Node(feature=2, fallback_label=0[died])
                  value=0[normal]
                    Leaf(label=0[died])
                  value=1[high]
                    Leaf(label=0[died])
                  value=2[very-high]
                    Leaf(label=1[survived])
                  value=3[severely-high]
                    Leaf(label=0[died])
          value=1[low]
            Leaf(label=0[died])
          value=2[high]
            Leaf(label=0[died])
          value=3[very-high]
            Leaf(label=0[died])
      value=2[high]
        Leaf(label=0[died])
  value=1[normal]
    Node(feature=4, fallback_label=1[survived])
      value=0[low]
        Node(feature=0, fallback_label=1[survived])
          value=0[[61-70]]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Node(feature=5, fallback_label=1[survived])
                  value=0[no]
                    Node(feature=9, fallback_label=1[survived])
                      value=0[M]
                        Leaf(label=1[survived])
                      value=1[F]
                        Leaf(label=0[died])
                  value=1[yes]
                    Leaf(label=1[survived])
              value=1[high]
                Node(feature=10, fallback_label=1[survived])
                  value=0[no]
                    Node(feature=1, fallback_label=1[survived])
                      value=0[yes]
                        Node(feature=3, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=1[survived])
                          value=1[no]
                            Node(feature=5, fallback_label=1[survived])
                              value=0[no]
                                Leaf(label=1[survived])
                              value=1[yes]
                                Node(feature=9, fallback_label=0[died])
                                  value=0[M]
                                    Leaf(label=0[died])
                                  value=1[F]
                                    Leaf(label=1[survived])
                      value=1[no]
                        Leaf(label=1[survived])
                  value=1[yes]
                    Node(feature=5, fallback_label=0[died])
                      value=0[no]
                        Leaf(label=0[died])
                      value=1[yes]
                        Node(feature=1, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=0[died])
                          value=1[no]
                            Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
          value=1[[40-50]]
            Node(feature=6, fallback_label=1[survived])
              value=0[normal]
                Node(feature=5, fallback_label=1[survived])
                  value=0[no]
                    Node(feature=2, fallback_label=1[survived])
                      value=0[normal]
                        Leaf(label=1[survived])
                      value=1[high]
                        Node(feature=10, fallback_label=1[survived])
                          value=0[no]
                            Node(feature=3, fallback_label=1[survived])
                              value=0[yes]
                                Node(feature=1, fallback_label=1[survived])
                                  value=0[yes]
                                    Leaf(label=0[died])
                                  value=1[no]
                                    Leaf(label=1[survived])
                              value=1[no]
                                Node(feature=1, fallback_label=0[died])
                                  value=0[yes]
                                    Leaf(label=1[survived])
                                  value=1[no]
                                    Leaf(label=0[died])
                          value=1[yes]
                            Leaf(label=1[survived])
                      value=2[very-high]
                        Node(feature=1, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=1[survived])
                          value=1[no]
                            Node(feature=10, fallback_label=0[died])
                              value=0[no]
                                Leaf(label=0[died])
                              value=1[yes]
                                Leaf(label=1[survived])
                      value=3[severely-high]
                        Leaf(label=1[survived])
                  value=1[yes]
                    Node(feature=2, fallback_label=0[died])
                      value=0[normal]
                        Leaf(label=0[died])
                      value=1[high]
                        Node(feature=3, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=1[survived])
                          value=1[no]
                            Leaf(label=0[died])
                      value=2[very-high]
                        Leaf(label=1[survived])
                      value=3[severely-high]
                        Leaf(label=0[died])
              value=1[low]
                Node(feature=1, fallback_label=0[died])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=2[high]
                Leaf(label=1[survived])
              value=3[very-high]
                Leaf(label=1[survived])
          value=2[[51-60]]
            Node(feature=6, fallback_label=1[survived])
              value=0[normal]
                Node(feature=2, fallback_label=1[survived])
                  value=0[normal]
                    Node(feature=1, fallback_label=1[survived])
                      value=0[yes]
                        Node(feature=5, fallback_label=1[survived])
                          value=0[no]
                            Node(feature=8, fallback_label=0[died])
                              value=0[normal]
                                Leaf(label=0[died])
                              value=1[low]
                                Leaf(label=1[survived])
                              value=2[high]
                                Leaf(label=0[died])
                          value=1[yes]
                            Leaf(label=1[survived])
                      value=1[no]
                        Leaf(label=1[survived])
                  value=1[high]
                    Node(feature=1, fallback_label=1[survived])
                      value=0[yes]
                        Leaf(label=0[died])
                      value=1[no]
                        Leaf(label=1[survived])
                  value=2[very-high]
                    Node(feature=8, fallback_label=0[died])
                      value=0[normal]
                        Node(feature=5, fallback_label=1[survived])
                          value=0[no]
                            Node(feature=9, fallback_label=0[died])
                              value=0[M]
                                Leaf(label=0[died])
                              value=1[F]
                                Leaf(label=1[survived])
                          value=1[yes]
                            Leaf(label=1[survived])
                      value=1[low]
                        Leaf(label=0[died])
                      value=2[high]
                        Leaf(label=0[died])
                  value=3[severely-high]
                    Leaf(label=0[died])
              value=1[low]
                Leaf(label=1[survived])
              value=2[high]
                Node(feature=2, fallback_label=0[died])
                  value=0[normal]
                    Leaf(label=1[survived])
                  value=1[high]
                    Leaf(label=0[died])
                  value=2[very-high]
                    Leaf(label=0[died])
                  value=3[severely-high]
                    Leaf(label=0[died])
              value=3[very-high]
                Leaf(label=1[survived])
          value=3[70plus]
            Node(feature=2, fallback_label=0[died])
              value=0[normal]
                Leaf(label=0[died])
              value=1[high]
                Node(feature=3, fallback_label=1[survived])
                  value=0[yes]
                    Node(feature=1, fallback_label=0[died])
                      value=0[yes]
                        Leaf(label=1[survived])
                      value=1[no]
                        Leaf(label=0[died])
                  value=1[no]
                    Node(feature=9, fallback_label=1[survived])
                      value=0[M]
                        Node(feature=1, fallback_label=1[survived])
                          value=0[yes]
                            Leaf(label=0[died])
                          value=1[no]
                            Node(feature=8, fallback_label=1[survived])
                              value=0[normal]
                                Leaf(label=1[survived])
                              value=1[low]
                                Node(feature=5, fallback_label=0[died])
                                  value=0[no]
                                    Leaf(label=0[died])
                                  value=1[yes]
                                    Leaf(label=1[survived])
                              value=2[high]
                                Leaf(label=1[survived])
                      value=1[F]
                        Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=0[died])
      value=1[normal]
        Node(feature=0, fallback_label=1[survived])
          value=0[[61-70]]
            Node(feature=5, fallback_label=1[survived])
              value=0[no]
                Node(feature=3, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=1[survived])
                  value=1[no]
                    Node(feature=1, fallback_label=0[died])
                      value=0[yes]
                        Leaf(label=0[died])
                      value=1[no]
                        Leaf(label=1[survived])
              value=1[yes]
                Leaf(label=1[survived])
          value=1[[40-50]]
            Leaf(label=1[survived])
          value=2[[51-60]]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Leaf(label=1[survived])
              value=1[high]
                Node(feature=3, fallback_label=0[died])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
          value=3[70plus]
            Leaf(label=0[died])
      value=2[borderline]
        Node(feature=3, fallback_label=1[survived])
          value=0[yes]
            Node(feature=1, fallback_label=0[died])
              value=0[yes]
                Leaf(label=0[died])
              value=1[no]
                Node(feature=0, fallback_label=1[survived])
                  value=0[[61-70]]
                    Node(feature=2, fallback_label=0[died])
                      value=0[normal]
                        Leaf(label=0[died])
                      value=1[high]
                        Leaf(label=1[survived])
                      value=2[very-high]
                        Leaf(label=0[died])
                      value=3[severely-high]
                        Leaf(label=0[died])
                  value=1[[40-50]]
                    Leaf(label=1[survived])
                  value=2[[51-60]]
                    Leaf(label=1[survived])
                  value=3[70plus]
                    Leaf(label=1[survived])
          value=1[no]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Leaf(label=1[survived])
              value=1[high]
                Node(feature=6, fallback_label=1[survived])
                  value=0[normal]
                    Node(feature=0, fallback_label=1[survived])
                      value=0[[61-70]]
                        Leaf(label=1[survived])
                      value=1[[40-50]]
                        Node(feature=1, fallback_label=0[died])
                          value=0[yes]
                            Leaf(label=1[survived])
                          value=1[no]
                            Leaf(label=0[died])
                      value=2[[51-60]]
                        Leaf(label=1[survived])
                      value=3[70plus]
                        Leaf(label=1[survived])
                  value=1[low]
                    Leaf(label=0[died])
                  value=2[high]
                    Leaf(label=1[survived])
                  value=3[very-high]
                    Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
      value=3[mildly-low]
        Node(feature=5, fallback_label=1[survived])
          value=0[no]
            Leaf(label=1[survived])
          value=1[yes]
            Node(feature=0, fallback_label=1[survived])
              value=0[[61-70]]
                Node(feature=1, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=1[survived])
                  value=1[no]
                    Leaf(label=0[died])
              value=1[[40-50]]
                Leaf(label=1[survived])
              value=2[[51-60]]
                Leaf(label=1[survived])
              value=3[70plus]
                Node(feature=2, fallback_label=1[survived])
                  value=0[normal]
                    Leaf(label=0[died])
                  value=1[high]
                    Leaf(label=1[survived])
                  value=2[very-high]
                    Leaf(label=1[survived])
                  value=3[severely-high]
                    Leaf(label=1[survived])
  value=2[low]
    Leaf(label=1[survived])
```

## Appendix D. MyDT+ Diagram

```text
Node(feature=7, fallback_label=1[survived])
  value=0[high]
    Node(feature=8, fallback_label=0[died])
      value=0[normal]
        Node(feature=5, fallback_label=1[survived])
          value=0[no]
            Node(feature=3, fallback_label=1[survived])
              value=0[yes]
                Node(feature=0, fallback_label=0[died])
                  value=0[[61-70]]
                    Leaf(label=0[died])
                  value=1[[40-50]]
                    Leaf(label=0[died])
                  value=2[[51-60]]
                    Leaf(label=1[survived])
                  value=3[70plus]
                    Leaf(label=0[died])
              value=1[no]
                Node(feature=10, fallback_label=1[survived])
                  value=0[no]
                    Leaf(label=1[survived])
                  value=1[yes]
                    Leaf(label=1[survived])
          value=1[yes]
            Node(feature=0, fallback_label=0[died])
              value=0[[61-70]]
                Leaf(label=0[died])
              value=1[[40-50]]
                Leaf(label=0[died])
              value=2[[51-60]]
                Node(feature=1, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=3[70plus]
                Leaf(label=0[died])
      value=1[low]
        Node(feature=6, fallback_label=0[died])
          value=0[normal]
            Node(feature=4, fallback_label=0[died])
              value=0[low]
                Node(feature=0, fallback_label=0[died])
                  value=0[[61-70]]
                    Leaf(label=0[died])
                  value=1[[40-50]]
                    Leaf(label=0[died])
                  value=2[[51-60]]
                    Leaf(label=0[died])
                  value=3[70plus]
                    Leaf(label=0[died])
              value=1[normal]
                Leaf(label=1[survived])
              value=2[borderline]
                Leaf(label=1[survived])
              value=3[mildly-low]
                Node(feature=2, fallback_label=0[died])
                  value=0[normal]
                    Leaf(label=0[died])
                  value=1[high]
                    Leaf(label=0[died])
                  value=2[very-high]
                    Leaf(label=1[survived])
                  value=3[severely-high]
                    Leaf(label=0[died])
          value=1[low]
            Leaf(label=0[died])
          value=2[high]
            Leaf(label=0[died])
          value=3[very-high]
            Leaf(label=0[died])
      value=2[high]
        Leaf(label=0[died])
  value=1[normal]
    Node(feature=4, fallback_label=1[survived])
      value=0[low]
        Node(feature=0, fallback_label=1[survived])
          value=0[[61-70]]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Node(feature=5, fallback_label=1[survived])
                  value=0[no]
                    Leaf(label=1[survived])
                  value=1[yes]
                    Leaf(label=1[survived])
              value=1[high]
                Node(feature=10, fallback_label=1[survived])
                  value=0[no]
                    Leaf(label=1[survived])
                  value=1[yes]
                    Leaf(label=0[died])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
          value=1[[40-50]]
            Node(feature=6, fallback_label=1[survived])
              value=0[normal]
                Node(feature=5, fallback_label=1[survived])
                  value=0[no]
                    Leaf(label=1[survived])
                  value=1[yes]
                    Leaf(label=0[died])
              value=1[low]
                Node(feature=1, fallback_label=0[died])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=2[high]
                Leaf(label=1[survived])
              value=3[very-high]
                Leaf(label=1[survived])
          value=2[[51-60]]
            Node(feature=6, fallback_label=1[survived])
              value=0[normal]
                Node(feature=2, fallback_label=1[survived])
                  value=0[normal]
                    Leaf(label=1[survived])
                  value=1[high]
                    Leaf(label=1[survived])
                  value=2[very-high]
                    Leaf(label=0[died])
                  value=3[severely-high]
                    Leaf(label=0[died])
              value=1[low]
                Leaf(label=1[survived])
              value=2[high]
                Leaf(label=0[died])
              value=3[very-high]
                Leaf(label=1[survived])
          value=3[70plus]
            Node(feature=2, fallback_label=0[died])
              value=0[normal]
                Leaf(label=0[died])
              value=1[high]
                Node(feature=3, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=0[died])
      value=1[normal]
        Node(feature=0, fallback_label=1[survived])
          value=0[[61-70]]
            Node(feature=5, fallback_label=1[survived])
              value=0[no]
                Node(feature=3, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=1[survived])
                  value=1[no]
                    Leaf(label=0[died])
              value=1[yes]
                Leaf(label=1[survived])
          value=1[[40-50]]
            Leaf(label=1[survived])
          value=2[[51-60]]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Leaf(label=1[survived])
              value=1[high]
                Node(feature=3, fallback_label=0[died])
                  value=0[yes]
                    Leaf(label=0[died])
                  value=1[no]
                    Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
          value=3[70plus]
            Leaf(label=0[died])
      value=2[borderline]
        Node(feature=3, fallback_label=1[survived])
          value=0[yes]
            Node(feature=1, fallback_label=0[died])
              value=0[yes]
                Leaf(label=0[died])
              value=1[no]
                Node(feature=0, fallback_label=1[survived])
                  value=0[[61-70]]
                    Leaf(label=0[died])
                  value=1[[40-50]]
                    Leaf(label=1[survived])
                  value=2[[51-60]]
                    Leaf(label=1[survived])
                  value=3[70plus]
                    Leaf(label=1[survived])
          value=1[no]
            Node(feature=2, fallback_label=1[survived])
              value=0[normal]
                Leaf(label=1[survived])
              value=1[high]
                Node(feature=6, fallback_label=1[survived])
                  value=0[normal]
                    Leaf(label=1[survived])
                  value=1[low]
                    Leaf(label=0[died])
                  value=2[high]
                    Leaf(label=1[survived])
                  value=3[very-high]
                    Leaf(label=1[survived])
              value=2[very-high]
                Leaf(label=1[survived])
              value=3[severely-high]
                Leaf(label=1[survived])
      value=3[mildly-low]
        Node(feature=5, fallback_label=1[survived])
          value=0[no]
            Leaf(label=1[survived])
          value=1[yes]
            Node(feature=0, fallback_label=1[survived])
              value=0[[61-70]]
                Node(feature=1, fallback_label=1[survived])
                  value=0[yes]
                    Leaf(label=1[survived])
                  value=1[no]
                    Leaf(label=0[died])
              value=1[[40-50]]
                Leaf(label=1[survived])
              value=2[[51-60]]
                Leaf(label=1[survived])
              value=3[70plus]
                Node(feature=2, fallback_label=1[survived])
                  value=0[normal]
                    Leaf(label=0[died])
                  value=1[high]
                    Leaf(label=1[survived])
                  value=2[very-high]
                    Leaf(label=1[survived])
                  value=3[severely-high]
                    Leaf(label=1[survived])
  value=2[low]
    Leaf(label=1[survived])
```
