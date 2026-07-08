# COMP3308 Assignment 2 Part 2: Report

Student 1: `530027564`  
Student 2: `530313995`

## 1. Introduction

The aim of this report is to compare different classifiers on the heart failure survival prediction task. This is a supervised classification task. Each sample has a known class label, and the model needs to predict whether the patient is `died` or `survived` from the input attributes.

This report compares three groups of classifiers:

- the standard classifiers implemented for the assignment: **MyKNN** and **MyDT**
- the modified classifiers: **MyKNN+** and **MyDT+**
- the Weka classifiers

The main goal is not only to find the classifier with the highest accuracy. The main goal is to use benchmark results to understand the trade-off between different classifiers. Accuracy is useful, but it is not enough by itself. In this task, precision, recall, F1-measure, runtime, and decision tree complexity are also important.

This study is important because different classifiers may be useful in different situations. One classifier may have higher overall accuracy. Another classifier may find more `died` cases. Another classifier may be faster or easier to explain. Therefore, this report compares the classifiers using several measures, not only one number.

---

## 2. Data

The dataset used in this assignment is the modified Heart Failure dataset. Each row represents one patient record. The task is to predict whether the patient died or survived during the follow-up period.

The dataset contains **273 examples**. Each example has **11 input attributes** and one class label. The input attributes are nominal or discretised values. This means that the original numeric values have already been converted into categories.

The attributes are:

```text
age, anaemia, CPK, diabetes, ejection_fraction,
high_blood_pressure, platelets, serum_creatinine,
serum_sodium, sex, smoking, class
````

The first 11 columns are input attributes. The last column, `class`, is the label. The class has two possible values:

* `died`
* `survived`

In this report, `died` is used as the positive label for precision, recall, and F1-measure. This is because only looking at overall accuracy can be misleading. For example, a classifier may have acceptable accuracy, but it may still miss many real `died` cases. Therefore, recall and F1-measure are useful extra measures for this task.

---

## 3. The KNN+ and DT+ Algorithms

### 3.1 Baseline algorithms

MyKNN and MyDT are the standard algorithms implemented for this assignment. They are used as baseline classifiers, so that MyKNN+ and MyDT+ can be compared with them.

MyKNN follows the standard K-nearest neighbour process. It reads the training data, encodes the feature values, calculates the distance between a test sample and each training sample, selects the nearest `k` samples, and then uses majority voting to predict the class. In this experiment, `k=5`.

MyDT follows the standard decision tree process. It uses information gain to choose the best attribute at each split. It then recursively builds the tree until a stopping condition is reached. It does not use pruning. In a decision tree, each internal node tests one attribute, each branch represents an attribute value, and each leaf gives a class prediction.

The Part 1 functions still need to be callable by the automatic tests. Therefore, MyKNN and MyDT keep the required `classify` interfaces. For the report, I also added `benchmark` and `report` interfaces. These extra interfaces are used to collect predictions, runtime, model settings, and tree output. This makes the comparison between the standard and modified algorithms more consistent.

---

### 3.2 `k=5` and configuration

In this experiment, MyKNN and MyKNN+ both use `k=5`. This value is not hard-coded inside the classifier logic. It is stored in the YAML configuration file as `knn_k: 5`. The experiment runner reads this value and passes it to the KNN classifiers.

This design is useful because `k` is an important parameter in KNN. A smaller `k` is more sensitive to local patterns, but it can also be more sensitive to noise. A larger `k` makes the prediction smoother, but it may also make the classifier more biased towards the majority class. Therefore, `k` should be easy to change when running new experiments.

In this report, all MyKNN and MyKNN+ results are based on `k=5`.

---

### 3.3 MyKNN+ algorithm

MyKNN+ keeps the main KNN process, but changes two parts of the standard MyKNN:

* it uses feature weights when calculating distance
* it uses distance-weighted voting instead of uniform majority voting

In standard MyKNN, each attribute has the same importance when calculating the distance. This is simple, but it may not be ideal for this dataset. Some attributes may be more useful for separating `died` and `survived`, while some attributes may be less useful. If all attributes have the same weight, weak attributes may still affect the distance calculation.

To reduce this problem, MyKNN+ calculates feature weights using information gain. If an attribute gives more information about the class, it receives a larger weight. If an attribute gives little information, it receives a smaller weight. The aim is to make useful attributes more important in the distance calculation.

The second change is the voting method. Standard MyKNN uses uniform majority voting. This means that each of the nearest neighbours has one vote. MyKNN+ uses distance-weighted voting. A closer neighbour has a larger effect on the final prediction, and a farther neighbour has a smaller effect.

In the code, this is implemented using separate strategies for feature weighting and voting. MyKNN uses normal feature weights and uniform voting. MyKNN+ uses information gain feature weights and distance-weighted voting. The main KNN flow is reused. This makes the comparison clearer, because the main difference is the changed weighting and voting behaviour.

My expectation was that MyKNN+ may not always improve overall accuracy. However, it may improve recall or F1 for the positive class `died`, because it changes how neighbours contribute to the final prediction.

---

### 3.4 MyDT+ algorithm

MyDT+ keeps the main decision tree process, but changes the stopping rules. Standard MyDT builds the tree until the normal stopping conditions are reached. This can learn many details from the training data, but it can also create a large tree. A very large tree may fit the training data too closely and may not generalise well to new data.

MyDT+ uses pre-pruning. This means that the tree can stop growing earlier during training. MyDT+ uses three extra stopping settings:

* `max_depth = 5`
* `min_samples_split = 3`
* `min_gain = 0.01`

If the tree reaches the maximum depth, it stops splitting. If a node has too few samples, it stops splitting. If the best information gain is too small, it also stops splitting. The aim is to make the tree smaller and reduce the risk of overfitting.

In the code, MyDT and MyDT+ reuse most of the same decision tree building logic. The main difference is the stopping policy. MyDT uses the standard ID3-style stopping rules. MyDT+ uses the pre-pruning stopping policy.

My expectation was that MyDT+ should have lower tree depth, fewer nodes, fewer leaves, and lower runtime. However, I did not expect it to always have higher accuracy, because pre-pruning may remove some useful splits.

---

### 3.5 Evaluation setup

The four implemented classifiers were evaluated using the same testing process. The program reads `heart-folds.csv`, generates training and testing files for each fold, runs each classifier, and then calculates the metrics in the same way.

The measured metrics are:

* accuracy
* precision
* recall
* F1-measure
* training time
* prediction time
* total time

This makes the results easier to compare. All implemented classifiers use the same fold split and the same metric calculation. The standard `classify` functions are still kept for the assignment tests, while the `benchmark` and `report` functions are used for the report.

During implementation, I first considered a simpler `csv + list[str]` method. I later used integer encoding with `pandas` and `numpy` because KNN distance calculation and DT splitting both repeatedly compare feature values. Encoding the values made the model internals cleaner and easier to test.

---

## 4. Results and Discussion

### 4.1 Results

MyKNN, MyKNN+, MyDT, and MyDT+ were evaluated using stratified 10-fold cross validation. For precision, recall, and F1-measure, the positive label is `died`.

> 待补充：这里需要加入 Weka 的 ZeroR、1R、IBk、NB、MLP、SMO、J48 unpruned、J48 pruned、Bagging、AdaBoostM1 和 Random Forest 的 10-fold cross validation 结果。

### Predictive performance table

| Classifier                  | Source             | Accuracy | Precision |   Recall |       F1 | Notes                                             |
| --------------------------- | ------------------ | -------: | --------: | -------: | -------: | ------------------------------------------------- |
| ZeroR                       | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| 1R                          | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| KNN / IBk                   | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| Naive Bayes                 | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| MLP                         | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| SVM / SMO                   | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| MyKNN                       | Own implementation | 0.688360 |  0.540952 | 0.322222 | 0.391431 | `k=5`, uniform majority voting                    |
| MyKNN+                      | Own implementation | 0.637566 |  0.441310 | 0.377778 | 0.401286 | `k=5`, feature weights + distance-weighted voting |
| DT unpruned / J48           | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| DT pruned / J48             | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |
| MyDT                        | Own implementation | 0.641005 |  0.467734 | 0.500000 | 0.472208 | information gain, no pruning                      |
| MyDT+                       | Own implementation | 0.608333 |  0.435855 | 0.466667 | 0.442128 | pre-pruning                                       |
| Bagging / J48               | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | base classifier should be J48                     |
| Boosting / AdaBoostM1 + J48 | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | base classifier should be J48                     |
| Random Forest               | Weka               |      待补充 |       待补充 |      待补充 |      待补充 | 待补充 Weka 结果                                       |

The table is transposed to make the report easier to read in Markdown and PDF format.

---

### 4.2 Other performance measures

Accuracy shows the overall proportion of correct predictions. However, it does not show which class is being predicted better. Therefore, precision, recall, and F1-measure are also used.

In this report:

* **Precision** means: among the samples predicted as `died`, how many are actually `died`.
* **Recall** means: among all real `died` samples, how many are found by the classifier.
* **F1-measure** combines precision and recall.
* **Runtime** shows the training and prediction cost.

### Runtime table

| Classifier | Train Time (s) | Predict Time (s) | Total Time (s) |
| ---------- | -------------: | ---------------: | -------------: |
| MyKNN      |       0.000009 |         0.001976 |       0.001985 |
| MyKNN+     |       0.001039 |         0.001822 |       0.002860 |
| MyDT       |       0.031820 |         0.000039 |       0.031859 |
| MyDT+      |       0.018269 |         0.000026 |       0.018295 |

### Decision tree complexity table

| Classifier | Tree Depth | Node Count | Leaf Count |
| ---------- | ---------: | ---------: | ---------: |
| MyDT       |          9 |        236 |        149 |
| MyDT+      |          5 |        119 |         81 |

---

### 4.3 MyKNN vs MyKNN+

MyKNN has higher accuracy than MyKNN+. MyKNN has an accuracy of 0.688360, while MyKNN+ has an accuracy of 0.637566. This is a decrease of about 7.4%. MyKNN also has higher precision. Its precision is 0.540952, while MyKNN+ has precision 0.441310.

However, MyKNN+ has better recall. The recall increases from 0.322222 to 0.377778, which is about 17.2% higher. The F1-measure also increases from 0.391431 to 0.401286, which is about 2.5% higher.

This means that MyKNN+ is not better in every measure. It loses some overall accuracy and precision, but it finds more real `died` cases. This is mostly consistent with my expectation. The feature weighting and distance-weighted voting changed the prediction behaviour. It did not make the classifier more accurate overall, but it improved recall and F1 for the positive class.

The runtime of MyKNN+ is also higher. Total time increases from 0.001985 seconds to 0.002860 seconds, which is about 44.1% higher. This is because MyKNN+ needs extra work for feature weights and weighted voting. However, the absolute runtime is still very small on this dataset.

Overall, MyKNN is better if the main goal is accuracy. MyKNN+ is more useful if the goal is to find more `died` cases and improve recall.

---

### 4.4 MyDT vs MyDT+

MyDT has higher predictive performance than MyDT+. MyDT has an accuracy of 0.641005, while MyDT+ has an accuracy of 0.608333. This is a decrease of about 5.1%. The F1-measure also decreases from 0.472208 to 0.442128, which is about 6.4% lower.

This means that pre-pruning did not improve accuracy or F1 on this dataset. One possible reason is that MyDT+ stopped some useful splits too early. Because of this, the tree became smaller, but it also lost some useful rules.

However, MyDT+ strongly reduced the tree complexity. MyDT has depth 9, 236 nodes, and 149 leaves. MyDT+ has depth 5, 119 nodes, and 81 leaves. This means the depth is reduced by about 44.4%, the node count is reduced by about 49.6%, and the leaf count is reduced by about 45.6%.

The runtime also improved. MyDT total time is 0.031859 seconds, while MyDT+ total time is 0.018295 seconds. This is about 42.6% lower.

This result is mostly consistent with my expectation. MyDT+ does not improve predictive performance, but it makes the tree smaller and faster. Therefore, MyDT+ is more suitable when the model needs to be simpler, faster, and easier to inspect. MyDT is better if the main goal is accuracy and F1 on the current benchmark.

---

### 4.5 Comparison with Weka classifiers

> 待补充：加入 Weka 结果后完成这一节。
> 需要比较 MyKNN / MyKNN+ 和 Weka IBk，也需要比较 MyDT / MyDT+ 和 Weka J48。
> 可以说明 Weka implementations usually have more mature default settings, while MyKNN and MyDT are closer to the required assignment algorithms.

---

### 4.6 Weka DT pruning comparison

> 待补充：加入 Weka J48 unpruned 和 J48 pruned 的结果后完成这一节。
> 需要说明 pruning 对 accuracy、precision、recall 和 F1 的影响。
> 如果 pruned J48 更好，可以说明 pruning reduced overfitting.
> 如果 unpruned J48 更好，可以说明 pruning may have removed useful rules for this dataset.

---

### 4.7 Weka tree-based classifiers comparison

> 待补充：加入 Weka DT-pruned、Bagging、Boosting 和 Random Forest 的结果后完成这一节。
> 需要比较 single tree 和 ensemble tree methods。
> 需要注意 Bagging 和 Boosting 必须使用 J48 decision trees, not the default classifiers.

---

## 5. Conclusion

From the implemented classifiers, MyKNN has the highest accuracy. Its accuracy is 0.688360. MyKNN+ does not improve accuracy, but it improves recall and F1 for the positive class `died`. This shows that feature weighting and distance-weighted voting changed the prediction behaviour. It made the classifier find more `died` cases, but it also reduced precision and overall accuracy.

For the decision tree classifiers, MyDT has better accuracy and F1 than MyDT+. However, MyDT+ has a much smaller tree and lower runtime. This shows that pre-pruning worked for reducing complexity, but it also removed some useful splits.

Overall, the result shows that classifiers should not be compared using only one measure. MyKNN is stronger for accuracy. MyKNN+ is better for recall on `died`. MyDT+ is better for smaller tree size and runtime. Therefore, the best classifier depends on what the task needs.

Future work can include:

* testing different `k` values, such as `k=3`, `k=7`, and `k=9`
* tuning the feature weighting method in MyKNN+
* tuning `max_depth`, `min_samples_split`, and `min_gain` in MyDT+
* adding Weka results and comparing all classifiers again
* analysing both `died` and `survived` classes in more detail

> 待补充：加入 Weka 结果后更新 conclusion，特别是 Weka classifiers 是否明显优于自实现 classifiers。

---

## 6. Reflection

### Reflection — Student 1 (`530027564`)

> 待补充：Student 1 should add their own reflection.

### Reflection — Student 2 (`530313995`)

The most important thing I learned from this assignment is that different classifiers can share a similar implementation structure, even when their model logic is different. While implementing KNN, KNN+, DT, and DT+, I found that data loading, encoding, cross-validation, metric calculation, and report output could be reused. The main differences were inside the classifiers. KNN mainly changes the distance and voting logic. DT mainly changes how attributes are selected and when the tree stops splitting. This helped me understand that clear interfaces make different algorithms easier to compare under the same testing process.

Another thing I learned is that implementation choices can affect both performance and reliability. I first considered a simpler `csv + list[str]` approach, but later used `pandas`, `numpy`, and integer encoding because KNN and DT repeatedly compare feature values and split data. Encoded integer arrays made these operations cleaner. However, this also introduced a new issue: the testing data must reuse the same encoding as the training data, and unseen testing values need a fallback. This made me think more about the trade-off between speed, code clarity, and robustness. I also found Python type annotations useful because they helped Pylance detect mistakes earlier when passing datasets, predictions, and metric results between modules.

---

## 7. Acknowledgement of AI Use

### AI Acknowledgement — Student 1 (`530027564`)

> 待补充：Student 1 should add their own AI acknowledgement statement.

### AI Acknowledgement — Student 2 (`530313995`)

> 待补充：这里后续加入最终 AI acknowledgement。
> 需要说明使用了什么 AI 工具、如何使用、是否用于报告结构整理、语言修改、代码解释或 debugging。
> 后续可以在这里补充 ChatGPT conversation link。

---

# Appendices

## Appendix A. KNN+ Code

> 待补充：这里粘贴 MyKNN+ 的核心代码。
> 建议只放核心代码，不要贴整个项目。可以包括：
>
> * `InformationGainFeatureWeightsStrategy`
> * `DistanceWeightedVoteStrategy`
> * `KNNPlusClassifier`
> * 必要 comments，说明 feature weights 和 weighted voting 的作用

```python
# 待补充：Paste core MyKNN+ implementation here.
```

---

## Appendix B. DT+ Code

> 待补充：这里粘贴 MyDT+ 的核心代码。
> 建议只放核心代码，不要贴整个项目。可以包括：
>
> * `PrePruningStoppingPolicy`
> * `DecisionTreePlusClassifier`
> * 和 stopping rules 有关的 comments

```python
# 待补充：Paste core MyDT+ implementation here.
```

---

## Appendix C. MyDT Diagram

> 待补充：粘贴以下文件的完整 text-based diagram：
>
> `outputs/experiment_output/artifacts/MyDT_tree.txt`

```text
# 待补充：Paste MyDT tree diagram here.
```

---

## Appendix D. MyDT+ Diagram

> 待补充：粘贴以下文件的完整 text-based diagram：
>
> `outputs/experiment_output/artifacts/MyDT+_tree.txt`

```text
# 待补充：Paste MyDT+ tree diagram here.
```
