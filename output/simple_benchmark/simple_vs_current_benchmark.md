# Simple vs Current Benchmark

Each value is the mean of 1 run(s). Training data is scaled from `data/heart.csv`; testing uses the original `heart.csv` feature columns.

| Algorithm | Training Size | Results Match | Current Train+Predict (s) | Current End-to-End (s) | Simple Train+Predict (s) | Simple End-to-End (s) | Simple/Current End-to-End |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| KNN | 273 | yes | 0.006813 | 0.012575 | 0.033974 | 0.034558 | 2.75x |
| DT | 273 | yes | 0.020148 | 0.025014 | 0.002801 | 0.003508 | 0.14x |
| KNN | 2730 | yes | 0.037489 | 0.044460 | 0.361071 | 0.364597 | 8.20x |
| DT | 2730 | yes | 0.024221 | 0.031755 | 0.018734 | 0.022160 | 0.70x |
| KNN | 27300 | yes | 0.544159 | 0.569667 | 3.866040 | 3.903163 | 6.85x |
| DT | 27300 | yes | 0.063960 | 0.089144 | 0.244384 | 0.286634 | 3.22x |

## Conclusion

The simple implementations produce identical predictions to the current KNN and DT implementations for every tested size.
The current implementations are expected to scale better overall because the hot loops use encoded integer arrays and numpy operations, while the simple versions repeatedly compare raw CSV strings in Python lists.