# StockSense — Model Training and Evaluation

## 1. Stage objective

The objective of this stage was to train and compare three binary-classification models for next-day stock-price direction:

1. Logistic Regression baseline
2. Random Forest
3. BiLSTM

The models were trained using the prepared data from `data/processed/modeling/`.

## 2. Training strategy

The project uses global models trained on the combined prepared data from all 20 stocks. The stocks were processed separately before preparation, so their sequences and scalers did not cross stock boundaries.

The training flow was:

```text
Prepared model data
→ Load training split
→ Train model
→ Use validation split for comparison
→ Select the best model based on appropriate metrics
→ Evaluate once on untouched test data
```

The test split was not used during model selection.

## 3. Models

### Logistic Regression

Logistic Regression was used as the baseline because it is simple, fast, and interpretable. It provides a reference point for judging whether more complex models add value.

Configuration:

```text
max_iter = 1000
class_weight = balanced
random_state = 42
```

### Random Forest

Random Forest was used as the nonlinear tabular model. It can learn interactions and nonlinear relationships among technical features.

Configuration:

```text
n_estimators = 200
max_depth = 12
min_samples_leaf = 2
class_weight = balanced
random_state = 42
```

### BiLSTM

The BiLSTM was trained on 30-day sequences with 17 features per day.

Input shape:

```text
number of sequences × 30 × 17
```

Architecture:

```text
Input
→ Bidirectional LSTM with 64 units
→ Dropout 0.2
→ Dense layer with 32 ReLU units
→ Dropout 0.2
→ Dense sigmoid output
```

Training configuration:

```text
Optimizer: Adam
Loss: binary cross-entropy
Batch size: 512
Initial experiment: 5 epochs
Class weights: calculated from training labels
Early stopping: monitored validation AUC
```

## 4. Evaluation metrics

- Accuracy: fraction of predictions that were correct.
- Precision: among predicted upward movements, fraction that were actually upward.
- Recall: among actual upward movements, fraction identified by the model.
- F1-score: harmonic mean of precision and recall.
- ROC-AUC: ability to rank upward examples above downward examples across probability thresholds.
- Confusion matrix: counts of true and false predictions for both classes.

Accuracy was not used alone because the target classes may not be perfectly balanced.

## 5. Validation results

The validation split was used for model comparison.

```text
Logistic Regression:
Accuracy:  0.5023
Precision: 0.5223
Recall:    0.4329
F1-score:  0.4734
ROC-AUC:   0.5049

Random Forest:
Accuracy:  0.5004
Precision: 0.5171
Recall:    0.5028
F1-score:  0.5099
ROC-AUC:   0.4975

BiLSTM:
Accuracy:  0.4942
Precision: 0.5142
Recall:    0.3877
F1-score:  0.4421
ROC-AUC:   0.5011
```

The validation results were close to random performance. Random Forest had the best validation F1-score, while Logistic Regression had the best validation ROC-AUC.

## 6. Untouched test results

After model comparison, the models were evaluated once on the untouched test split.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4917 | 0.4965 | 0.3051 | 0.3780 | 0.5021 |
| Random Forest | 0.5065 | 0.5097 | 0.6552 | 0.5734 | 0.5070 |
| BiLSTM | 0.5008 | 0.5110 | 0.3090 | 0.3851 | 0.5041 |

The test results were saved to:

```text
reports/model_test_metrics.csv
```

## 7. Interpretation

Random Forest produced the strongest test F1-score and recall. However, its ROC-AUC was only 0.5070, which is close to 0.5. Therefore, it should not be described as a highly accurate or reliable trading predictor.

The results show that the current technical-indicator features provide limited predictive signal for next-day movement under this setup. The project demonstrates the complete modeling workflow, but the results do not support claims of guaranteed profitability.

## 8. Important training decisions and trade-offs

### Why start with Logistic Regression?

It provides a simple baseline. Without a baseline, it is difficult to determine whether a more complex model provides meaningful improvement.

### Why use Random Forest?

It can capture nonlinear relationships among indicators and does not require a linear relationship between inputs and the target.

Trade-off: it is less interpretable than Logistic Regression and can overfit if the trees are too deep.

### Why use BiLSTM?

BiLSTM can learn patterns across consecutive trading days rather than treating each day as an independent row.

Trade-off: it requires more computation, is harder to interpret, and did not outperform the simpler models in this experiment.

### Why use class weights?

Class weights make errors on underrepresented classes more influential during training without creating synthetic financial sequences.

### Why not use the test set for tuning?

Using the test set repeatedly would make the final performance estimate optimistic. It was reserved for the final one-time evaluation.

## 9. Model-training interview questions and answers

### Which models did you train?

I trained Logistic Regression as a baseline, Random Forest as a nonlinear tabular model, and a BiLSTM using 30-day feature sequences.

### Why did you need a baseline model?

The baseline gives a simple reference point. A complex model is useful only if it improves over a reasonable simpler model.

### Why did you use three different models?

The traditional models learn relationships within one day's features, while the BiLSTM learns patterns across multiple consecutive days. Comparing them tests whether sequence modeling adds value.

### Why did you use class weights?

Class weights help the models account for unequal class frequencies without duplicating or synthetically modifying time-series samples.

### What loss function did the BiLSTM use?

It used binary cross-entropy because the target has two classes and the output is a probability between 0 and 1.

### What optimizer did you use?

The BiLSTM used Adam because it adapts the learning rate for parameters and is a common effective optimizer for neural networks.

### How did you prevent BiLSTM overfitting?

We used dropout and early stopping based on validation AUC. The model restored the best validation weights.

### Why was the test data not used during training?

The test data is intended to represent unseen future-like observations. Using it during tuning would contaminate the final evaluation.

### Which model performed best?

Random Forest achieved the best test F1-score and recall. However, all ROC-AUC values were close to 0.5, so the result should be interpreted cautiously.

### Does the result prove that the model can make profitable trades?

No. Classification metrics do not automatically translate into profitable trading. Transaction costs, slippage, position sizing, market impact, and unexpected events would need to be evaluated through a separate backtest.

### Why might the models perform close to random?

Next-day market movement is noisy and influenced by information not included in OHLCV data, such as news, fundamentals, macroeconomic changes, and investor sentiment. Technical indicators alone may not contain enough predictive information.

### What would you improve next?

I would perform per-stock error analysis, add a proper walk-forward evaluation, test feature and target definitions, add relevant fundamental or sentiment data, and evaluate signals through a transaction-cost-aware backtest.

## 10. Stage conclusion

The first model-training stage is complete. Three model families were trained or evaluated, their validation and test metrics were recorded, and the models were saved. The next stage is model analysis and backtesting before building the user-facing prediction dashboard.
