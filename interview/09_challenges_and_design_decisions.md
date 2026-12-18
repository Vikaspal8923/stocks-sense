# Challenges and Design Decisions

## Main challenges

### 1. Avoiding time-series leakage

Randomly shuffling stock rows could put future observations in the training set. We used chronological train, validation, and test splits. The scaler is fitted only on training data and then reused for validation, test, and inference.

### 2. Choosing the prediction target

The target is binary next-day direction:

```text
1 if next day's adjusted close > today's adjusted close
0 otherwise
```

This is easier to interpret than predicting an exact price, but it still does not mean the model can produce profitable trades.

### 3. Combining multiple stocks

We kept stock files separate and fitted one scaler per stock. This avoids mixing different price scales and distributions. The trade-off is more artifact management and less shared training data.

### 4. Model choice

Logistic Regression provides a simple baseline. Random Forest tests a nonlinear tabular approach. BiLSTM tests whether a sequence model can use the order of the last 30 trading days. This comparison is more informative than presenting only a complex neural network.

### 5. Feature choice

We use price returns, moving averages, RSI, MACD, volatility, and volume-derived features. These are available from OHLCV data and are explainable. Adding many indicators could increase overfitting without adding useful information.

### 6. Weak model performance

The held-out metrics are close to random. We treat this as a valid result rather than changing the test process until the numbers look better. Possible causes include weak predictive signal, market non-stationarity, simple target definition, and limited feature information.

## Important trade-offs

| Decision | Benefit | Cost |
|---|---|---|
| Chronological split | Realistic future evaluation | Fewer training examples than random split |
| Per-stock scaler | Preserves stock-specific scale | More saved artifacts |
| 30-day sequence | Captures a recent time window | Cannot use the first 30 rows of a split |
| Logistic/RF baselines | Interpretable comparison | Less sequence-aware |
| BiLSTM | Can learn temporal patterns | More compute and harder interpretation |
| Streamlit | Fast interactive demo | Not a full production API |
| Local Parquet artifacts | Reproducible offline demo | No live market updates |

## Interview questions

### Why not randomly split the data?

Because random splitting can allow information from later dates to influence training. A chronological split better represents the real task: learn from the past and predict the future.

### Why is the scaler fitted only on the training set?

Validation and test periods represent future information. Fitting on them would leak distribution information from the future into training.

### Why use baselines before BiLSTM?

A complex model is useful only if it improves on a simple reference. Baselines help measure whether the sequence model adds value.

### Why did you keep a weak result?

Because changing the evaluation process to obtain a better score would make the result unreliable. A near-random result is evidence that this feature/target/model setup needs improvement.

### What would you try next?

Walk-forward retraining, stronger feature analysis, calibrated thresholds, additional market context, and comparison with a no-change or buy-and-hold baseline. These would be tested on untouched future periods.
