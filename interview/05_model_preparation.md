# StockSense — Modeling Preparation

## 1. Stage objective

The objective of this stage was to convert the featured stock files into model-ready inputs for two model categories:

- Traditional machine-learning models: Logistic Regression and Random Forest.
- Deep-learning time-series model: BiLSTM.

This stage prepared the data but did not train or evaluate any models.

## 2. Input data

The input files were the 20 featured Parquet files stored in:

```text
data/processed/featured_stocks/
```

Each file contained:

- Original cleaned stock columns
- 17 engineered features
- The binary `target` column

## 3. Model features and target

The model input features were:

```text
return_1d
sma_10
sma_20
sma_50
ema_20
rsi_14
macd
macd_signal
macd_histogram
volatility_10
volatility_20
price_range
close_to_sma_20
close_to_sma_50
volume_change
volume_sma_20
volume_ratio
```

These 17 numerical columns were selected as `X`.

The target column was selected as `y`:

```text
target = 1 if next-day adjusted close increased
target = 0 otherwise
```

The following columns were not used directly as model features:

- `date`: dates are ordered for time-series splitting but are not used as a raw numeric input.
- `symbol`: stock files are processed separately, so a stock identifier is not required as an input feature.
- `target`: this is the value being predicted and must not be included in `X`.
- `dividends` and `stock_splits`: their effects are already reflected through adjusted close and the engineered features.

## 4. Chronological splitting

Each stock was split without shuffling:

```text
First 70%  → training data
Next 15%   → validation data
Last 15%   → test data
```

The reason for chronological splitting is that the project predicts future market movement. A random split could place future observations in the training set and earlier observations in the test set, producing an unrealistic evaluation.

The training set is used to learn model parameters. The validation set is used for model selection and tuning. The test set is kept for final evaluation only.

## 5. Feature scaling

The features have very different numerical ranges. For example:

- RSI is approximately between 0 and 100.
- Returns are small decimal values.
- Volume can be very large.
- Moving averages are on the stock-price scale.

We used `StandardScaler`:

```text
scaled value = (value - training mean) / training standard deviation
```

The scaler was fitted only on `X_train`:

```text
Fit scaler on X_train
Transform X_train
Transform X_validation
Transform X_test
```

The same training-fitted scaler is used for validation and test data. This prevents information from later periods from influencing the training transformation.

Scaling is especially useful for Logistic Regression and BiLSTM. Random Forest generally does not require scaling, but the prepared scaled representation provides a consistent feature format and is required for sequence-based neural-network input.

## 6. Traditional ML inputs

For Logistic Regression and Random Forest, each row represents one trading day.

The input shape is:

```text
number of rows × 17 features
```

The target shape is:

```text
number of rows
```

The models use the features available up to a particular trading day to predict the target for the next trading day.

## 7. BiLSTM sequence inputs

The BiLSTM uses a 30-trading-day window instead of one row.

The sequence construction is:

```text
Days 1–30 → predict Day 31
Days 2–31 → predict Day 32
Days 3–32 → predict Day 33
```

One sequence has the shape:

```text
30 trading days × 17 features
```

The complete BiLSTM input has the shape:

```text
number of sequences × 30 × 17
```

Sequences were created separately for each stock. This prevents the history of one stock from being joined with the history of another stock.

## 8. Reusable implementation

The implementation is in:

```text
src/model_preparation.py
```

The main functions are:

```text
select_features_and_target()
split_data_by_time()
fit_feature_scaler()
transform_features()
create_lstm_sequences()
prepare_stock_for_modeling()
process_all_model_data()
```

`prepare_stock_for_modeling()` prepares one stock completely. `process_all_model_data()` applies the same process to all 20 stocks and saves the results.

## 9. Saved outputs

The modeling-ready data is stored under:

```text
data/processed/modeling/STOCK_NAME/
```

Each stock has:

- Scaled tabular train, validation, and test Parquet files.
- BiLSTM feature sequence `.npy` files.
- BiLSTM target sequence `.npy` files.
- A `scaler.joblib` file fitted on that stock's training data.

## 10. Actual results

The pipeline processed all 20 stocks successfully.

```text
Training sequences:       94,663
Validation sequences:     19,804
Test sequences:           19,835
Stocks processed:              20
Sequence length:               30
Features per timestep:         17
```

No random shuffling was used during the split.

## 11. Important design decisions and trade-offs

### Why use a chronological split?

It matches the real prediction scenario. The model trains on the past and is evaluated on later unseen periods.

Trade-off: chronological splits can produce less balanced class distributions than random splits, but they provide a more realistic estimate for time-series prediction.

### Why fit the scaler only on training data?

If the scaler were fitted on all data, the mean and standard deviation of future validation or test periods would influence the training representation. That is a form of data leakage.

Trade-off: the validation and test values may have distributions different from training data, but that difference is part of realistic generalization.

### Why process each stock separately?

Each stock has its own historical sequence and scale. Separate processing prevents stock boundaries from being mixed in sequence windows.

Trade-off: separate scalers and datasets require more files and management, but they make the time-series logic safer and easier to explain.

### Why use 30 days for the BiLSTM window?

Thirty trading days is approximately one and a half market months. It gives the model enough recent history to observe short-term trends and momentum without making the sequence unnecessarily long.

Trade-off: a shorter window may miss broader patterns; a longer window increases memory, training time, and the risk of learning outdated information.

### Why not use one global scaler for all stocks?

Different stocks have very different price and volume distributions. A per-stock training-fitted scaler prevents one stock's scale from dominating another stock's representation.

Trade-off: per-stock scalers make deployment more complex because the correct scaler must be loaded for the selected stock.

### Why do Random Forest and Logistic Regression receive tabular data?

These models are designed to learn relationships from rows of features. The BiLSTM is designed to learn relationships across ordered sequences, so it receives 30-day three-dimensional inputs.

### Why not apply SMOTE to the BiLSTM sequences?

Ordinary SMOTE creates synthetic samples by interpolating feature vectors. Directly applying it to sequential windows can create unrealistic temporal patterns. We will first inspect class imbalance and prefer class weights for the sequence model.

## 12. Data-leakage checks

The following safeguards were used:

- No random shuffling during time splitting.
- Scaler fitted only on training features.
- Test data kept separate until final evaluation.
- Target excluded from the feature list.
- Sequences created separately per stock.
- The next-day price is used only for the target, not as an input feature.

## 13. Modeling-preparation interview questions and answers

### What is the purpose of this stage?

This stage converts featured data into valid inputs for traditional ML and BiLSTM models. It handles feature selection, chronological splitting, scaling, and time-window sequence creation.

### What is X and what is y?

`X` contains the 17 engineered model features. `y` contains the binary next-day direction target.

### Why did you not randomly split the data?

Random splitting could allow future market observations into the training data. A chronological split better represents how the model will be used in practice.

### Why is the test set kept untouched?

The test set is used to estimate final performance on unseen future-like data. Using it during tuning would make the final result optimistic.

### What is data leakage in scaling?

Data leakage in scaling occurs when the scaler learns statistics from validation or test data. We avoid it by fitting the scaler only on the training set.

### Why do you scale the features?

The features have different ranges. Scaling prevents large-valued features from dominating distance- or gradient-based learning and is important for Logistic Regression and BiLSTM models.

### Does Random Forest require scaling?

Usually, no. Tree splits are based on feature thresholds and are generally not affected by scale. Logistic Regression and neural networks are more sensitive to feature scale.

### What is the shape of one BiLSTM input?

One input contains 30 trading days and 17 features, so its shape is `(30, 17)`. A batch of inputs has the shape `(number_of_sequences, 30, 17)`.

### Why create sequences separately for each stock?

To ensure that a sequence contains continuous history from only one stock. Mixing stocks would make the temporal relationships meaningless.

### What does one sequence target represent?

It represents the next-day direction after the 30-day historical window.

### Why use both tabular and sequence inputs?

Tabular models provide simple, interpretable baselines. The BiLSTM can learn patterns across consecutive days. Comparing them shows whether sequence modeling adds value.

### What would happen if the sequence length were increased?

The model would receive more historical context, but training would require more memory and time. It could also include older information that is less relevant to the next-day movement.

### How did you handle class imbalance?

At this stage, we measured the target distribution for each split. The final handling strategy will be selected during model training, with class weights preferred if imbalance is significant.

### What files are saved for later training?

For each stock, we save scaled tabular splits, BiLSTM sequence arrays, target arrays, and the training-fitted scaler.

## 14. Stage conclusion

The modeling-preparation stage is complete. The project now has chronological, scaled tabular data for traditional models and 30-day sequence data for the BiLSTM model. The next stage is baseline model training with Logistic Regression and Random Forest, followed by BiLSTM training and comparison.
