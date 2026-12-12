# StockSense — Technical Feature Engineering

## 1. Stage objective

The objective of this stage was to convert cleaned daily OHLCV data into informative numerical features that machine-learning models can use to estimate the next trading day's price direction.

The raw dataset mainly contains individual daily observations such as open, high, low, close, adjusted close, and volume. These raw values do not directly describe trend, momentum, volatility, or trading activity. We therefore created additional columns from current and historical observations.

The feature-engineering pipeline is implemented in:

```text
src/feature_engineering.py
```

The notebook used to inspect the work is:

```text
notebooks/03_feature_engineering.ipynb
```

## 2. Input and output

### Input

The input is one cleaned stock file from:

```text
data/processed/cleaned_stocks/
```

Each row represents one stock on one trading day.

### Output

The output is one featured file per stock:

```text
data/processed/featured_stocks/
```

Each featured file contains:

- The original 10 cleaned columns
- 17 engineered feature columns
- One binary target column

Total columns per featured file: **28**.

## 3. Price column used for calculations

`adj_close` was used for return, moving-average, momentum, and volatility calculations.

Adjusted close is preferred because it accounts for corporate actions such as dividends and stock splits. Using unadjusted close could create artificial jumps in the historical series.

The original OHLCV columns were retained for reference and future visualization.

## 4. Feature groups

### 4.1 One-day return

Column:

```text
return_1d
```

Formula:

```text
today adjusted close / previous adjusted close - 1
```

It measures the percentage change from the previous trading day.

Example:

```text
Previous price = 100
Current price  = 102
Return         = 102 / 100 - 1 = 0.02 = 2%
```

The first row has no previous trading day, so its return is missing and is removed later.

### 4.2 Moving averages

Columns:

```text
sma_10
sma_20
sma_50
ema_20
```

`SMA` means Simple Moving Average. It is the average adjusted closing price over a fixed number of previous trading days.

For example:

```text
sma_20 = average adjusted close over the previous 20 trading days
```

`EMA` means Exponential Moving Average. It gives more weight to recent observations and therefore reacts faster to recent changes than an SMA.

These features describe short-term, medium-term, and longer-term price trends.

### 4.3 RSI

Column:

```text
rsi_14
```

RSI means Relative Strength Index. It is a momentum indicator calculated from recent gains and losses, using a 14-trading-day window.

It generally ranges from 0 to 100:

- Higher RSI indicates stronger recent upward momentum.
- Lower RSI indicates stronger recent downward momentum.

RSI is used as a model input, not as a guaranteed buy or sell signal.

### 4.4 MACD

Columns:

```text
macd
macd_signal
macd_histogram
```

The calculations are:

```text
MACD = 12-day EMA - 26-day EMA
Signal line = 9-day EMA of MACD
Histogram = MACD - Signal line
```

MACD describes trend momentum and whether short-term momentum is strengthening or weakening relative to longer-term momentum.

### 4.5 Volatility

Columns:

```text
volatility_10
volatility_20
```

Volatility is calculated as the rolling standard deviation of one-day returns.

- `volatility_10` uses the previous 10 returns.
- `volatility_20` uses the previous 20 returns.

Higher volatility means larger recent price fluctuations. Lower volatility means the price has been relatively stable.

### 4.6 Price relationship features

Columns:

```text
price_range
close_to_sma_20
close_to_sma_50
```

`price_range` measures the intraday movement:

```text
(high - low) / adjusted close
```

The close-to-moving-average features are ratios:

```text
close_to_sma_20 = adjusted close / sma_20
close_to_sma_50 = adjusted close / sma_50
```

These ratios indicate whether the current adjusted close is above or below its recent average in relative terms.

### 4.7 Volume features

Columns:

```text
volume_change
volume_sma_20
volume_ratio
```

`volume_change` measures the percentage change in volume from the previous trading day.

`volume_sma_20` is the 20-day average trading volume.

`volume_ratio` is calculated as:

```text
today volume / 20-day average volume
```

A value greater than 1 means the current volume is higher than its recent average.

## 5. Target creation

The target is a binary classification label:

```text
target = 1 if next-day adjusted close > current adjusted close
target = 0 otherwise
```

Example:

| Current adjusted close | Next-day adjusted close | Target |
|---:|---:|---:|
| 100 | 102 | 1 |
| 102 | 101 | 0 |

The final row of every stock is removed because it has no next-day price available to create a target.

The project predicts direction, not the exact future price.

## 6. Feature-engineering order

The functions are applied in this order:

```text
calculate_returns()
        ↓
calculate_moving_averages()
        ↓
calculate_rsi()
        ↓
calculate_macd()
        ↓
calculate_volatility()
        ↓
calculate_price_features()
        ↓
calculate_volume_features()
        ↓
create_target()
        ↓
drop rows with incomplete engineered features
```

The longest warm-up feature is `sma_50`. Therefore, approximately the first 50 rows of each stock cannot be used after all features are created. The final row is also removed because it has no next-day target.

## 7. Data-leakage prevention

Every feature for a date is calculated only from that date and earlier dates.

Correct flow:

```text
Past and current information → predict next-day direction
```

We do not use:

- Tomorrow's closing price as an input feature.
- Future indicators.
- Future volume.
- Randomly mixed rows from different stocks.

The next-day price is used only to create the label, never as a model input.

## 8. Stock-level processing

Feature engineering is performed separately for each stock. This is important because rolling calculations must use the historical sequence of the same company.

For example, the last 20 observations used to calculate Reliance's moving average must all belong to Reliance. TCS data must not be included in that rolling window.

## 9. Feature warm-up and missing values

Rolling features naturally produce missing values at the beginning of a stock's history:

- `return_1d` needs a previous day.
- `sma_10` needs 10 observations.
- `sma_20` needs 20 observations.
- `sma_50` needs 50 observations.
- `volatility_20` needs 20 returns.
- `volume_sma_20` needs 20 observations.

Instead of filling these values artificially, rows with missing engineered features are removed after all features are calculated. This gives the model complete and reliable feature rows.

## 10. Feature-engineering results

The pipeline was run for all 20 stocks.

```text
Cleaned rows:       137,102
Featured rows:      136,102
Rows removed:         1,000
Featured files:          20
Columns per file:        28
```

For the tested Reliance file:

```text
Featured shape: (7592, 28)
Missing engineered values: 0
Target values: 0 and 1
```

## 11. Design decisions and trade-offs

### Why use technical indicators?

They convert raw price and volume history into signals describing trend, momentum, volatility, and market activity. This gives traditional ML models and the BiLSTM more structured information than raw prices alone.

### Why use several window lengths?

Short windows react quickly to recent movement, while longer windows describe broader trends. Using 10-, 20-, and 50-day windows gives the model multiple time horizons.

### Why use both SMA and EMA?

SMA is simple and stable. EMA responds faster to recent prices. Using both provides different representations of trend, but it also creates correlated features.

### Why not add every possible indicator?

Adding too many indicators can create redundant features, increase overfitting risk, and make the project harder to explain. We selected a balanced set covering trend, momentum, volatility, price range, and volume.

### Why calculate the target from adjusted close?

Adjusted close accounts for dividends and splits, making the direction label more consistent across corporate actions.

### Why remove warm-up rows instead of filling them?

The early indicator values do not have enough historical observations. Filling them would introduce artificial values. Removing a small number of early rows is more transparent.

### Why create one file per stock?

Separate files preserve stock identity and prevent rolling calculations from crossing stock boundaries. They also make debugging and per-stock evaluation easier.

### Why is scaling not done here?

Scaling will be done after the chronological training split. Fitting a scaler on all dates could allow information from validation or test periods to influence the training transformation.

## 12. Feature-engineering interview questions and answers

### What is feature engineering?

Feature engineering is the process of creating useful model-input columns from raw data. In this project, we created trend, momentum, volatility, price-range, and volume features from daily OHLCV data.

### What technical indicators did you use?

We used simple and exponential moving averages, RSI, MACD, rolling volatility, daily returns, price range, and volume-based features.

### Why did you use adjusted close?

Adjusted close accounts for dividends and stock splits. It provides a more consistent price series for calculating returns, indicators, and the target.

### What is RSI?

RSI is a momentum indicator based on recent gains and losses. It produces a value between 0 and 100 and describes the strength of recent price movement.

### What is MACD?

MACD is the difference between a short-term and long-term exponential moving average. We also calculate its signal line and histogram to describe momentum changes.

### What is the difference between SMA and EMA?

SMA gives equal weight to observations in its window. EMA gives more weight to recent observations and therefore reacts faster to recent changes.

### What does volatility measure?

Volatility measures how widely recent returns fluctuate. We used rolling standard deviations over 10-day and 20-day windows.

### What is the prediction target?

The target is binary. It is 1 when the next day's adjusted close is higher than today's adjusted close, and 0 otherwise.

### Why is the final row removed?

The final row has no next-day closing price, so its target cannot be calculated.

### How did you prevent data leakage?

All features use only current and historical observations. The next-day price is used only to create the target. We also process each stock separately and will fit scalers only on training data later.

### Why did feature rows decrease after engineering?

Rolling indicators need historical warm-up observations. The first rows do not have enough history for features such as SMA-50 and volatility-20, so those incomplete rows were removed.

### Could these features be highly correlated?

Yes. Moving averages and related ratios can be correlated. We will inspect feature correlations and model importance later. If redundancy harms the model, we can remove or reduce features.

### Do technical indicators guarantee accurate predictions?

No. They are historical summaries, not guaranteed signals. Markets are affected by news, fundamentals, macroeconomic conditions, and unexpected events that are not represented in these features.

### Why is this a classification problem rather than regression?

The project predicts whether the next-day price direction is up or not up. That produces two classes, 1 and 0, rather than a continuous price value.

## 13. Stage conclusion

The feature-engineering stage is complete after the notebook output is verified. The project now has one featured Parquet file per stock, with technical indicators and a next-day binary target. The next stage is modeling preparation: chronological splitting, feature selection, scaling, and creation of inputs for traditional ML and BiLSTM models.
