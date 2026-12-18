# StockSense — Model Analysis and Backtesting

## 1. Stage objective

This stage examined whether the trained models performed consistently across individual stocks and whether the Random Forest predictions produced useful results in a simple test-period strategy.

The analysis included:

- Per-stock test metrics.
- Random Forest feature importance.
- A simple long-only backtest.
- Comparison with buy-and-hold.

The analysis notebook is:

```text
notebooks/07_model_analysis.ipynb
```

The reusable code is:

```text
src/model_analysis.py
```

## 2. Per-stock evaluation

The Random Forest was evaluated separately on each stock's untouched test split.

The report is saved at:

```text
reports/random_forest_per_stock_metrics.csv
```

The per-stock analysis is important because an overall metric can hide large differences between companies. A model may perform reasonably on one stock and poorly on another.

## 3. Feature importance

Random Forest feature importance was calculated and saved to:

```text
reports/random_forest_feature_importance.csv
```

The highest-ranked features in this experiment were:

```text
price_range
volume_ratio
return_1d
volume_change
close_to_sma_20
close_to_sma_50
macd_histogram
rsi_14
volatility_10
volume_sma_20
```

Feature importance indicates how much the fitted Random Forest used a feature for its tree splits. It does not prove that the feature causes price movement or that the relationship will remain stable in the future.

## 4. Backtest design

The backtest uses the Random Forest predictions on the untouched test period.

Strategy rule:

```text
If predicted probability of upward movement >= 0.5:
    hold the stock for the next trading day
Otherwise:
    remain in cash
```

Daily strategy return:

```text
signal × next-day return - transaction cost when the signal changes
```

The transaction-cost assumption was:

```text
0.1% per signal change
```

The strategy was compared with a buy-and-hold return over the same test period.

This is a basic educational backtest, not a production trading simulator. It does not fully model slippage, taxes, liquidity, order execution, or position sizing.

## 5. Backtest results

The report is saved at:

```text
reports/random_forest_backtest.csv
```

Across the 20 stocks:

```text
Mean strategy return:       approximately 7.96%
Mean buy-and-hold return:    approximately 57.34%
Stocks beating buy-and-hold: 1 of 20
```

The result shows that the simple prediction strategy did not outperform buy-and-hold in this experiment. This is an important result: classification metrics alone do not guarantee useful or profitable trading decisions.

## 6. Design decisions and trade-offs

### Why analyze each stock separately?

Different companies have different volatility, liquidity, sectors, and market behavior. Per-stock metrics reveal whether performance is consistent or concentrated in a few stocks.

### Why use Random Forest feature importance?

Random Forest provides a straightforward first interpretation of which features influenced its decisions.

Trade-off: impurity-based feature importance can be biased toward certain feature types and correlated features. Permutation importance or SHAP analysis could provide a deeper analysis later.

### Why compare against buy-and-hold?

Buy-and-hold is a simple baseline. A strategy should be judged against a realistic benchmark, not only by accuracy or F1-score.

### Why include transaction costs?

Frequent signal changes create trading costs. Ignoring costs can make a strategy look better than it would be in practice.

### Why use a 0.5 probability threshold?

It is the standard classification threshold and gives a clear baseline. A later experiment could tune the threshold using validation data, but it must not be tuned on the test set.

## 7. Limitations

- The backtest is simplified.
- It is long-only and does not model short selling.
- It uses one fixed probability threshold.
- It does not include full transaction-cost, tax, spread, and slippage modeling.
- The data contains technical features but not news, fundamentals, or sentiment.
- Historical backtest results do not guarantee future performance.
- The mean return across stocks can hide variation and should not be interpreted as a portfolio return.

## 8. Model-analysis interview questions and answers

### Why did you evaluate each stock separately?

An overall score can hide stock-level differences. Per-stock evaluation shows whether the model generalizes consistently across the selected companies.

### What is feature importance?

Feature importance describes how much a fitted model relied on each feature when making predictions. It is an interpretation aid, not proof of causality.

### Which feature was most important?

In this Random Forest experiment, `price_range` had the highest impurity-based importance, followed by volume and return-related features. The exact ranking is stored in the report.

### Does feature importance mean the feature predicts the market by itself?

No. Importance is model- and dataset-specific. Correlated features can share or distort importance, and importance can change on new data.

### How did you design the backtest?

For each test-period day, I used the Random Forest's upward probability. If it was at least 0.5, the strategy held the stock for the next day. I deducted a transaction cost when the signal changed and compared the result with buy-and-hold.

### Why did you compare with buy-and-hold?

Buy-and-hold provides a simple benchmark. A prediction strategy is not useful merely because it produces positive returns; it should be compared with a reasonable passive alternative.

### Did the strategy outperform buy-and-hold?

No. It beat buy-and-hold for only 1 of 20 stocks in this simple test. The average strategy return was also below the average buy-and-hold return.

### Does this mean the model is useless?

It means the current feature and strategy design did not demonstrate a strong advantage in this test. The result is valuable because it exposes the difference between classification performance and practical trading performance.

### What would you improve in the backtest?

I would add realistic spread and slippage, position sizing, portfolio-level evaluation, walk-forward testing, threshold selection using validation data, and risk metrics such as maximum drawdown and Sharpe ratio.

### What is the most important limitation?

The model uses only historical market-derived features and cannot observe news, fundamentals, macroeconomic changes, or unexpected events. Therefore, it should be treated as an educational analytical system, not financial advice.

## 9. Stage conclusion

Model analysis and basic backtesting are complete. The reports show that the current models have weak predictive signal and that the simple Random Forest strategy did not outperform buy-and-hold. The next stage is packaging the selected model and creating the user-facing prediction dashboard with transparent limitations.
