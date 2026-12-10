
# StockSense — Project Problem and Objective

## 1. Project name

StockSense — Indian Stock-Movement Prediction Platform

## 2. Problem statement

Investors and analysts need tools that can summarize historical market behavior and identify possible short-term price-direction patterns. Manually analyzing multiple stocks and technical indicators is time-consuming.

StockSense uses historical daily stock data and derived technical indicators to estimate whether a selected stock's price is likely to move upward or downward on the next trading day.

## 3. Project objective

The objective is to build an end-to-end machine-learning platform that:

- Loads historical daily data for selected Indian stocks.
- Calculates technical indicators.
- Predicts next-day price direction.
- Compares multiple machine-learning models.
- Evaluates predictions using time-aware validation.
- Displays results through an interactive dashboard.

## 4. Input

The system receives:

- Stock symbol
- Historical daily OHLCV data
- Derived technical indicators
- A 30-trading-day historical window for the BiLSTM model

## 5. Output

The system produces:

- Predicted direction:
  - Up
  - Down or unchanged
- Probability of upward movement
- Model evaluation results
- Basic backtesting results
- Charts of prices and technical indicators

## 6. Problem type

This is primarily a binary classification problem.

The target is:

- `1`: next-day adjusted closing price increases
- `0`: next-day adjusted closing price decreases or stays unchanged

## 7. Intended users

- Data-science learners
- Investors researching historical patterns
- Analysts comparing model predictions
- Developers learning financial machine learning

## 8. What the project does not claim

StockSense does not:

- Guarantee profitable trades.
- Predict exact future prices.
- Replace financial advice.
- Know future news or market events.
- Prove that historical patterns will continue.

## 9. Final project outcome

The final outcome will be a Streamlit dashboard backed by trained machine-learning models that allows users to select a stock, inspect its historical indicators, and view an estimated next-day price direction.

## 10.  final answer

StockSense is an end-to-end binary-classification platform that uses historical daily market data and technical indicators to estimate whether a selected Indian stock’s adjusted closing price will rise or fall on the next trading day. It compares traditional machine-learning models with a BiLSTM model and presents the predictions and evaluation results through an interactive dashboard. It is an analytical prediction system, not a guaranteed trading or investment system.
