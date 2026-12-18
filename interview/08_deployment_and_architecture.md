# Deployment and Architecture

## What we built

StockSense has a training pipeline and a small inference dashboard. The dashboard loads the saved BiLSTM model and the saved scaler for one stock, creates the latest 30-day sequence, and returns the probability that the next trading day will close higher.

This is a research/educational prediction demo, not a trading recommendation.

## End-to-end architecture

```text
Raw Parquet files
        |
        v
Cleaning  -> data/processed/cleaned
        |
        v
Technical features + target  -> data/processed/features
        |
        v
Chronological split + scaler + 30-day sequences
        |
        v
Model training  -> models/bilstm.keras
                   per-stock scaler.joblib
        |
        v
Streamlit dashboard / inference.py
        |
        v
Direction, probability, date, latest price
```

## Training flow

1. Load one stock's cleaned data.
2. Calculate returns, moving averages, RSI, MACD, volatility, and volume features.
3. Create the binary target: whether the next day's adjusted close is higher.
4. Split chronologically into train, validation, and test data.
5. Fit the scaler on training data only.
6. Create 30-day sequences for the BiLSTM.
7. Train and evaluate the model on unseen validation/test periods.
8. Save the model and preprocessing artifacts.

## Inference flow

At prediction time, the application:

1. Selects a stock.
2. Loads its feature file, scaler, and saved BiLSTM.
3. Takes the latest 30 rows of the 17 model features.
4. Applies the already-fitted scaler.
5. Reshapes the data to `(1, 30, 17)`.
6. Calls `model.predict()`.
7. Displays the probability and a direction using a 0.5 threshold.

The scaler is never fitted again during inference. Refitting it on new data would change the feature meaning and could create inconsistent predictions.

## Saved artifacts

- `models/bilstm.keras`: trained BiLSTM model.
- `data/processed/modeling/<SYMBOL>/scaler.joblib`: scaler fitted on that stock's training data.
- `data/processed/features/<SYMBOL>.parquet`: engineered features used by inference.
- `src/inference.py`: reusable prediction logic.
- `app.py`: Streamlit user interface.

## Deployment choice

We used Streamlit because it gives the project a simple interactive interface with little infrastructure. A production version could expose the same `predict_stock_direction()` function through FastAPI and run it inside Docker.

## Monitoring and retraining plan

A real deployment would log prediction time, symbol, probability, and later the actual outcome. We would monitor:

- missing or stale input data;
- prediction distribution and unusual confidence;
- accuracy, precision, recall, and ROC-AUC after labels arrive;
- data drift in feature distributions;
- model latency and application errors.

The model should be retrained periodically with a walk-forward validation process, not automatically replaced based on one good or bad day.

## Current limitations

- The current model results are close to random on the held-out test data.
- The dashboard uses the latest available local feature files; it does not fetch live prices.
- A 0.5 probability threshold is a simple choice, not an optimized trading threshold.
- The backtest is educational and excludes many real-world effects such as slippage, liquidity, taxes, and order execution.

## Interview questions and answers

### How does a new input reach the model?

The selected stock's latest engineered rows are loaded, the last 30 rows are selected, the stock-specific saved scaler transforms them, and the resulting `(1, 30, 17)` tensor is passed to the BiLSTM.

### Why save the scaler?

The model was trained on scaled values. Reusing the exact training scaler ensures inference values have the same numerical representation.

### Why do we not run the complete training pipeline when a user clicks predict?

Training is an offline process. Prediction should be fast and deterministic, so the application loads already-trained artifacts and performs only the necessary inference transformations.

### Why did you choose Streamlit instead of FastAPI?

The goal is an internship project demonstration and Streamlit provides a usable interface quickly. FastAPI would be a better choice when the prediction service must support multiple clients or production traffic.

### How would you deploy this system?

Package the application and dependencies in Docker, expose the prediction function through an API or Streamlit service, store model artifacts in versioned storage, and add logging and monitoring.

### What happens if the data is missing or stale?

The application should fail clearly instead of producing a misleading prediction. A production version would validate the latest date and input columns before inference.

### What is the most important limitation?

The held-out metrics are near random, so the model should not be presented as a profitable trading system. The project demonstrates the complete ML workflow and provides an honest evaluation of the current approach.
