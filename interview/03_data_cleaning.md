# StockSense — Data Cleaning and Preprocessing

## 1. Stage objective

The objective of this stage was to convert the selected raw stock files into reliable files for later feature engineering and model training, while preserving the original raw data.

## 2. Raw and processed data

Raw files were kept unchanged in:

```text
data/raw/indian-market-historical-ohlcv/stocks/
```

Cleaned files were saved in:

```text
data/processed/cleaned_stocks/
```

There is one cleaned Parquet file per stock.

## 3. Reusable preprocessing functions

The reusable implementation is in `src/preprocessing.py`.

```text
load_stock_data()
        ↓
clean_stock_data()
        ↓
validate_stock_data()
        ↓
save_cleaned_stock_data()
```

The `process_all_stocks()` function applies this pipeline to all 20 selected stocks and returns a processing summary.

## 4. Cleaning decisions

### Date handling

- Converted `date` to a Pandas datetime type.
- Sorted each stock in ascending chronological order.
- Removed duplicate dates, keeping the first record.
- Did not fill weekends or market holidays because those are normal non-trading days.

### Missing prices

Rows with missing `close` or `adj_close` were removed. Price imputation was not used because artificial prices could affect returns, technical indicators, and the prediction target.

### Volume

Rows with zero or negative volume were removed. Volume will later be used as a model feature, so invalid volume observations were excluded.

### Price validation

Rows with non-positive prices were removed. OHLC consistency was checked using:

```text
high >= open
high >= close
low <= open
low <= close
```

### Raw-data protection

Each input DataFrame is copied before cleaning. The raw Parquet files are never overwritten.

## 5. Final results

The cleaning pipeline processed all 20 stocks successfully.

```text
Raw rows:       139,279
Cleaned rows:   137,102
Rows removed:     2,177
Stocks processed:     20
Successful:           20
Failed:                0
Cleaned files:        20
```

Every saved cleaned file was reloaded and passed validation.

## 6. What was not done in this stage

The following tasks belong to later stages:

- Technical-indicator calculation
- Target creation
- Feature scaling
- Train/validation/test splitting
- 30-day sequence creation
- Model training

## 7. Data-cleaning interview questions and answers

### How did you clean the stock data?

I converted dates to datetime, sorted records chronologically, removed duplicate dates, removed rows with missing closing prices, removed non-positive volume, removed invalid price records, checked OHLC consistency, reset the index, and saved the result as a separate Parquet file.

### Why did you keep the raw data unchanged?

Keeping raw data unchanged preserves the original source and makes the pipeline reproducible. If a cleaning decision changes, the processed files can be regenerated from the original data.

### Why did you remove rows with missing prices instead of imputing them?

Closing prices are used to calculate returns, technical indicators, and the prediction target. Imputing them could create artificial market behavior, so those rows were removed.

### Why did you remove zero-volume records?

Volume is a planned input feature. Zero-volume records may represent incomplete or unreliable observations, so they were excluded from the modeling data.

### Why did you process each stock separately?

Each stock has its own price history, date range, and trading behavior. Processing files separately prevents records from different stocks from being mixed incorrectly.

### Why did you not fill missing calendar dates?

Stock markets do not trade on weekends and holidays. Those missing calendar dates are expected and should not be treated as missing observations.

### What is the difference between cleaning and feature engineering?

Cleaning removes invalid or unreliable records and standardizes data types. Feature engineering creates new model inputs, such as RSI, MACD, moving averages, returns, and volatility. Feature engineering will happen in the next stage.

### Did you scale the data during cleaning?

No. Scaling will be performed later after the features are created and the training split is defined. This prevents information from the validation or test periods from influencing the scaler.

### How did you prevent data leakage in this stage?

No future information was used to fill or construct values. The raw files were only cleaned structurally. Target creation, time-based splitting, and scaling will be handled later with chronological controls.

### How did you verify that the cleaning worked?

After cleaning each stock, I checked the required columns, missing values, date ordering, date uniqueness, positive prices, positive volume, and OHLC consistency. All 20 cleaned outputs passed validation.

### Why did you use Parquet for the processed files?

Parquet preserves column types, is efficient for tabular data, and is generally faster and smaller than CSV for repeated data-science workflows.

### What was the most important design decision in this stage?

The most important decision was separating immutable raw data from processed data. This makes the pipeline reproducible and allows cleaning rules to be changed without downloading the source data again.

## 8. Stage conclusion

The data-cleaning and preprocessing stage is complete. The project now has 20 validated, cleaned stock files ready for technical feature engineering.
