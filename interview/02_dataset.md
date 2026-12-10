# StockSense — Dataset Documentation

## 1. Dataset source

- Dataset: Indian Market Data (NSE/BSE)
- Repository: `vishnun0027/indian-market-historical-ohlcv`
- Source: Yahoo Finance data collected through `yfinance`
- Format: Parquet
- Raw data directory: `data/raw/indian-market-historical-ohlcv/stocks/`

The raw stock files were downloaded from one dataset source. The raw files are kept unchanged.

## 2. Dataset type

This is a daily financial time-series dataset. Each row represents one stock on one trading day. Each selected stock is stored in a separate Parquet file.

The common schema is:

- `date`
- `open`
- `high`
- `low`
- `close`
- `adj_close`
- `volume`
- `dividends`
- `stock_splits`
- `symbol`

## 3. Selected stocks

The project uses these 20 stocks:

```text
ADANIENT, ASIANPAINT, AXISBANK, BAJFINANCE, BHARTIARTL,
HDFCBANK, HINDUNILVR, ICICIBANK, INFY, ITC,
KOTAKBANK, LT, MARUTI, RELIANCE, SBIN,
SUNPHARMA, TATASTEEL, TCS, TITAN, WIPRO
```

The remaining stock files were removed from the local project data directory after selection. The selected files were chosen because they provide substantial historical coverage and represent well-known, actively traded Indian companies.

## 4. Inspection results

Inspection was performed in `notebooks/01_dataset_inspection.ipynb`.

- Number of stock files: 20
- Total rows: 139,279
- Columns per file: 10
- Earliest date: 1996-01-01
- Latest date: 2026-12-08
- Duplicate dates: 0
- Invalid OHLC records: 0
- Negative-volume records: 0
- Missing values: 46
- Missing `close` values: 23
- Missing `adj_close` values: 23
- Zero-volume records: 2,108

The number of rows varies by stock because the stocks have different listing dates and available historical coverage.

## 5. Data-quality decisions

### Raw data

Files under `data/raw/` will not be modified.

### Missing closing prices

Rows with missing `close` or `adj_close` will be removed during the cleaning stage. Price imputation will not be used because the target and technical indicators depend on actual historical prices, and artificial price values could create misleading patterns.

### Zero-volume records

Rows with zero volume will be excluded from the modeling dataset during cleaning. Volume is one of the planned features, and zero-volume records may represent incomplete or unreliable market observations.

### Adjusted close

`adj_close` will be used for return calculations and next-day movement labels because it accounts for corporate actions such as splits and dividends. Raw OHLCV columns will still be retained for analysis.

## 6. Processing outputs

Cleaned files will be written later to:

```text
data/processed/cleaned_stocks/
```

Technical-indicator files will later be written to:

```text
data/processed/featured_stocks/
```

The raw files will remain unchanged throughout the project.

## 7. Dataset limitations

- The dataset is sourced from Yahoo Finance rather than directly from an exchange.
- Stocks do not all have identical date ranges.
- Historical OHLCV data does not include news, fundamentals, macroeconomic conditions, or investor sentiment.
- Historical patterns do not guarantee future market behavior or profitable trading.
- Zero-volume and missing-price records require cleaning before modeling.

## 8. Dataset-stage interview questions and answers

### Where did the data come from?

We used the Indian Market Historical OHLCV dataset from Hugging Face. The dataset is sourced from Yahoo Finance through `yfinance` and provides daily historical data for Indian-market instruments.

### Why did you use this dataset?

It provides historical daily OHLCV data for many Indian stocks in a consistent Parquet format. It also contains adjusted closing prices, volume, dividends, and stock-split information, which are useful for technical-indicator engineering and movement prediction.

### What does one row represent?

One row represents one selected stock on one trading day.

### What are the main columns?

The main columns are `date`, `open`, `high`, `low`, `close`, `adj_close`, `volume`, `dividends`, `stock_splits`, and `symbol`.

### How many stocks and records did you use?

We selected 20 stocks and found 139,279 total daily records across them. Each stock has a separate Parquet file.

### Why did each stock have a different number of rows?

The stocks have different listing dates and different amounts of available historical data. Therefore, their date ranges and row counts are not identical.

### Did you inspect the data before modeling?

Yes. We created `notebooks/01_dataset_inspection.ipynb` to inspect file counts, schemas, date ranges, missing values, duplicate dates, OHLC consistency, and volume quality before preprocessing.

### Did you find missing values?

Yes. There were 46 missing values in total: 23 missing `close` values and 23 missing `adj_close` values. They occurred on the same rows.

### How will you handle missing prices?

We will remove those rows during preprocessing instead of imputing prices. Imputing a historical closing price could create artificial price movements and affect both technical indicators and the prediction target.

### Did you find duplicate dates?

No. The inspection found zero duplicate dates across the selected stock files.

### Did you find invalid OHLC records?

No. The selected files contained zero records violating basic OHLC relationships, such as a high price lower than the low price.

### Did you find zero-volume records?

Yes. There were 2,108 zero-volume records. We will exclude them from the modeling dataset because volume is one of the planned features and these records may represent incomplete or unreliable observations.

### Why will you keep the raw files unchanged?

Keeping raw data unchanged preserves the original source and makes the pipeline reproducible. All cleaning and transformation will happen in separate processed-data files.

### Why will you use adjusted close?

We will use adjusted close for return calculations and target creation because it accounts for corporate actions such as dividends and stock splits.

### Why did you not download all 2,693 stocks?

Using all available files would add unnecessary complexity and make the project harder to analyze and explain. We selected 20 stocks with substantial historical coverage and recognizable companies, which is enough to demonstrate a multi-stock modeling pipeline.

### What are the main limitations of the dataset?

The data comes from Yahoo Finance rather than directly from an exchange, the stocks have different historical periods, and the dataset does not include news, fundamentals, or macroeconomic factors. Historical data also cannot guarantee future prediction accuracy or profitability.
