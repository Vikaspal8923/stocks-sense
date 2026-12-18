# StockSense

StockSense is an end-to-end machine-learning project for predicting next-day stock-price direction for 20 selected Indian stocks using historical OHLCV data and technical indicators.

The project uses chronological evaluation to avoid training on future information. It compares Logistic Regression and Random Forest baselines with a BiLSTM sequence model, and includes a Streamlit inference dashboard.

## Project status

- Project definition: complete
- Dataset inspection: complete
- Data cleaning and preprocessing: complete
- Feature engineering: complete
- Model preparation: complete
- Model training and evaluation: complete
- Deployment demo: complete
- Final documentation: complete

The current held-out results are close to random, so this project does not claim reliable profitability. The main outcome is a reproducible, honest ML workflow and evaluation.

## Repository structure

```text
app.py         Streamlit prediction dashboard
data/          Local raw and processed data; excluded from Git
interview/     Project explanations and interview preparation
models/        Local trained models; excluded from Git
notebooks/     Inspection and experimentation notebooks
reports/       Local evaluation reports; excluded from Git
src/           Reusable project code
```

## Environment

Create and activate the project environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies used by the project:

```bash
pip install pandas numpy scikit-learn pyarrow joblib tensorflow streamlit matplotlib seaborn jupyter
```

## Run the dashboard

The trained artifacts and processed feature files must exist locally first. Then run:

```bash
streamlit run app.py
```

Open `http://localhost:8501`, select a stock, and click **Generate prediction**.

## Pipeline

```text
raw Parquet data
  -> cleaning
  -> technical features and next-day target
  -> chronological train/validation/test split
  -> training-only scaling and 30-day sequences
  -> baseline models and BiLSTM
  -> evaluation, analysis, and dashboard inference
```

Important reusable modules:

- `src/preprocessing.py` cleans and validates stock files.
- `src/feature_engineering.py` creates indicators and the target.
- `src/model_preparation.py` creates leakage-safe splits, scalers, and sequences.
- `src/model_training.py` trains the baseline and BiLSTM models.
- `src/model_analysis.py` creates metrics, feature importance, and an educational backtest.
- `src/inference.py` loads saved artifacts and predicts the latest direction.

The notebooks show how each stage was run. The `interview/` notes explain the decisions, trade-offs, limitations, and likely interview questions.

## Important limitation

Financial markets are noisy and non-stationary. The current test metrics are near random, and the dashboard is an educational demonstration rather than financial advice or an automated trading system.
