# Individual Contribution

## What I implemented

- Selected and inspected 20 Indian stock Parquet files.
- Built the cleaning and validation pipeline in `src/preprocessing.py`.
- Created technical indicators and the next-day direction target in `src/feature_engineering.py`.
- Implemented chronological splitting, training-only scaling, and 30-day sequence creation in `src/model_preparation.py`.
- Trained Logistic Regression, Random Forest, and BiLSTM models.
- Evaluated models using accuracy, precision, recall, F1, ROC-AUC, and confusion matrices.
- Added per-stock metrics, feature importance, and an educational backtest.
- Built reusable inference logic and a Streamlit dashboard.
- Documented architecture, decisions, limitations, and interview answers.

## Concise interview answer

I implemented the project end to end: data validation, feature engineering, leakage-safe time-series preparation, baseline and sequence-model training, evaluation, inference, and the dashboard. I also investigated the weak held-out performance and documented it instead of presenting an unsupported accuracy claim.

## What I learned

- Why time order matters in financial ML.
- How data leakage can happen through scaling and splitting.
- The difference between tabular models and sequence models.
- How to save and reuse preprocessing artifacts during inference.
- Why model evaluation and limitations are as important as model training.
