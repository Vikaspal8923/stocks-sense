"""Inference utilities for the StockSense dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import load

from src.model_preparation import MODEL_FEATURES


def load_inference_artifacts(
    symbol: str,
    featured_directory: str | Path,
    modeling_directory: str | Path,
    model_path: str | Path,
) -> tuple[pd.DataFrame, object, tf.keras.Model]:
    """Load latest featured data, stock scaler, and trained BiLSTM."""
    featured_path = Path(featured_directory) / f"{symbol}.parquet"
    stock_directory = Path(modeling_directory) / symbol
    scaler_path = stock_directory / "scaler.joblib"

    featured_data = pd.read_parquet(featured_path)
    scaler = load(scaler_path)
    model = tf.keras.models.load_model(model_path)

    return featured_data, scaler, model


def create_latest_sequence(
    featured_data: pd.DataFrame,
    scaler: object,
    sequence_length: int = 30,
) -> np.ndarray:
    """Create the latest scaled sequence for one stock."""
    latest_features = featured_data[MODEL_FEATURES].tail(sequence_length)

    if len(latest_features) < sequence_length:
        raise ValueError(
            f"At least {sequence_length} rows are required for inference."
        )

    scaled_features = scaler.transform(latest_features)
    return np.asarray(scaled_features, dtype=np.float32)[None, :, :]


def predict_stock_direction(
    symbol: str,
    featured_directory: str | Path = "data/processed/featured_stocks",
    modeling_directory: str | Path = "data/processed/modeling",
    model_path: str | Path = "models/bilstm.keras",
) -> dict[str, str | float]:
    """Generate a latest next-day direction prediction for one stock."""
    featured_data, scaler, model = load_inference_artifacts(
        symbol,
        featured_directory,
        modeling_directory,
        model_path,
    )
    sequence = create_latest_sequence(featured_data, scaler)
    probability_up = float(model.predict(sequence, verbose=0).ravel()[0])
    direction = "UP" if probability_up >= 0.5 else "DOWN"

    return {
        "symbol": symbol,
        "direction": direction,
        "probability_up": probability_up,
        "latest_date": str(featured_data["date"].iloc[-1]),
        "latest_adj_close": float(featured_data["adj_close"].iloc[-1]),
    }
