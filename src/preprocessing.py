"""Reusable data-cleaning and preprocessing functions for StockSense."""

from pathlib import Path

import pandas as pd


def load_stock_data(file_path: str | Path) -> pd.DataFrame:
    """Load one raw stock Parquet file into a DataFrame."""
    data = pd.read_parquet(file_path)
    return data


def clean_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """Clean one raw stock DataFrame without changing the original object."""
    cleaned_data = data.copy()

    # Convert dates and arrange observations chronologically.
    cleaned_data["date"] = pd.to_datetime(cleaned_data["date"])
    cleaned_data = cleaned_data.sort_values(by="date")

    # Keep only one row for each trading date.
    cleaned_data = cleaned_data.drop_duplicates(
        subset=["date"],
        keep="first",
    )

    # Closing prices are required for indicators, returns, and the target.
    cleaned_data = cleaned_data.dropna(
        subset=["close", "adj_close"],
    )

    # Keep records with an actual positive trading volume.
    cleaned_data = cleaned_data[cleaned_data["volume"] > 0]

    # Remove non-positive price values.
    price_columns = ["open", "high", "low", "close", "adj_close"]
    cleaned_data = cleaned_data[
        (cleaned_data[price_columns] > 0).all(axis=1)
    ]

    valid_ohlc = (
        (cleaned_data["high"] >= cleaned_data["open"])
        & (cleaned_data["high"] >= cleaned_data["close"])
        & (cleaned_data["low"] <= cleaned_data["open"])
        & (cleaned_data["low"] <= cleaned_data["close"])
    )

    cleaned_data = cleaned_data[valid_ohlc]

    # Rebuild the index after rows have been removed.
    cleaned_data = cleaned_data.reset_index(drop=True)
    return cleaned_data


def validate_stock_data(data: pd.DataFrame) -> bool:
    """Return True when a cleaned stock DataFrame passes all checks."""
    required_columns = {
        "date",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
        "symbol",
    }

    if not required_columns.issubset(data.columns):
        return False

    # Check that no missing values remain.
    if data.isna().any().any():
        return False

    # Check that dates are sorted in ascending order and are unique.
    if not data["date"].is_monotonic_increasing:
        return False

    if not data["date"].is_unique:
        return False

    price_columns = [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
    ]

    if not (data[price_columns] > 0).all().all():
        return False

    # Check that volume is positive.
    if not (data["volume"] > 0).all():
        return False

    # Check OHLC relationships.
    valid_ohlc = (
        (data["high"] >= data["open"])
        & (data["high"] >= data["close"])
        & (data["low"] <= data["open"])
        & (data["low"] <= data["close"])
    )

    if not valid_ohlc.all():
        return False

    return True
