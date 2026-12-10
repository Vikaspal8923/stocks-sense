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


def save_cleaned_stock_data(
    data: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Save cleaned stock data as a Parquet file."""
    output_path = Path(output_path)

    # Create the destination directory if it does not already exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Exclude the temporary DataFrame index from the saved file.
    data.to_parquet(
        output_path,
        index=False,
    )

    return output_path


def process_all_stocks(
    raw_directory: str | Path,
    processed_directory: str | Path,
) -> pd.DataFrame:
    """Clean, validate, and save every stock file in a directory."""
    raw_directory = Path(raw_directory)
    processed_directory = Path(processed_directory)
    summary_rows = []

    for raw_path in sorted(raw_directory.glob("*.parquet")):
        symbol = raw_path.stem
        output_path = processed_directory / raw_path.name

        try:
            raw_data = load_stock_data(raw_path)
            cleaned_data = clean_stock_data(raw_data)
            validation_passed = validate_stock_data(cleaned_data)

            if validation_passed:
                save_cleaned_stock_data(cleaned_data, output_path)

            summary_rows.append(
                {
                    "symbol": symbol,
                    "raw_rows": len(raw_data),
                    "cleaned_rows": len(cleaned_data),
                    "rows_removed": len(raw_data) - len(cleaned_data),
                    "validation_passed": validation_passed,
                    "status": "success" if validation_passed else "failed",
                    "output_path": str(output_path),
                }
            )

        except Exception as error:
            summary_rows.append(
                {
                    "symbol": symbol,
                    "raw_rows": None,
                    "cleaned_rows": None,
                    "rows_removed": None,
                    "validation_passed": False,
                    "status": f"error: {error}",
                    "output_path": str(output_path),
                }
            )

    return pd.DataFrame(summary_rows)
