
"""Feature-engineering functions for StockSense."""

from pathlib import Path

import pandas as pd

def calculate_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Add one-day adjusted-close returns."""
    featured_data = data.copy()
    featured_data["return_1d"] = (
        featured_data["adj_close"].pct_change(fill_method=None)
    )
    return featured_data

def calculate_moving_averages(data: pd.DataFrame) -> pd.DataFrame:
    """Add simple and exponential moving-average features."""
    featured_data = data.copy()
    featured_data["sma_10"] = (
        featured_data["adj_close"]
        .rolling(window=10)
        .mean()
    )

    featured_data["sma_20"] = (
        featured_data["adj_close"]
        .rolling(window=20)
        .mean()
    )

    featured_data["sma_50"] = (
        featured_data["adj_close"]
        .rolling(window=50)
        .mean()
    )

    featured_data["ema_20"] = (
        featured_data["adj_close"]
        .ewm(
            span=20,
            adjust=False,
        )
        .mean()
    )

    return featured_data

def calculate_rsi(
    data: pd.DataFrame,
    window: int = 14,
) -> pd.DataFrame:
    """Add a Relative Strength Index feature."""
    featured_data = data.copy()

    price_change = featured_data["adj_close"].diff()

    gains = price_change.clip(lower=0)
    losses = -price_change.clip(upper=0)

    average_gain = gains.rolling(window=window).mean()
    average_loss = losses.rolling(window=window).mean()

    relative_strength = average_gain / average_loss

    featured_data["rsi_14"] = (
        100 - (100 / (1 + relative_strength))
    )

    return featured_data


def calculate_volatility(data: pd.DataFrame) -> pd.DataFrame:
    """Add rolling volatility features based on one-day returns."""
    featured_data = data.copy()

    if "return_1d" not in featured_data.columns:
        featured_data = calculate_returns(featured_data)

    featured_data["volatility_10"] = (
        featured_data["return_1d"].rolling(window=10).std()
    )
    featured_data["volatility_20"] = (
        featured_data["return_1d"].rolling(window=20).std()
    )

    return featured_data


def calculate_price_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add daily price-range and moving-average relationship features."""
    featured_data = data.copy()

    if "sma_20" not in featured_data.columns:
        featured_data = calculate_moving_averages(featured_data)

    featured_data["price_range"] = (
        (featured_data["high"] - featured_data["low"])
        / featured_data["adj_close"]
    )
    featured_data["close_to_sma_20"] = (
        featured_data["adj_close"] / featured_data["sma_20"]
    )
    featured_data["close_to_sma_50"] = (
        featured_data["adj_close"] / featured_data["sma_50"]
    )

    return featured_data


def calculate_volume_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add volume-change, rolling-average, and volume-ratio features."""
    featured_data = data.copy()

    featured_data["volume_change"] = (
        featured_data["volume"].pct_change(fill_method=None)
    )
    featured_data["volume_sma_20"] = (
        featured_data["volume"].rolling(window=20).mean()
    )
    featured_data["volume_ratio"] = (
        featured_data["volume"] / featured_data["volume_sma_20"]
    )

    return featured_data


def create_target(data: pd.DataFrame) -> pd.DataFrame:
    """Add the next-day adjusted-close direction target."""
    featured_data = data.copy()

    next_day_close = featured_data["adj_close"].shift(-1)
    featured_data["target"] = (
        next_day_close > featured_data["adj_close"]
    ).astype(int)

    # The final row has no next-day price and cannot be used for training.
    featured_data = featured_data.iloc[:-1].copy()

    return featured_data


def create_features_for_stock(data: pd.DataFrame) -> pd.DataFrame:
    """Create all model features and the target for one stock."""
    featured_data = calculate_returns(data)
    featured_data = calculate_moving_averages(featured_data)
    featured_data = calculate_rsi(featured_data)
    featured_data = calculate_macd(featured_data)
    featured_data = calculate_volatility(featured_data)
    featured_data = calculate_price_features(featured_data)
    featured_data = calculate_volume_features(featured_data)
    featured_data = create_target(featured_data)

    feature_columns = [
        "return_1d",
        "sma_10",
        "sma_20",
        "sma_50",
        "ema_20",
        "rsi_14",
        "macd",
        "macd_signal",
        "macd_histogram",
        "volatility_10",
        "volatility_20",
        "price_range",
        "close_to_sma_20",
        "close_to_sma_50",
        "volume_change",
        "volume_sma_20",
        "volume_ratio",
    ]

    featured_data = featured_data.dropna(
        subset=feature_columns,
    )
    featured_data = featured_data.reset_index(drop=True)

    return featured_data


def process_all_feature_files(
    cleaned_directory: str | Path,
    featured_directory: str | Path,
) -> pd.DataFrame:
    """Create and save features for every cleaned stock file."""
    cleaned_directory = Path(cleaned_directory)
    featured_directory = Path(featured_directory)
    featured_directory.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for cleaned_path in sorted(cleaned_directory.glob("*.parquet")):
        data = pd.read_parquet(cleaned_path)
        featured_data = create_features_for_stock(data)
        output_path = featured_directory / cleaned_path.name
        featured_data.to_parquet(output_path, index=False)

        summary_rows.append(
            {
                "symbol": cleaned_path.stem,
                "cleaned_rows": len(data),
                "featured_rows": len(featured_data),
                "rows_removed": len(data) - len(featured_data),
                "feature_columns": len(featured_data.columns),
                "output_path": str(output_path),
            }
        )

    return pd.DataFrame(summary_rows)

def calculate_macd(data: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate MACD, MACD signal line, and MACD histogram.

    Parameters
    ----------
    data:
        DataFrame containing an `adj_close` column.

    Returns
    -------
    pd.DataFrame:
        DataFrame with MACD feature columns added.
    """
    featured_data = data.copy()

    short_ema = (
        featured_data["adj_close"]
        .ewm(
            span=12,
            adjust=False,
        )
        .mean()
    )

    long_ema = (
        featured_data["adj_close"]
        .ewm(
            span=26,
            adjust=False,
        )
        .mean()
    )

    featured_data["macd"] = short_ema - long_ema

    featured_data["macd_signal"] = (
        featured_data["macd"]
        .ewm(
            span=9,
            adjust=False,
        )
        .mean()
    )

    featured_data["macd_histogram"] = (
        featured_data["macd"] - featured_data["macd_signal"]
    )

    return featured_data
