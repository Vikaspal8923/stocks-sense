import numpy as np
import pandas as pd
from joblib import dump
from sklearn.preprocessing import StandardScaler
from pathlib import Path

MODEL_FEATURES = [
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

def select_features_and_target(
    data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select the model features and target from the data."""
    X = data[MODEL_FEATURES].copy()
    y = data["target"].copy()

    return X, y

def split_data_by_time(
        X:pd.DataFrame,
        y:pd.Series,
        train_ratio: float = 0.7,
        validation_ratio: float = 0.15,
)-> tuple[
        pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    if train_ratio + validation_ratio >= 1:
        raise ValueError(
            "The training and validation ratios must sum to less than 1."
        )

    total_rows = len(X)
    train_end = int(total_rows * train_ratio)
    validation_end = train_end + int(total_rows * validation_ratio)

    X_train =X.iloc[:train_end].copy()
    X_validation = X.iloc[train_end:validation_end].copy()
    X_test = X.iloc[validation_end:].copy()

    y_train = y.iloc[:train_end].copy()
    y_validation = y.iloc[train_end:validation_end].copy()
    y_test = y.iloc[validation_end:].copy()

    return (
         X_train,
         X_validation,
         X_test,
         y_train,
         y_validation,
         y_test,
    )

def fit_feature_scaler(
    X_train: pd.DataFrame,
) -> StandardScaler:
    """
    Fit a StandardScaler using only training features.

    Parameters
    ----------
    X_train:
        Training feature DataFrame.

    Returns
    -------
    StandardScaler:
        Fitted feature scaler.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)

    return scaler

def transform_features(
    scaler: StandardScaler,
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Transform features using a previously fitted scaler.

    Parameters
    ----------
    scaler:
        Fitted StandardScaler.

    X:
        Features to transform.

    Returns
    -------
    pd.DataFrame:
        Scaled feature DataFrame.
    """
    scaled_values = scaler.transform(X)

    scaled_data = pd.DataFrame(
        scaled_values,
        columns=X.columns,
        index=X.index,
    )

    return scaled_data


def create_lstm_sequences(
    X: pd.DataFrame,
    y: pd.Series,
    sequence_length: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Create rolling feature sequences and next-step targets."""
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows.")

    if len(X) <= sequence_length:
        raise ValueError(
            "The data must contain more rows than the sequence length."
        )

    X_values = X.to_numpy(dtype=np.float32)
    y_values = y.to_numpy(dtype=np.float32)
    sequences = []
    targets = []

    for end_index in range(sequence_length, len(X_values)):
        start_index = end_index - sequence_length
        sequences.append(X_values[start_index:end_index])
        targets.append(y_values[end_index])

    return (
        np.asarray(sequences, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
    )


def prepare_stock_for_modeling(
    data: pd.DataFrame,
    sequence_length: int = 30,
) -> dict[str, object]:
    """Prepare one featured stock for tabular and BiLSTM models."""
    X, y = select_features_and_target(data)
    splits = split_data_by_time(X, y)
    X_train, X_validation, X_test, y_train, y_validation, y_test = splits

    scaler = fit_feature_scaler(X_train)
    X_train_scaled = transform_features(scaler, X_train)
    X_validation_scaled = transform_features(scaler, X_validation)
    X_test_scaled = transform_features(scaler, X_test)

    X_train_sequences, y_train_sequences = create_lstm_sequences(
        X_train_scaled,
        y_train,
        sequence_length,
    )
    X_validation_sequences, y_validation_sequences = create_lstm_sequences(
        X_validation_scaled,
        y_validation,
        sequence_length,
    )
    X_test_sequences, y_test_sequences = create_lstm_sequences(
        X_test_scaled,
        y_test,
        sequence_length,
    )

    return {
        "X_train": X_train_scaled,
        "X_validation": X_validation_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
        "X_train_sequences": X_train_sequences,
        "y_train_sequences": y_train_sequences,
        "X_validation_sequences": X_validation_sequences,
        "y_validation_sequences": y_validation_sequences,
        "X_test_sequences": X_test_sequences,
        "y_test_sequences": y_test_sequences,
        "scaler": scaler,
    }


def process_all_model_data(
    featured_directory: str | Path,
    output_directory: str | Path,
    sequence_length: int = 30,
) -> pd.DataFrame:
    """Prepare and save modeling data for every featured stock file."""
    featured_directory = Path(featured_directory)
    output_directory = Path(output_directory)
    featured_paths = sorted(featured_directory.glob("*.parquet"))

    summary_rows = []

    for featured_path in featured_paths:
        data = pd.read_parquet(featured_path)
        prepared = prepare_stock_for_modeling(data, sequence_length)
        stock_output = output_directory / featured_path.stem
        stock_output.mkdir(parents=True, exist_ok=True)

        for split_name in ["train", "validation", "test"]:
            prepared[f"X_{split_name}"].to_parquet(
                stock_output / f"X_{split_name}.parquet",
                index=False,
            )
            prepared[f"y_{split_name}"].to_frame("target").to_parquet(
                stock_output / f"y_{split_name}.parquet",
                index=False,
            )

        for split_name in ["train", "validation", "test"]:
            np.save(
                stock_output / f"X_{split_name}_sequences.npy",
                prepared[f"X_{split_name}_sequences"],
            )
            np.save(
                stock_output / f"y_{split_name}_sequences.npy",
                prepared[f"y_{split_name}_sequences"],
            )

        dump(prepared["scaler"], stock_output / "scaler.joblib")

        summary_rows.append(
            {
                "symbol": featured_path.stem,
                "train_rows": len(prepared["X_train"]),
                "validation_rows": len(prepared["X_validation"]),
                "test_rows": len(prepared["X_test"]),
                "train_sequences": len(prepared["X_train_sequences"]),
                "validation_sequences": len(prepared["X_validation_sequences"]),
                "test_sequences": len(prepared["X_test_sequences"]),
                "output_directory": str(stock_output),
            }
        )

    return pd.DataFrame(summary_rows)

