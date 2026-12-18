"""Model-training functions for StockSense."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def load_tabular_split(
    modeling_directory: str | Path,
    split_name: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load and combine one tabular split across all stocks."""
    modeling_directory = Path(modeling_directory)
    feature_frames = []
    target_frames = []

    for stock_directory in sorted(modeling_directory.iterdir()):
        if not stock_directory.is_dir():
            continue

        feature_path = stock_directory / f"X_{split_name}.parquet"
        target_path = stock_directory / f"y_{split_name}.parquet"

        feature_frames.append(pd.read_parquet(feature_path))
        target_frames.append(pd.read_parquet(target_path)["target"])

    if not feature_frames:
        raise FileNotFoundError(
            f"No prepared stock data found in {modeling_directory}."
        )

    features = pd.concat(feature_frames, ignore_index=True)
    target = pd.concat(target_frames, ignore_index=True)

    return features, target


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LogisticRegression:
    """Train the Logistic Regression baseline model."""
    model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    return model


def save_model(
    model: LogisticRegression,
    output_path: str | Path,
) -> Path:
    """Save a trained model as a Joblib file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump(model, output_path)

    return output_path


def train_and_save_logistic_baseline(
    modeling_directory: str | Path,
    model_path: str | Path,
) -> LogisticRegression:
    """Load training data, train Logistic Regression, and save it."""
    X_train, y_train = load_tabular_split(
        modeling_directory=modeling_directory,
        split_name="train",
    )
    model = train_logistic_regression(X_train, y_train)
    save_model(model, model_path)

    return model


def evaluate_model(
    model: LogisticRegression,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, object]:
    """Evaluate a binary-classification model on one data split."""
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "confusion_matrix": confusion_matrix(y, predictions),
        "classification_report": classification_report(
            y,
            predictions,
            zero_division=0,
        ),
    }


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """Train the Random Forest comparison model."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    return model


def train_and_save_random_forest(
    modeling_directory: str | Path,
    model_path: str | Path,
) -> RandomForestClassifier:
    """Load training data, train Random Forest, and save it."""
    X_train, y_train = load_tabular_split(
        modeling_directory=modeling_directory,
        split_name="train",
    )
    model = train_random_forest(X_train, y_train)
    save_model(model, model_path)

    return model


def load_sequence_split(
    modeling_directory: str | Path,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and combine one BiLSTM sequence split across all stocks."""
    modeling_directory = Path(modeling_directory)
    feature_sequences = []
    target_sequences = []

    for stock_directory in sorted(modeling_directory.iterdir()):
        if not stock_directory.is_dir():
            continue

        feature_path = stock_directory / f"X_{split_name}_sequences.npy"
        target_path = stock_directory / f"y_{split_name}_sequences.npy"
        feature_sequences.append(np.load(feature_path))
        target_sequences.append(np.load(target_path))

    if not feature_sequences:
        raise FileNotFoundError(
            f"No prepared sequences found in {modeling_directory}."
        )

    return (
        np.concatenate(feature_sequences, axis=0),
        np.concatenate(target_sequences, axis=0),
    )


def build_bilstm_model(
    sequence_length: int,
    number_of_features: int,
) -> tf.keras.Model:
    """Build the BiLSTM binary-classification model."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(
                shape=(sequence_length, number_of_features),
            ),
            tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(64),
            ),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    return model


def calculate_class_weights(y_train: np.ndarray) -> dict[int, float]:
    """Calculate balanced class weights from training labels."""
    class_values, class_counts = np.unique(
        y_train.astype(int),
        return_counts=True,
    )
    total = len(y_train)
    number_of_classes = len(class_values)

    return {
        int(class_value): total / (number_of_classes * count)
        for class_value, count in zip(class_values, class_counts)
    }


def train_bilstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    epochs: int = 20,
    batch_size: int = 128,
) -> tuple[tf.keras.Model, tf.keras.callbacks.History]:
    """Train the BiLSTM using training data and validation data."""
    model = build_bilstm_model(
        sequence_length=X_train.shape[1],
        number_of_features=X_train.shape[2],
    )
    class_weights = calculate_class_weights(y_train)
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_validation, y_validation),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights,
        callbacks=[early_stopping],
        verbose=1,
    )

    return model, history


def evaluate_bilstm(
    model: tf.keras.Model,
    X: np.ndarray,
    y: np.ndarray,
) -> dict[str, object]:
    """Evaluate a trained BiLSTM on a sequence split."""
    probabilities = model.predict(X, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "confusion_matrix": confusion_matrix(y, predictions),
        "classification_report": classification_report(
            y,
            predictions,
            zero_division=0,
        ),
    }
