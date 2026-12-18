"""Model analysis and simple backtesting utilities for StockSense."""

from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def calculate_stock_metrics(
    model,
    modeling_directory: str | Path,
    model_name: str,
) -> pd.DataFrame:
    """Calculate test metrics separately for every stock."""
    modeling_directory = Path(modeling_directory)
    rows = []

    for stock_directory in sorted(modeling_directory.iterdir()):
        if not stock_directory.is_dir():
            continue

        X_test = pd.read_parquet(stock_directory / "X_test.parquet")
        y_test = pd.read_parquet(stock_directory / "y_test.parquet")["target"]
        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        rows.append(
            {
                "model": model_name,
                "symbol": stock_directory.name,
                "accuracy": accuracy_score(y_test, predictions),
                "f1": f1_score(y_test, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_test, probabilities),
            }
        )

    return pd.DataFrame(rows)


def calculate_random_forest_importance(
    model,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return Random Forest feature importances in descending order."""
    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": model.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def backtest_random_forest_stock(
    model,
    featured_path: str | Path,
    modeling_stock_directory: str | Path,
    transaction_cost: float = 0.001,
) -> dict[str, float | str]:
    """Run a simple long-only backtest on one stock's test period."""
    featured_data = pd.read_parquet(featured_path).reset_index(drop=True)
    stock_directory = Path(modeling_stock_directory)
    X_test = pd.read_parquet(stock_directory / "X_test.parquet")
    y_test = pd.read_parquet(stock_directory / "y_test.parquet")["target"]

    probabilities = model.predict_proba(X_test)[:, 1]
    signals = (probabilities >= 0.5).astype(int)

    test_start = int(len(featured_data) * 0.85)
    target_start = test_start
    target_end = target_start + len(signals)

    test_rows = featured_data.iloc[target_start:target_end].copy()
    next_returns = test_rows["adj_close"].shift(-1) / test_rows["adj_close"] - 1
    next_returns = next_returns.iloc[:-1].to_numpy()
    usable_signals = signals[: len(next_returns)]

    turnover = np.abs(np.diff(np.r_[0, usable_signals]))
    strategy_returns = (
        usable_signals * next_returns - turnover * transaction_cost
    )
    buy_hold_returns = next_returns

    return {
        "symbol": stock_directory.name,
        "strategy_return": float(np.prod(1 + strategy_returns) - 1),
        "buy_hold_return": float(np.prod(1 + buy_hold_returns) - 1),
        "strategy_mean_daily_return": float(strategy_returns.mean()),
        "trading_days": int(len(strategy_returns)),
        "signal_days": int(usable_signals.sum()),
    }


def run_random_forest_analysis(
    model_path: str | Path,
    modeling_directory: str | Path,
    featured_directory: str | Path,
    report_directory: str | Path,
) -> None:
    """Save per-stock metrics, importance, and backtest reports."""
    model = load(model_path)
    modeling_directory = Path(modeling_directory)
    featured_directory = Path(featured_directory)
    report_directory = Path(report_directory)
    report_directory.mkdir(parents=True, exist_ok=True)

    per_stock_metrics = calculate_stock_metrics(
        model,
        modeling_directory,
        "random_forest",
    )
    per_stock_metrics.to_csv(
        report_directory / "random_forest_per_stock_metrics.csv",
        index=False,
    )

    importance = calculate_random_forest_importance(
        model,
        list(pd.read_parquet(next(modeling_directory.glob("*/X_test.parquet"))).columns),
    )
    importance.to_csv(
        report_directory / "random_forest_feature_importance.csv",
        index=False,
    )

    backtest_rows = []
    for stock_directory in sorted(modeling_directory.iterdir()):
        if stock_directory.is_dir():
            backtest_rows.append(
                backtest_random_forest_stock(
                    model,
                    featured_directory / f"{stock_directory.name}.parquet",
                    stock_directory,
                )
            )

    pd.DataFrame(backtest_rows).to_csv(
        report_directory / "random_forest_backtest.csv",
        index=False,
    )
