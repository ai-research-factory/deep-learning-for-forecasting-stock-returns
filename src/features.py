"""
Feature engineering: sliding window creation for LSTM input.
"""
import numpy as np
import pandas as pd
from typing import Optional

# Feature columns used as LSTM input (all are technical indicators, no raw prices)
FEATURE_COLS = [
    "return_1d",
    "sma_ratio_5", "sma_ratio_10", "sma_ratio_20", "sma_ratio_60",
    "rsi_14",
    "macd", "macd_signal", "macd_hist",
    "bb_pct",
    "atr_ratio",
    "vol_ratio",
]


def build_sliding_windows(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
    window_size: int = 60,
    target_col: str = "return_1d",
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """
    Build sliding windows for LSTM input.

    Args:
        df: DataFrame with computed technical indicators (must have DatetimeIndex).
        feature_cols: Columns to use as features.
        window_size: Number of past days per sample.
        target_col: Column to derive the binary target from (next day).

    Returns:
        X: shape (n_samples, window_size, n_features)
        y: shape (n_samples,) binary labels (1 = positive return, 0 = negative)
        dates: DatetimeIndex of target dates
    """
    data = df[feature_cols].values
    returns = df[target_col].values

    X_list, y_list, date_list = [], [], []
    dates = df.index

    for i in range(window_size, len(data) - 1):
        X_list.append(data[i - window_size:i])
        # Target: sign of NEXT day's return (classification)
        y_list.append(1.0 if returns[i + 1] > 0 else 0.0)
        date_list.append(dates[i + 1])

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    target_dates = pd.DatetimeIndex(date_list)

    return X, y, target_dates


def build_pooled_dataset(
    universe: dict[str, pd.DataFrame],
    sector_map: dict[str, int],
    feature_cols: list[str] = FEATURE_COLS,
    window_size: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], pd.DatetimeIndex]:
    """
    Build a pooled dataset across all stocks in the universe.

    Returns:
        X: (n_samples, window_size, n_features)
        y: (n_samples,) binary labels
        sector_ids: (n_samples,) integer sector IDs
        tickers: list of ticker per sample
        dates: DatetimeIndex of target dates
    """
    all_X, all_y, all_sectors, all_tickers, all_dates = [], [], [], [], []

    for ticker, df in universe.items():
        X, y, dates = build_sliding_windows(df, feature_cols, window_size)
        if len(X) == 0:
            continue
        sid = sector_map.get(ticker, 0)
        all_X.append(X)
        all_y.append(y)
        all_sectors.append(np.full(len(X), sid, dtype=np.int64))
        all_tickers.extend([ticker] * len(X))
        all_dates.append(dates)

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    sectors = np.concatenate(all_sectors, axis=0)
    dates = all_dates[0].append(all_dates[1:]) if len(all_dates) > 1 else all_dates[0]

    return X, y, sectors, all_tickers, dates


def normalize_features_trainonly(
    X_train: np.ndarray, X_test: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Normalize features using train-set statistics only (no lookahead).

    Returns:
        X_train_norm, X_test_norm, mean, std
    """
    # Reshape to (n_samples * window, n_features) for stats
    n_train, w, f = X_train.shape
    flat = X_train.reshape(-1, f)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0  # avoid division by zero

    X_train_norm = (X_train - mean) / std
    X_test_norm = (X_test - mean) / std

    # Clip extreme values
    X_train_norm = np.clip(X_train_norm, -5, 5)
    X_test_norm = np.clip(X_test_norm, -5, 5)

    return X_train_norm, X_test_norm, mean, std
