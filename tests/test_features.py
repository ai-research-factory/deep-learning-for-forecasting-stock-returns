"""Tests for feature engineering and data modules."""
import numpy as np
import pandas as pd
import pytest

from src.features import build_sliding_windows, normalize_features_trainonly, FEATURE_COLS
from src.data import compute_technical_indicators


def _make_ohlcv(n=200):
    """Create a synthetic OHLCV DataFrame for testing indicator computation."""
    np.random.seed(42)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "open": close + np.random.randn(n) * 0.1,
        "high": close + abs(np.random.randn(n) * 0.5),
        "low": close - abs(np.random.randn(n) * 0.5),
        "close": close,
        "volume": np.random.randint(1000, 10000, n).astype(float),
    }, index=dates)


def test_technical_indicators():
    df = _make_ohlcv(200)
    result = compute_technical_indicators(df)
    # Should have all feature columns after dropna
    result = result.dropna()
    for col in FEATURE_COLS:
        assert col in result.columns, f"Missing column: {col}"
    assert len(result) > 50


def test_sliding_windows_shape():
    df = _make_ohlcv(200)
    df = compute_technical_indicators(df).dropna()
    X, y, dates = build_sliding_windows(df, FEATURE_COLS, window_size=30)
    assert X.ndim == 3
    assert X.shape[1] == 30
    assert X.shape[2] == len(FEATURE_COLS)
    assert len(y) == len(X)
    assert len(dates) == len(X)
    assert set(np.unique(y)).issubset({0.0, 1.0})


def test_normalize_trainonly():
    np.random.seed(0)
    X_train = np.random.randn(100, 30, 5).astype(np.float32)
    X_test = np.random.randn(20, 30, 5).astype(np.float32)
    Xtn, Xte, mean, std = normalize_features_trainonly(X_train, X_test)
    # Train mean should be ~0 after normalization
    assert abs(Xtn.reshape(-1, 5).mean(axis=0)).max() < 0.1
    # Values should be clipped
    assert Xtn.max() <= 5.0
    assert Xtn.min() >= -5.0
