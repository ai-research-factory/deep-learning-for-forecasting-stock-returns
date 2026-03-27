"""
Data fetching and technical indicator computation.
Fetches OHLCV data from ARF Data API with local caching.
"""
import os
import hashlib
import pandas as pd
import numpy as np
from pathlib import Path

API_BASE = "https://ai.1s.xyz/api/data/ohlcv"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# TOPIX Core30-like universe of liquid Japanese stocks
JP_UNIVERSE = [
    "7203.T",  # Toyota
    "7267.T",  # Honda
    "6758.T",  # Sony
    "6861.T",  # Keyence
    "6501.T",  # Hitachi
    "8035.T",  # Tokyo Electron
    "8306.T",  # MUFG
    "8316.T",  # SMFG
    "8411.T",  # Mizuho
    "8058.T",  # Mitsubishi Corp
    "8031.T",  # Mitsui & Co
    "8001.T",  # Itochu
    "9984.T",  # SoftBank Group
    "9432.T",  # NTT
    "9433.T",  # KDDI
    "4502.T",  # Takeda
    "4519.T",  # Chugai
    "4568.T",  # Daiichi Sankyo
    "6902.T",  # Denso
    "7974.T",  # Nintendo
    "6857.T",  # Advantest
    "9983.T",  # Fast Retailing
    "8766.T",  # Tokio Marine
    "6098.T",  # Recruit
    "4661.T",  # Oriental Land
    "8591.T",  # ORIX
    "6594.T",  # Nidec
    "8053.T",  # Sumitomo Corp
    "8002.T",  # Marubeni
    "2914.T",  # JT
]

# Sector mapping for sector embeddings
SECTOR_MAP = {
    "7203.T": "auto", "7267.T": "auto", "6902.T": "auto",
    "6758.T": "electronics", "6861.T": "electronics", "6501.T": "electronics",
    "8035.T": "electronics", "6857.T": "electronics", "6594.T": "electronics",
    "8306.T": "finance", "8316.T": "finance", "8411.T": "finance",
    "8766.T": "finance", "8591.T": "finance",
    "8058.T": "trading", "8031.T": "trading", "8001.T": "trading",
    "8053.T": "trading", "8002.T": "trading",
    "9984.T": "telecom_it", "9432.T": "telecom_it", "9433.T": "telecom_it",
    "6098.T": "telecom_it",
    "4502.T": "pharma", "4519.T": "pharma", "4568.T": "pharma",
    "7974.T": "consumer", "9983.T": "consumer", "4661.T": "consumer",
    "2914.T": "consumer",
}

SECTORS = sorted(set(SECTOR_MAP.values()))
SECTOR_TO_ID = {s: i for i, s in enumerate(SECTORS)}


def _cache_path(ticker: str, interval: str, period: str) -> Path:
    """Return local cache file path for a given query."""
    key = f"{ticker}_{interval}_{period}"
    return DATA_DIR / f"{hashlib.md5(key.encode()).hexdigest()[:12]}_{ticker.replace('.','_')}_{interval}.csv"


def fetch_ohlcv(ticker: str, interval: str = "1d", period: str = "5y") -> pd.DataFrame:
    """
    Fetch OHLCV data from ARF Data API with local file caching.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cache = _cache_path(ticker, interval, period)

    if cache.exists():
        df = pd.read_csv(cache, parse_dates=["timestamp"], index_col="timestamp")
        if len(df) > 100:
            return df

    url = f"{API_BASE}?ticker={ticker}&interval={interval}&period={period}"
    df = pd.read_csv(url, parse_dates=["timestamp"], index_col="timestamp")
    df.to_csv(cache)
    return df


def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute standard technical indicators from OHLCV data.
    Returns DataFrame with original columns plus indicators.
    """
    out = df.copy()
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Returns
    out["return_1d"] = close.pct_change()

    # Moving Averages
    for w in [5, 10, 20, 60]:
        out[f"sma_{w}"] = close.rolling(w).mean()
        out[f"sma_ratio_{w}"] = close / out[f"sma_{w}"]

    # RSI (14-day)
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    # Bollinger Bands (20-day)
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    out["bb_upper"] = bb_mid + 2 * bb_std
    out["bb_lower"] = bb_mid - 2 * bb_std
    out["bb_pct"] = (close - out["bb_lower"]) / (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)

    # ATR (14-day)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean()
    out["atr_ratio"] = out["atr_14"] / close

    # Volume ratio
    out["vol_sma_20"] = volume.rolling(20).mean()
    out["vol_ratio"] = volume / out["vol_sma_20"].replace(0, np.nan)

    return out


def fetch_universe(tickers: list[str] | None = None, interval: str = "1d", period: str = "5y") -> dict[str, pd.DataFrame]:
    """Fetch and compute indicators for a universe of stocks."""
    tickers = tickers or JP_UNIVERSE
    universe = {}
    for ticker in tickers:
        try:
            raw = fetch_ohlcv(ticker, interval, period)
            if len(raw) < 200:
                print(f"  Skipping {ticker}: insufficient data ({len(raw)} rows)")
                continue
            enriched = compute_technical_indicators(raw)
            enriched = enriched.dropna()
            if len(enriched) > 60:
                universe[ticker] = enriched
                print(f"  {ticker}: {len(enriched)} rows after indicators")
            else:
                print(f"  Skipping {ticker}: too few rows after indicator calc ({len(enriched)})")
        except Exception as e:
            print(f"  Error fetching {ticker}: {e}")
    return universe
