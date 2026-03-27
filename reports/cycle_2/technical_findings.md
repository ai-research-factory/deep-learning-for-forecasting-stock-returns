# Cycle 2: Technical Findings

## Objective
Implement real data acquisition from ARF Data API and preprocessing pipeline for the LSTM stock return forecasting model.

## Implementation

### Data Acquisition (src/data.py)
- Fetches daily OHLCV data from ARF Data API (`https://ai.1s.xyz/api/data/ohlcv`)
- 30 liquid Japanese stocks (TOPIX Core30-like universe)
- Local file caching in `data/` directory to avoid repeated API calls
- Period: 5 years of daily data (~1,163 trading days per stock after indicator warm-up)

### Technical Indicators (src/data.py)
10 technical indicators computed from OHLCV:
1. **Return (1d)** — daily close-to-close return
2. **SMA ratios** (5, 10, 20, 60) — close / SMA, captures trend vs mean
3. **RSI (14)** — relative strength index
4. **MACD, Signal, Histogram** — momentum oscillator
5. **Bollinger %B** — position within Bollinger Bands
6. **ATR ratio** — normalized average true range (volatility)
7. **Volume ratio** — current volume / 20-day average

### Feature Engineering (src/features.py)
- Sliding window: 60 trading days of 12 features → shape (60, 12) per sample
- Target: binary classification (next-day return > 0 → 1, else → 0)
- Pooled dataset across all 30 stocks: **33,057 total samples**
- Class balance: 51.7% positive (slight upward bias)
- Normalization: train-set only statistics (mean/std), clipped to [-5, 5]
- Sector IDs assigned for embedding (7 sectors: auto, electronics, finance, trading, telecom_it, pharma, consumer)

### Model (src/model.py)
- 2-layer LSTM (hidden_size=64) + sector embedding (dim=4) + dense layers
- Dropout: 0.3, gradient clipping at 1.0
- Adam optimizer, lr=1e-3, weight_decay=1e-5
- BCEWithLogitsLoss for binary classification
- 30 epochs per fold, batch_size=256

### Walk-Forward Validation (src/pipeline.py)
- 4 walk-forward windows (expanding training window)
- Gap=1 between train/test to prevent leakage
- Transaction costs: 10 bps fee + 5 bps slippage

## Results

| Metric | Value |
|--------|-------|
| Gross Sharpe (avg) | 0.6737 |
| Net Sharpe (avg) | 0.3827 |
| Annual Return | 7.63% |
| Max Drawdown | -88.92% |
| Hit Rate | 51.7% |
| Total Trades | 5,628 |
| Positive Windows | 4/4 |

### Per-Fold Results
| Fold | Train Size | Test Size | Accuracy | Final Loss |
|------|-----------|-----------|----------|------------|
| 1 | 7,272 | 5,667 | 50.94% | 0.6756 |
| 2 | 11,239 | 5,667 | 50.54% | 0.6654 |
| 3 | 15,206 | 5,667 | 51.28% | 0.6742 |
| 4 | 19,173 | 5,667 | 55.32% | 0.6730 |

## Observations

1. **Model learns marginally above random**: Accuracy ranges from 50.5% to 55.3%. The last fold (most training data) performs best, suggesting the model benefits from more data.

2. **High max drawdown**: -88.92% indicates the pooled position-level strategy experiences severe drawdowns. This is expected at this stage since we're using simple long/short positioning without risk management.

3. **All windows positive**: Net Sharpe > 0 in all 4 windows, showing some consistency in signal, though modest.

4. **Transaction costs matter**: Gross Sharpe (0.67) drops to Net Sharpe (0.38) after costs, a ~43% reduction. Position turnover is significant.

5. **Sector embeddings included**: The model uses 7-sector embeddings for the Japanese stock universe.

## What Was Achieved in Cycle 2
- Real data pipeline from ARF API (no synthetic data)
- Full technical indicator suite (12 features)
- Sliding window feature engineering with proper train-only normalization
- LSTM model with sector embeddings
- Walk-forward validation with transaction costs
- Automated metrics generation

## Next Steps (Cycle 3)
- Improve walk-forward validation granularity (more windows, time-based splits)
- Add proper position sizing and risk management to reduce drawdowns
- Compare against naive baselines (buy-and-hold, random)
- Investigate why accuracy is low and whether the model needs architectural tuning
