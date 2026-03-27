# Open Questions

## Data
- ARF Data API provides ~5 years of daily data for Japanese stocks (~1,220 raw rows). After technical indicator warm-up (60-day window for longest SMA), ~1,163 usable rows remain per stock. The paper used 90 S&P 500 stocks; we use 30 Japanese stocks due to API availability — a smaller universe.
- No TOPIX Core30 preset exists in the API; we manually selected 30 liquid Japanese stocks from sector presets.

## Model
- The paper's exact architecture details (hidden sizes, number of layers, learning rate schedule) are not fully specified. We used LSTM(64, 2 layers) + Dense(32) as a reasonable default.
- The paper uses regression for return forecasting; we use classification (return sign) as recommended in the design brief for stability. This is a deliberate deviation.

## Evaluation
- Max drawdown of -88.92% is unrealistically large — this is because we compute position-level returns for a pooled cross-sectional model without proper portfolio-level aggregation. Cycle 3 should implement proper daily portfolio returns.
- Walk-forward windows are sample-based (not calendar-based). With a pooled dataset, a single "window" contains multiple stocks' data mixed together. Time-based splitting per stock would be more rigorous.

## CLAUDE.md Ambiguities
- Cycle 2 generic task says "実データの取得と前処理を追加" but also references that Cycle 1 should have the core algorithm. Since Cycle 1 was never implemented, we included the LSTM model implementation in Cycle 2 alongside the data pipeline.
- The `metrics.json` output path in CLAUDE.md says `reports/cycle_2/` for the current cycle.
