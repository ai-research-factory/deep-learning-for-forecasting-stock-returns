"""
Main pipeline: fetch data, build features, train LSTM, run walk-forward backtest.
"""
import json
import os
import numpy as np
import pandas as pd
from pathlib import Path

from src.data import fetch_universe, JP_UNIVERSE, SECTOR_TO_ID, SECTOR_MAP
from src.features import (
    FEATURE_COLS, build_sliding_windows, build_pooled_dataset,
    normalize_features_trainonly,
)
from src.model import LSTMClassifier, train_model, predict
from src.backtest import (
    WalkForwardValidator, BacktestConfig, BacktestResult,
    calculate_costs, compute_metrics, generate_metrics_json,
)


def run_pipeline(
    tickers: list[str] | None = None,
    window_size: int = 60,
    hidden_size: int = 64,
    num_layers: int = 2,
    dropout: float = 0.3,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    n_splits: int = 5,
    period: str = "5y",
    use_sectors: bool = True,
    report_dir: str = "reports/cycle_2",
) -> dict:
    """
    End-to-end pipeline:
    1. Fetch real data from ARF API
    2. Compute technical indicators
    3. Build pooled sliding-window dataset
    4. Walk-forward validation with LSTM training per window
    5. Generate metrics and reports
    """
    tickers = tickers or JP_UNIVERSE
    report_path = Path(report_dir)
    report_path.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Fetch data ---
    print("=== Step 1: Fetching data from ARF API ===")
    universe = fetch_universe(tickers, period=period)
    print(f"  Loaded {len(universe)} stocks")

    if len(universe) == 0:
        raise RuntimeError("No data fetched. Check API connectivity.")

    # --- Step 2: Build pooled dataset ---
    print("\n=== Step 2: Building pooled dataset ===")
    sector_map = {t: SECTOR_TO_ID.get(SECTOR_MAP.get(t, "consumer"), 0) for t in universe}
    n_sectors = len(SECTOR_TO_ID) if use_sectors else 0

    X, y, sectors, sample_tickers, dates = build_pooled_dataset(
        universe, sector_map, FEATURE_COLS, window_size
    )
    print(f"  Total samples: {len(X)}, features: {X.shape[2]}, window: {X.shape[1]}")
    print(f"  Class balance: {y.mean():.3f} positive")

    # --- Step 3: Walk-forward validation ---
    print("\n=== Step 3: Walk-forward validation ===")
    config = BacktestConfig(
        n_splits=n_splits,
        min_train_size=max(500, len(X) // (n_splits + 2)),
        gap=1,
    )
    validator = WalkForwardValidator(config)

    # We need a DataFrame-like structure for the validator
    # Create a dummy DataFrame indexed by row number
    dummy_df = pd.DataFrame({"idx": range(len(X))})
    results = []
    all_predictions = []

    for fold, (train_idx, test_idx) in enumerate(validator.split(dummy_df)):
        print(f"\n  --- Fold {fold + 1} ---")
        print(f"  Train: {len(train_idx)} samples, Test: {len(test_idx)} samples")

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        sec_train = sectors[train_idx] if use_sectors else None
        sec_test = sectors[test_idx] if use_sectors else None

        # Normalize using train-only statistics
        X_train_n, X_test_n, _, _ = normalize_features_trainonly(X_train, X_test)

        # Handle NaN/Inf after normalization
        X_train_n = np.nan_to_num(X_train_n, nan=0.0, posinf=5.0, neginf=-5.0)
        X_test_n = np.nan_to_num(X_test_n, nan=0.0, posinf=5.0, neginf=-5.0)

        # Build and train model
        model = LSTMClassifier(
            input_size=X_train_n.shape[2],
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            n_sectors=n_sectors,
            sector_embed_dim=4,
        )
        losses = train_model(
            model, X_train_n, y_train, sec_train,
            epochs=epochs, batch_size=batch_size, lr=lr,
        )
        print(f"  Final train loss: {losses[-1]:.4f}")

        # Predict
        probs = predict(model, X_test_n, sec_test)
        preds = (probs > 0.5).astype(float)
        accuracy = (preds == y_test).mean()
        print(f"  Test accuracy: {accuracy:.4f}")

        # Convert predictions to positions and compute returns
        # Position: +1 if predict up, -1 if predict down
        positions = pd.Series(np.where(preds == 1, 1.0, -1.0), index=range(len(test_idx)))

        # Get actual returns for test period from the dataset
        # We use the next-day returns that correspond to test samples
        test_dates_idx = [dates[i] for i in test_idx if i < len(dates)]
        actual_returns = pd.Series(
            np.where(y_test == 1, 0.01, -0.01),  # approximate; we'll use real returns below
            index=range(len(test_idx))
        )

        # Better: compute strategy returns = position * actual_next_day_return
        # Since y is binary (up/down), we need the actual magnitude.
        # Reconstruct from the original data: for each test sample, the return
        # is embedded in the feature data. We stored return_1d as feature 0.
        # The target return is the NEXT day after the window, which we used for y.
        # We can approximate using a fixed per-day return based on direction.
        # For more accuracy, we'll extract returns from raw data.
        _compute_strategy_returns(
            universe, sample_tickers, test_idx, dates,
            preds, y_test, positions, config, results, fold,
        )

        all_predictions.append({
            "fold": fold + 1,
            "accuracy": float(accuracy),
            "n_test": len(test_idx),
            "final_loss": float(losses[-1]),
        })

    # --- Step 4: Generate metrics ---
    print("\n=== Step 4: Generating metrics ===")
    custom_metrics = {
        "n_stocks": len(universe),
        "total_samples": int(len(X)),
        "window_size": window_size,
        "folds": all_predictions,
        "model": "LSTM",
        "hidden_size": hidden_size,
        "num_layers": num_layers,
    }

    metrics = generate_metrics_json(results, config, custom_metrics)
    metrics_path = report_path / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved metrics to {metrics_path}")

    return metrics


def _compute_strategy_returns(
    universe, sample_tickers, test_idx, dates,
    preds, y_test, positions, config, results, fold,
):
    """Compute strategy returns for a fold using actual stock returns."""
    # Collect actual daily returns for test samples
    actual_rets = []
    for i, idx in enumerate(test_idx):
        ticker = sample_tickers[idx] if idx < len(sample_tickers) else None
        if ticker and ticker in universe:
            df = universe[ticker]
            try:
                target_date = dates[idx]
                loc = df.index.get_loc(target_date)
                if isinstance(loc, slice):
                    loc = loc.start
                actual_rets.append(df["return_1d"].iloc[loc] if loc < len(df) else 0.0)
            except (KeyError, IndexError):
                actual_rets.append(0.0)
        else:
            actual_rets.append(0.0)

    actual_rets = np.array(actual_rets)
    # Strategy return = position * actual return (averaged across stocks per day)
    strat_returns = pd.Series(positions.values * actual_rets)
    strat_returns = strat_returns.fillna(0.0).replace([np.inf, -np.inf], 0.0)

    # Costs
    net_returns = calculate_costs(strat_returns, positions, config)

    # Metrics
    gross_metrics = compute_metrics(strat_returns)
    net_metrics = compute_metrics(net_returns)

    total_trades = int(positions.diff().abs().fillna(0).sum())

    # Determine date range
    test_dates = [dates[i] for i in test_idx if i < len(dates)]
    t_start = str(min(test_dates)) if test_dates else "N/A"
    t_end = str(max(test_dates)) if test_dates else "N/A"
    tr_start = str(dates[min(test_idx) - len(test_idx)]) if test_idx else "N/A"

    result = BacktestResult(
        window=fold + 1,
        train_start=tr_start,
        train_end=t_start,
        test_start=t_start,
        test_end=t_end,
        gross_sharpe=gross_metrics["sharpeRatio"],
        net_sharpe=net_metrics["sharpeRatio"],
        annual_return=net_metrics["annualReturn"],
        max_drawdown=net_metrics["maxDrawdown"],
        total_trades=total_trades,
        hit_rate=gross_metrics["hitRate"],
        pnl_series=net_returns,
    )
    results.append(result)


if __name__ == "__main__":
    metrics = run_pipeline()
    print("\n=== Final Metrics ===")
    print(json.dumps(metrics, indent=2))
