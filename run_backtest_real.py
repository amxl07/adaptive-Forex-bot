#!/usr/bin/env python3
"""
Run backtest on real EUR/USD data fetched from Yahoo Finance.
"""
import logging
import sys
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(name)-18s | %(levelname)-5s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[logging.StreamHandler(sys.stdout)],
)

from core.strategy import AdaptiveStrategy
from backtest.engine import BacktestEngine, print_report

logger = logging.getLogger('backtest_real')

# Load real data
base = 'data_cache'
logger.info("Loading real EUR/USD data...")

h1 = pd.read_csv(f'{base}/eurusd_h1.csv', index_col=0, parse_dates=True)
h4 = pd.read_csv(f'{base}/eurusd_h4.csv', index_col=0, parse_dates=True)
d1 = pd.read_csv(f'{base}/eurusd_d1.csv', index_col=0, parse_dates=True)

# Normalize all timestamps to UTC and remove timezone info for consistent comparison
for df in [h1, h4, d1]:
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)

# Drop non-OHLCV columns
for col in ['dividends', 'stock splits']:
    for df in [h1, h4, d1]:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

logger.info("H1: %d bars | H4: %d bars | D1: %d bars", len(h1), len(h4), len(d1))
logger.info("Period: %s to %s", h1.index[0], h1.index[-1])
logger.info("Price: %.5f - %.5f", h1['close'].min(), h1['close'].max())

# Create strategy (defaults are now optimized for EUR/USD)
strategy = AdaptiveStrategy()

engine = BacktestEngine(
    strategy=strategy,
    initial_balance=10000,
    risk_per_trade=0.01,       # 1% risk per trade
    spread_pips=1.0,           # Realistic EUR/USD spread
    slippage_pips=0.5,
    tp1_close_pct=0.40,        # 40% at TP1
    tp2_close_pct=0.30,        # 30% at TP2
    breakeven_buffer_pips=5.0, # BE + 5 pips buffer after TP1
    max_daily_drawdown_pct=0.03,
    max_daily_losses=3,
    use_session_filter=True,   # London+NY only
)

logger.info("Running backtest with 4-layer strategy...")
logger.info("  Layer 1: Macro Trend (D1 EMA200 + H4 SuperTrend)")
logger.info("  Layer 2: Adaptive SuperTrend (K-Means factor selection)")
logger.info("  Layer 3: Confirmation (ADX>25 + RSI + MACD + Volume)")
logger.info("  Layer 4: AI Classifier (disabled - no xgboost)")
logger.info("  Partial TPs: 40%% @ 1.5R, 30%% @ 2.5R, 30%% trails")
logger.info("")

result = engine.run(h1, h4_df=h4, daily_df=d1)

# Print full report
print_report(result)

# Additional analysis
if result.trades:
    print("\n--- TRADE DETAILS ---")
    for i, t in enumerate(result.trades):
        entry_str = str(t.entry_time)[:16] if t.entry_time else 'N/A'
        exit_str = str(t.exit_time)[:16] if t.exit_time else 'N/A'
        print(f"  #{i+1:3d} | {entry_str:16} | "
              f"{t.side.upper():5} | Entry={t.entry_price:.5f} | "
              f"Exit={t.exit_price:.5f} | {t.pips:+7.1f} pips | "
              f"${t.pnl:+8.2f} | {t.exit_reason:8} | factor={t.optimal_factor:.2f}")

    # Monthly breakdown
    print("\n--- MONTHLY P&L ---")
    trade_df = pd.DataFrame([{
        'month': str(t.exit_time)[:7] if t.exit_time else 'open',
        'pnl': t.pnl,
        'pips': t.pips,
    } for t in result.trades])
    monthly = trade_df.groupby('month').agg({'pnl': 'sum', 'pips': ['sum', 'count']})
    monthly.columns = ['pnl', 'pips', 'trades']
    for month, row in monthly.iterrows():
        print(f"  {month}: ${row['pnl']:+8.2f} | {row['pips']:+7.1f} pips | {int(row['trades'])} trades")

    # Save equity curve
    result.equity_curve.to_csv(f'{base}/equity_curve.csv')
    logger.info("\nEquity curve saved to %s/equity_curve.csv", base)
