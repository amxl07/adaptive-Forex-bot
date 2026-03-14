#!/usr/bin/env python3
"""
Adaptive Forex Bot — CLI Entry Point

Usage:
    python run.py                    # Dry-run live mode (default)
    python run.py --live             # Live trading (requires MT5)
    python run.py --backtest         # Run backtest on MT5 historical data
    python run.py --backtest --csv data.csv  # Backtest from CSV file
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd


def setup_logging(level: str = 'INFO', log_dir: str = 'logs'):
    """Configure logging to console and file."""
    Path(log_dir).mkdir(exist_ok=True)

    fmt = '%(asctime)s | %(name)-18s | %(levelname)-5s | %(message)s'
    datefmt = '%Y-%m-%d %H:%M:%S'

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        datefmt=datefmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(f'{log_dir}/bot.log', mode='a'),
        ],
    )


def run_live(args):
    """Run the bot in live or dry-run mode."""
    from config import (
        SYMBOL, ENTRY_TIMEFRAME, TREND_TIMEFRAME, MACRO_TIMEFRAME,
        MAGIC_NUMBER, CLASSIFIER_THRESHOLD, TP1_CLOSE_PCT, TP2_CLOSE_PCT,
        RISK_PER_TRADE, MAX_DAILY_DRAWDOWN, MAX_DAILY_LOSSES,
        MAX_OPEN_POSITIONS, MAX_SPREAD_PIPS, SESSION_START, SESSION_END,
        CLASSIFIER_MODEL_PATH,
    )
    from core.bot import AdaptiveForexBot
    from core.strategy import AdaptiveStrategy
    from core.signal_classifier import SignalClassifier
    from data.mt5_connector import MT5Connector
    from data.session_manager import SessionManager
    from risk.position_sizer import PositionSizer
    from risk.risk_manager import RiskManager
    from risk.spread_checker import SpreadChecker

    dry_run = not args.live

    # Initialize components
    connector = MT5Connector()
    strategy = AdaptiveStrategy()
    session_mgr = SessionManager(session_start=SESSION_START, session_end=SESSION_END)
    sizer = PositionSizer(risk_pct=RISK_PER_TRADE)
    risk_mgr = RiskManager(
        max_daily_drawdown_pct=MAX_DAILY_DRAWDOWN,
        max_daily_losses=MAX_DAILY_LOSSES,
        max_open_positions=MAX_OPEN_POSITIONS,
    )
    spread_chk = SpreadChecker(max_spread_pips=MAX_SPREAD_PIPS)

    # Optional classifier
    classifier = None
    model_path = Path(CLASSIFIER_MODEL_PATH)
    if model_path.exists():
        classifier = SignalClassifier(model_path=str(model_path))
        logging.getLogger('run').info("Loaded signal classifier from %s", model_path)

    bot = AdaptiveForexBot(
        symbol=SYMBOL,
        entry_timeframe=ENTRY_TIMEFRAME,
        trend_timeframe=TREND_TIMEFRAME,
        macro_timeframe=MACRO_TIMEFRAME,
        dry_run=dry_run,
        connector=connector,
        strategy=strategy,
        classifier=classifier,
        session_manager=session_mgr,
        position_sizer=sizer,
        risk_manager=risk_mgr,
        spread_checker=spread_chk,
        magic_number=MAGIC_NUMBER,
        classifier_threshold=CLASSIFIER_THRESHOLD,
        tp1_close_pct=TP1_CLOSE_PCT,
        tp2_close_pct=TP2_CLOSE_PCT,
    )

    interval = args.interval * 60  # Convert minutes to seconds
    bot.run(interval_seconds=interval)


def run_backtest(args):
    """Run backtesting."""
    from config import (
        BACKTEST_INITIAL_BALANCE, BACKTEST_SPREAD_PIPS, BACKTEST_SLIPPAGE_PIPS,
        TP1_CLOSE_PCT, TP2_CLOSE_PCT, MAX_DAILY_DRAWDOWN, MAX_DAILY_LOSSES,
        RISK_PER_TRADE,
    )
    from core.strategy import AdaptiveStrategy
    from backtest.engine import BacktestEngine, print_report

    logger = logging.getLogger('run')

    strategy = AdaptiveStrategy()
    engine = BacktestEngine(
        strategy=strategy,
        initial_balance=BACKTEST_INITIAL_BALANCE,
        risk_per_trade=RISK_PER_TRADE,
        spread_pips=BACKTEST_SPREAD_PIPS,
        slippage_pips=BACKTEST_SLIPPAGE_PIPS,
        tp1_close_pct=TP1_CLOSE_PCT,
        tp2_close_pct=TP2_CLOSE_PCT,
        max_daily_drawdown_pct=MAX_DAILY_DRAWDOWN,
        max_daily_losses=MAX_DAILY_LOSSES,
        use_session_filter=not args.no_session_filter,
    )

    # Load data
    if args.csv:
        logger.info("Loading data from CSV: %s", args.csv)
        entry_df = pd.read_csv(args.csv, parse_dates=['time'], index_col='time')
        h4_df = None
        daily_df = None
        logger.info("Loaded %d bars from CSV", len(entry_df))
    else:
        # Fetch from MT5
        logger.info("Fetching historical data from MT5...")
        from data.mt5_connector import MT5Connector
        connector = MT5Connector()
        if not connector.initialize():
            logger.error("Cannot connect to MT5 for backtest data")
            sys.exit(1)

        symbol = args.symbol or 'EURUSD'
        entry_df = connector.get_rates(symbol, 'H1', count=args.bars)
        h4_df = connector.get_rates(symbol, 'H4', count=args.bars // 4 + 100)
        daily_df = connector.get_rates(symbol, 'D1', count=args.bars // 24 + 100)
        connector.shutdown()

        if entry_df is None:
            logger.error("Failed to fetch data from MT5")
            sys.exit(1)

        logger.info("Fetched H1: %d bars | H4: %d bars | D1: %d bars",
                    len(entry_df),
                    len(h4_df) if h4_df is not None else 0,
                    len(daily_df) if daily_df is not None else 0)

    # Run backtest
    logger.info("Running backtest...")
    result = engine.run(entry_df, h4_df=h4_df, daily_df=daily_df, symbol=args.symbol or 'EURUSD')

    # Print report
    print_report(result)

    # Save equity curve
    if args.output:
        result.equity_curve.to_csv(args.output)
        logger.info("Equity curve saved to %s", args.output)

    return result


def main():
    parser = argparse.ArgumentParser(
        description='Adaptive Multi-Layer Trend-Following Forex Bot',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                          # Dry-run (no real trades)
  python run.py --live                   # Live trading on MT5
  python run.py --backtest --bars 5000   # Backtest with 5000 H1 bars from MT5
  python run.py --backtest --csv h1.csv  # Backtest from CSV file
  python run.py --backtest --output eq.csv  # Save equity curve
        """,
    )

    # Mode
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--live', action='store_true', help='Live trading mode (default: dry-run)')
    mode.add_argument('--backtest', action='store_true', help='Backtest mode')

    # Common
    parser.add_argument('--symbol', default='EURUSD', help='Trading symbol (default: EURUSD)')
    parser.add_argument('--log-level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])

    # Live-mode options
    parser.add_argument('--interval', type=int, default=60,
                        help='Trading cycle interval in minutes (default: 60)')

    # Backtest options
    parser.add_argument('--csv', type=str, help='Path to CSV file with H1 OHLCV data')
    parser.add_argument('--bars', type=int, default=5000, help='Number of H1 bars to fetch (default: 5000)')
    parser.add_argument('--output', type=str, help='Path to save equity curve CSV')
    parser.add_argument('--no-session-filter', action='store_true',
                        help='Disable session filtering in backtest')

    args = parser.parse_args()
    setup_logging(level=args.log_level)

    if args.backtest:
        run_backtest(args)
    else:
        run_live(args)


if __name__ == '__main__':
    main()
