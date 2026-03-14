"""
Complete backtesting engine with spread/slippage simulation,
partial take profits, trailing stops, and walk-forward periods.
"""
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd

from core.strategy import AdaptiveStrategy, Signal
from core import indicators as ind

logger = logging.getLogger('backtest')


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: Optional[pd.Timestamp]
    side: str  # 'long' | 'short'
    entry_price: float
    exit_price: float = 0.0
    lots: float = 0.01
    sl_price: float = 0.0
    tp1_price: float = 0.0
    tp2_price: float = 0.0
    sl_pips: float = 0.0
    pips: float = 0.0
    pnl: float = 0.0
    exit_reason: str = ''  # 'tp1', 'tp2', 'sl', 'trailing', 'signal', 'end'
    optimal_factor: float = 0.0
    confidence: float = 0.0


@dataclass
class BacktestResult:
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    total_return: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    total_pips: float = 0.0
    total_trades: int = 0
    avg_win_pips: float = 0.0
    avg_loss_pips: float = 0.0


class BacktestEngine:
    """
    Full-featured backtester for the Adaptive Strategy.

    Simulates:
        - Multi-timeframe signal generation
        - Spread and slippage costs
        - Partial take profits (TP1/TP2)
        - Chandelier trailing stop for remaining position
        - Daily drawdown limits
        - Session filtering
    """

    def __init__(
        self,
        strategy: Optional[AdaptiveStrategy] = None,
        initial_balance: float = 10000,
        risk_per_trade: float = 0.01,
        spread_pips: float = 1.0,
        slippage_pips: float = 0.5,
        pip_size: float = 0.0001,
        pip_value_per_lot: float = 10.0,
        tp1_close_pct: float = 0.40,
        tp2_close_pct: float = 0.30,
        breakeven_buffer_pips: float = 5.0,
        max_daily_drawdown_pct: float = 0.03,
        max_daily_losses: int = 3,
        use_session_filter: bool = True,
    ):
        self.strategy = strategy or AdaptiveStrategy()
        self.initial_balance = initial_balance
        self.risk_per_trade = risk_per_trade
        self.spread_pips = spread_pips
        self.slippage_pips = slippage_pips
        self.pip_size = pip_size
        self.pip_value = pip_value_per_lot
        self.tp1_close_pct = tp1_close_pct
        self.tp2_close_pct = tp2_close_pct
        self.be_buffer_pips = breakeven_buffer_pips
        self.max_daily_dd_pct = max_daily_drawdown_pct
        self.max_daily_losses = max_daily_losses
        self.use_session_filter = use_session_filter

    def _lot_size(self, balance: float, sl_pips: float) -> float:
        """Calculate lot size from risk percentage."""
        risk_amt = balance * self.risk_per_trade
        if sl_pips <= 0:
            return 0.01
        lots = risk_amt / (sl_pips * self.pip_value)
        return round(min(max(lots, 0.01), 10) * 100) / 100

    def _is_trading_session(self, dt) -> bool:
        """Check if timestamp is during London+NY sessions (08:00-22:00 UTC)."""
        if not self.use_session_filter:
            return True
        if hasattr(dt, 'hour'):
            return 8 <= dt.hour < 22
        return True

    def run(
        self,
        entry_df: pd.DataFrame,
        h4_df: Optional[pd.DataFrame] = None,
        daily_df: Optional[pd.DataFrame] = None,
        symbol: str = 'EURUSD',
    ) -> BacktestResult:
        """
        Run full backtest on historical data.

        Args:
            entry_df: H1 OHLCV data with datetime index
            h4_df: H4 data for trend confirmation
            daily_df: Daily data for macro trend
            symbol: Trading symbol

        Returns:
            BacktestResult with trades, equity curve, and metrics
        """
        if entry_df is None or len(entry_df) < 300:
            logger.error("Insufficient entry data: need 300+ bars")
            return BacktestResult()

        # Ensure indicators are pre-computed on full datasets
        entry_df = entry_df.copy()

        balance = self.initial_balance
        equity = [balance]
        equity_times = [entry_df.index[0]]
        trades: List[Trade] = []
        position = None  # Active position dict

        # Daily tracking
        current_day = None
        day_start_balance = balance
        daily_losses = 0
        blocked_today = False

        # Minimum lookback for strategy
        min_lookback = max(250, self.strategy.perf_lookback + 50)

        total_bars = len(entry_df)
        log_interval = max(1, total_bars // 20)

        for i in range(min_lookback, total_bars):
            bar = entry_df.iloc[i]
            bar_time = entry_df.index[i]
            high, low, close = bar['high'], bar['low'], bar['close']

            # Daily reset
            bar_date = bar_time.date() if hasattr(bar_time, 'date') else None
            if bar_date and bar_date != current_day:
                current_day = bar_date
                day_start_balance = balance
                daily_losses = 0
                blocked_today = False

            # Progress logging
            if (i - min_lookback) % log_interval == 0:
                pct = (i - min_lookback) / (total_bars - min_lookback) * 100
                logger.info("Backtest progress: %.0f%% | Bar %d/%d | Balance: $%.2f",
                            pct, i, total_bars, balance)

            # Spread for this bar
            spread = self.spread_pips + self.slippage_pips

            # ---- Check exits for open position ----
            if position is not None:
                exit_price = None
                exit_reason = None

                if position['side'] == 'long':
                    # SL hit
                    if low <= position['sl_price']:
                        exit_price = position['sl_price']
                        exit_reason = 'sl'
                    # TP1 hit (if not yet hit)
                    elif not position.get('tp1_hit') and high >= position['tp1_price']:
                        # Partial close at TP1
                        tp1_pips = (position['tp1_price'] - position['entry_price']) / self.pip_size
                        tp1_lots = position['lots'] * self.tp1_close_pct
                        tp1_pnl = tp1_pips * self.pip_value * tp1_lots
                        balance += tp1_pnl
                        position['tp1_hit'] = True
                        position['remaining_lots'] = position['lots'] * (1 - self.tp1_close_pct)
                        # Move SL to breakeven + buffer
                        position['sl_price'] = position['entry_price'] + self.be_buffer_pips * self.pip_size
                        logger.debug("TP1 hit @ %.5f, partial close %.2f lots, +$%.2f",
                                     position['tp1_price'], tp1_lots, tp1_pnl)
                        trades.append(Trade(
                            entry_time=position['entry_time'], exit_time=bar_time,
                            side='long', entry_price=position['entry_price'],
                            exit_price=position['tp1_price'], lots=tp1_lots,
                            sl_pips=position['sl_pips'], pips=tp1_pips, pnl=tp1_pnl,
                            exit_reason='tp1', optimal_factor=position.get('factor', 0),
                            confidence=position.get('confidence', 0),
                        ))
                    # TP2 hit
                    elif position.get('tp1_hit') and not position.get('tp2_hit') and high >= position['tp2_price']:
                        tp2_lots = position['lots'] * self.tp2_close_pct
                        tp2_pips = (position['tp2_price'] - position['entry_price']) / self.pip_size
                        tp2_pnl = tp2_pips * self.pip_value * tp2_lots
                        balance += tp2_pnl
                        position['tp2_hit'] = True
                        position['remaining_lots'] = position['lots'] * (1 - self.tp1_close_pct - self.tp2_close_pct)
                        trades.append(Trade(
                            entry_time=position['entry_time'], exit_time=bar_time,
                            side='long', entry_price=position['entry_price'],
                            exit_price=position['tp2_price'], lots=tp2_lots,
                            sl_pips=position['sl_pips'], pips=tp2_pips, pnl=tp2_pnl,
                            exit_reason='tp2', optimal_factor=position.get('factor', 0),
                            confidence=position.get('confidence', 0),
                        ))
                    # Chandelier trailing stop (for remaining after TP2)
                    elif position.get('tp2_hit'):
                        chand = ind.chandelier_exit(
                            entry_df['high'].iloc[max(0, i-30):i+1],
                            entry_df['low'].iloc[max(0, i-30):i+1],
                            entry_df['close'].iloc[max(0, i-30):i+1],
                        )
                        trail_sl = chand['long_stop'].iloc[-1]
                        if not np.isnan(trail_sl) and trail_sl > position['sl_price']:
                            position['sl_price'] = trail_sl
                        if low <= position['sl_price']:
                            exit_price = position['sl_price']
                            exit_reason = 'trailing'

                else:  # short
                    if high >= position['sl_price']:
                        exit_price = position['sl_price']
                        exit_reason = 'sl'
                    elif not position.get('tp1_hit') and low <= position['tp1_price']:
                        tp1_pips = (position['entry_price'] - position['tp1_price']) / self.pip_size
                        tp1_lots = position['lots'] * self.tp1_close_pct
                        tp1_pnl = tp1_pips * self.pip_value * tp1_lots
                        balance += tp1_pnl
                        position['tp1_hit'] = True
                        position['remaining_lots'] = position['lots'] * (1 - self.tp1_close_pct)
                        # Move SL to breakeven + buffer
                        position['sl_price'] = position['entry_price'] - self.be_buffer_pips * self.pip_size
                        trades.append(Trade(
                            entry_time=position['entry_time'], exit_time=bar_time,
                            side='short', entry_price=position['entry_price'],
                            exit_price=position['tp1_price'], lots=tp1_lots,
                            sl_pips=position['sl_pips'], pips=tp1_pips, pnl=tp1_pnl,
                            exit_reason='tp1', optimal_factor=position.get('factor', 0),
                            confidence=position.get('confidence', 0),
                        ))
                    elif position.get('tp1_hit') and not position.get('tp2_hit') and low <= position['tp2_price']:
                        tp2_lots = position['lots'] * self.tp2_close_pct
                        tp2_pips = (position['entry_price'] - position['tp2_price']) / self.pip_size
                        tp2_pnl = tp2_pips * self.pip_value * tp2_lots
                        balance += tp2_pnl
                        position['tp2_hit'] = True
                        position['remaining_lots'] = position['lots'] * (1 - self.tp1_close_pct - self.tp2_close_pct)
                        trades.append(Trade(
                            entry_time=position['entry_time'], exit_time=bar_time,
                            side='short', entry_price=position['entry_price'],
                            exit_price=position['tp2_price'], lots=tp2_lots,
                            sl_pips=position['sl_pips'], pips=tp2_pips, pnl=tp2_pnl,
                            exit_reason='tp2', optimal_factor=position.get('factor', 0),
                            confidence=position.get('confidence', 0),
                        ))
                    elif position.get('tp2_hit'):
                        chand = ind.chandelier_exit(
                            entry_df['high'].iloc[max(0, i-30):i+1],
                            entry_df['low'].iloc[max(0, i-30):i+1],
                            entry_df['close'].iloc[max(0, i-30):i+1],
                        )
                        trail_sl = chand['short_stop'].iloc[-1]
                        if not np.isnan(trail_sl) and trail_sl < position['sl_price']:
                            position['sl_price'] = trail_sl
                        if high >= position['sl_price']:
                            exit_price = position['sl_price']
                            exit_reason = 'trailing'

                # Full close
                if exit_price is not None:
                    remaining = position.get('remaining_lots', position['lots'])
                    if position['side'] == 'long':
                        pips = (exit_price - position['entry_price']) / self.pip_size
                    else:
                        pips = (position['entry_price'] - exit_price) / self.pip_size
                    pnl = pips * self.pip_value * remaining
                    balance += pnl

                    trades.append(Trade(
                        entry_time=position['entry_time'], exit_time=bar_time,
                        side=position['side'], entry_price=position['entry_price'],
                        exit_price=exit_price, lots=remaining,
                        sl_pips=position['sl_pips'], pips=pips, pnl=pnl,
                        exit_reason=exit_reason, optimal_factor=position.get('factor', 0),
                        confidence=position.get('confidence', 0),
                    ))

                    if pnl < 0:
                        daily_losses += 1

                    # Daily drawdown check
                    dd = day_start_balance - balance
                    if dd > 0 and day_start_balance > 0:
                        if dd / day_start_balance >= self.max_daily_dd_pct:
                            blocked_today = True
                    if daily_losses >= self.max_daily_losses:
                        blocked_today = True

                    position = None

            # ---- Check entries ----
            if position is None and not blocked_today:
                if not self._is_trading_session(bar_time):
                    equity.append(balance)
                    equity_times.append(bar_time)
                    continue

                sub_entry = entry_df.iloc[max(0, i - 500):i + 1]

                # Align H4/Daily data
                tf_h4 = None
                if h4_df is not None:
                    tf_h4 = h4_df[h4_df.index <= bar_time].tail(300)
                    if len(tf_h4) < 201:
                        tf_h4 = None

                tf_daily = None
                if daily_df is not None:
                    tf_daily = daily_df[daily_df.index <= bar_time].tail(300)
                    if len(tf_daily) < 201:
                        tf_daily = None

                signal, metadata = self.strategy.generate_signal(
                    entry_df=sub_entry,
                    h4_df=tf_h4,
                    daily_df=tf_daily,
                )

                if signal != Signal.NONE and metadata:
                    sl_pips = metadata['sl_pips']
                    lots = self._lot_size(balance, sl_pips)

                    if lots >= 0.01:
                        # Adjust entry for spread
                        if signal == Signal.LONG:
                            entry_price = close + spread * self.pip_size
                        else:
                            entry_price = close - spread * self.pip_size

                        # Recalculate SL/TP from adjusted entry
                        levels = self.strategy.calculate_sl_tp(sub_entry, signal, entry_price, self.pip_size)

                        position = {
                            'side': 'long' if signal == Signal.LONG else 'short',
                            'entry_price': entry_price,
                            'entry_time': bar_time,
                            'lots': lots,
                            'sl_price': levels['sl_price'],
                            'tp1_price': levels['tp1_price'],
                            'tp2_price': levels['tp2_price'],
                            'sl_pips': levels['sl_pips'],
                            'tp1_hit': False,
                            'tp2_hit': False,
                            'remaining_lots': lots,
                            'factor': metadata.get('optimal_factor', 0),
                            'confidence': metadata.get('confidence', 0),
                        }

            equity.append(balance)
            equity_times.append(bar_time)

        # Close open position at end
        if position is not None:
            last_close = entry_df['close'].iloc[-1]
            remaining = position.get('remaining_lots', position['lots'])
            if position['side'] == 'long':
                pips = (last_close - position['entry_price']) / self.pip_size
            else:
                pips = (position['entry_price'] - last_close) / self.pip_size
            pnl = pips * self.pip_value * remaining
            balance += pnl
            trades.append(Trade(
                entry_time=position['entry_time'], exit_time=entry_df.index[-1],
                side=position['side'], entry_price=position['entry_price'],
                exit_price=last_close, lots=remaining,
                sl_pips=position['sl_pips'], pips=pips, pnl=pnl, exit_reason='end',
            ))

        return self._compile_results(trades, equity, equity_times, balance)

    def _compile_results(self, trades, equity, times, final_balance) -> BacktestResult:
        """Calculate performance metrics."""
        equity_series = pd.Series(equity, index=times)

        wins = [t for t in trades if t.pnl > 0]
        losses = [t for t in trades if t.pnl <= 0]
        total_return = (final_balance - self.initial_balance) / self.initial_balance

        win_rate = len(wins) / len(trades) * 100 if trades else 0
        gross_profit = sum(t.pnl for t in wins)
        gross_loss = abs(sum(t.pnl for t in losses))
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else (gross_profit or 0)

        # Max drawdown
        cum = equity_series
        roll_max = cum.cummax()
        drawdown = (cum - roll_max) / roll_max
        max_dd = float(drawdown.min()) if len(drawdown) else 0

        # Sharpe ratio (annualized)
        returns = equity_series.pct_change().dropna()
        sharpe = 0.0
        if len(returns) > 1 and returns.std() > 0:
            sharpe = float(returns.mean() / returns.std() * np.sqrt(252 * 24))

        total_pips = sum(t.pips for t in trades)
        avg_win = np.mean([t.pips for t in wins]) if wins else 0
        avg_loss = np.mean([abs(t.pips) for t in losses]) if losses else 0

        return BacktestResult(
            trades=trades,
            equity_curve=equity_series,
            total_return=total_return,
            win_rate=win_rate,
            profit_factor=profit_factor,
            max_drawdown=max_dd,
            sharpe_ratio=sharpe,
            total_pips=total_pips,
            total_trades=len(trades),
            avg_win_pips=avg_win,
            avg_loss_pips=avg_loss,
        )


def print_report(result: BacktestResult):
    """Print formatted backtest report."""
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Total Trades:      {result.total_trades}")
    print(f"Win Rate:          {result.win_rate:.1f}%")
    print(f"Profit Factor:     {result.profit_factor:.2f}")
    print(f"Total Return:      {result.total_return * 100:.1f}%")
    print(f"Total Pips:        {result.total_pips:.1f}")
    print(f"Max Drawdown:      {result.max_drawdown * 100:.1f}%")
    print(f"Sharpe Ratio:      {result.sharpe_ratio:.2f}")
    print(f"Avg Win (pips):    {result.avg_win_pips:.1f}")
    print(f"Avg Loss (pips):   {result.avg_loss_pips:.1f}")

    if result.trades:
        exit_reasons = {}
        for t in result.trades:
            exit_reasons[t.exit_reason] = exit_reasons.get(t.exit_reason, 0) + 1
        print(f"\nExit Reasons:")
        for reason, count in sorted(exit_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")

    print("=" * 60)
