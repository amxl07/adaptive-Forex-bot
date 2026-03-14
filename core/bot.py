"""
Main Bot Orchestrator: ties strategy, risk, data, and execution together.
Handles the main trading loop, position management, and partial take profits.
"""
import time
import logging
from typing import Optional, List, Dict
from datetime import datetime, timezone

from .strategy import AdaptiveStrategy, Signal

try:
    from .signal_classifier import SignalClassifier
except Exception:
    SignalClassifier = None

logger = logging.getLogger('bot')


class AdaptiveForexBot:
    """
    Adaptive multi-layer trend-following bot for EUR/USD on MetaTrader 5.

    Features:
        - Multi-timeframe trend confirmation (Daily/H4/H1)
        - Adaptive SuperTrend with K-Means factor optimization
        - ADX + RSI + MACD + Volume confirmation gate
        - Optional XGBoost signal classifier
        - Partial take profit (40% at TP1, 30% at TP2, 30% trails)
        - Chandelier trailing stop for runners
        - Dynamic ATR-based position sizing
        - Session, spread, and daily risk filters
    """

    def __init__(
        self,
        symbol: str = 'EURUSD',
        entry_timeframe: str = 'H1',
        trend_timeframe: str = 'H4',
        macro_timeframe: str = 'D1',
        dry_run: bool = True,
        # Injected dependencies
        connector=None,
        strategy: Optional[AdaptiveStrategy] = None,
        classifier: Optional[SignalClassifier] = None,
        session_manager=None,
        position_sizer=None,
        risk_manager=None,
        spread_checker=None,
        # Config overrides
        magic_number: int = 777888,
        classifier_threshold: float = 0.65,
        tp1_close_pct: float = 0.40,
        tp2_close_pct: float = 0.30,
    ):
        self.symbol = symbol
        self.entry_tf = entry_timeframe
        self.trend_tf = trend_timeframe
        self.macro_tf = macro_timeframe
        self.dry_run = dry_run
        self.magic = magic_number
        self.classifier_threshold = classifier_threshold
        self.tp1_close_pct = tp1_close_pct
        self.tp2_close_pct = tp2_close_pct

        # Components
        self.connector = connector
        self.strategy = strategy or AdaptiveStrategy()
        self.classifier = classifier
        self.session_mgr = session_manager
        self.sizer = position_sizer
        self.risk_mgr = risk_manager
        self.spread_chk = spread_checker

        # State
        self._active_trades: List[Dict] = []
        self._trade_history: List[Dict] = []

    # ------------------------------------------------------------------
    # Data fetching
    # ------------------------------------------------------------------

    def _fetch_data(self, timeframe: str, count: int = 500) -> Optional['pd.DataFrame']:
        """Fetch OHLCV data from MT5."""
        if self.connector is None:
            logger.warning("No connector — cannot fetch data")
            return None
        df = self.connector.get_rates(self.symbol, timeframe, count)
        if df is None or len(df) < 50:
            logger.warning("Insufficient data for %s %s", self.symbol, timeframe)
            return None
        return df

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _get_open_positions(self) -> list:
        """Get open positions for this bot's symbol and magic number."""
        if self.connector is None:
            return []
        return self.connector.get_positions(symbol=self.symbol, magic=self.magic)

    def _manage_trailing_stops(self, entry_df):
        """Update trailing stops on existing positions using Chandelier Exit."""
        if self.connector is None:
            return

        positions = self._get_open_positions()
        if not positions:
            return

        from . import indicators as ind
        chand = ind.chandelier_exit(entry_df['high'], entry_df['low'], entry_df['close'])
        long_stop = chand['long_stop'].iloc[-1]
        short_stop = chand['short_stop'].iloc[-1]

        for pos in positions:
            try:
                is_buy = pos.type == 0  # ORDER_TYPE_BUY = 0
                current_price = entry_df['close'].iloc[-1]

                if is_buy:
                    # Only tighten SL (move up)
                    if long_stop > pos.sl and long_stop < current_price:
                        self.connector.modify_position(pos.ticket, sl=long_stop, symbol=self.symbol)
                        logger.info("Trailing stop updated for BUY #%d: SL=%.5f", pos.ticket, long_stop)
                else:
                    # Only tighten SL (move down)
                    if short_stop < pos.sl and short_stop > current_price:
                        self.connector.modify_position(pos.ticket, sl=short_stop, symbol=self.symbol)
                        logger.info("Trailing stop updated for SELL #%d: SL=%.5f", pos.ticket, short_stop)
            except Exception as e:
                logger.error("Error updating trailing stop for #%d: %s",
                             getattr(pos, 'ticket', 0), e)

    def _execute_entry(self, signal: Signal, metadata: Dict) -> bool:
        """Execute a new trade entry."""
        entry_price = metadata['entry_price']
        sl_price = metadata['sl_price']
        sl_pips = metadata['sl_pips']
        tp1_price = metadata['tp1_price']

        # Calculate position size
        balance = 10000
        sym_info = None
        if self.connector:
            acc = self.connector.account_info()
            if acc:
                balance = acc['balance']
            sym_info = self.connector.symbol_info(self.symbol)

        confidence = metadata.get('confidence', 0.5)
        if self.sizer:
            lots = self.sizer.calculate_lots(balance, sl_pips, sym_info, confidence)
        else:
            lots = 0.01

        if lots <= 0:
            logger.warning("Position size is 0, skipping trade")
            return False

        order_type = 'BUY' if signal == Signal.LONG else 'SELL'

        if self.dry_run:
            logger.info(
                "[DRY-RUN] %s %.2f lots %s @ %.5f | SL=%.5f | TP1=%.5f",
                order_type, lots, self.symbol, entry_price, sl_price, tp1_price
            )
            self._active_trades.append({
                'signal': signal, 'lots': lots, 'entry_price': entry_price,
                'sl': sl_price, 'tp1': tp1_price, 'tp2': metadata['tp2_price'],
                'time': datetime.now(timezone.utc), 'dry_run': True,
            })
            return True

        # Live execution — place order with TP1 as initial target
        ticket = self.connector.place_order(
            symbol=self.symbol,
            order_type=order_type,
            volume=lots,
            price=entry_price,
            sl=sl_price,
            tp=tp1_price,
            magic=self.magic,
        )

        if ticket:
            logger.info("Order filled: #%d %s %.2f lots @ %.5f", ticket, order_type, lots, entry_price)
            self._active_trades.append({
                'ticket': ticket, 'signal': signal, 'lots': lots,
                'entry_price': entry_price, 'sl': sl_price,
                'tp1': tp1_price, 'tp2': metadata['tp2_price'],
                'time': datetime.now(timezone.utc),
                'tp1_hit': False, 'tp2_hit': False,
            })
            return True
        else:
            logger.error("Order execution failed for %s", order_type)
            return False

    # ------------------------------------------------------------------
    # Main cycle
    # ------------------------------------------------------------------

    def run_cycle(self):
        """Execute one trading cycle: check signals, manage positions."""
        # Check daily risk limits
        if self.risk_mgr:
            balance = 10000
            if self.connector:
                acc = self.connector.account_info()
                if acc:
                    balance = acc['balance']
            self.risk_mgr.check_new_day(balance)

            open_count = len(self._get_open_positions())
            can_trade, reason = self.risk_mgr.can_trade(balance, open_count)
            if not can_trade:
                logger.info("Risk manager blocked: %s", reason)
                return

        # Check session filter
        if self.session_mgr and not self.session_mgr.can_trade():
            session = self.session_mgr.current_session()
            logger.debug("Outside trading session (%s), skipping", session)
            return

        # Fetch data for all timeframes
        entry_df = self._fetch_data(self.entry_tf, count=500)
        h4_df = self._fetch_data(self.trend_tf, count=300)
        daily_df = self._fetch_data(self.macro_tf, count=300)

        if entry_df is None:
            return

        # Manage trailing stops on existing positions
        self._manage_trailing_stops(entry_df)

        # Check spread
        if self.spread_chk:
            if self.connector:
                self.spread_chk.set_spread_provider(self.connector.spread_pips)
            if not self.spread_chk.is_acceptable(self.symbol):
                return

        # Generate signal through 4-layer pipeline
        signal, metadata = self.strategy.generate_signal(
            entry_df=entry_df,
            h4_df=h4_df,
            daily_df=daily_df,
            classifier=self.classifier,
            classifier_threshold=self.classifier_threshold,
        )

        if signal != Signal.NONE and metadata:
            session = self.session_mgr.current_session() if self.session_mgr else "N/A"
            logger.info("[%s] Signal: %s | Macro=%d | Factor=%.2f | Confidence=%.2f",
                        session,
                        "LONG" if signal == Signal.LONG else "SHORT",
                        metadata['macro_trend'], metadata['optimal_factor'],
                        metadata['confidence'])
            self._execute_entry(signal, metadata)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, interval_seconds: int = 3600):
        """Run the bot in a continuous loop."""
        logger.info("=" * 60)
        logger.info("Adaptive Forex Bot starting")
        logger.info("Symbol: %s | Entry TF: %s | Trend TF: %s | Macro TF: %s",
                     self.symbol, self.entry_tf, self.trend_tf, self.macro_tf)
        logger.info("Dry run: %s | Magic: %d", self.dry_run, self.magic)
        logger.info("=" * 60)

        # Connect to MT5
        if self.connector and not self.dry_run:
            if not self.connector.initialize():
                logger.error("Failed to connect to MT5")
                return

        try:
            while True:
                try:
                    cycle_start = time.time()
                    self.run_cycle()
                    elapsed = time.time() - cycle_start
                    logger.debug("Cycle completed in %.1fs", elapsed)
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    logger.exception("Error in trading cycle: %s", e)

                time.sleep(interval_seconds)

        except KeyboardInterrupt:
            logger.info("Bot stopped by user")
        finally:
            self._shutdown()

    def _shutdown(self):
        """Clean shutdown."""
        logger.info("Shutting down...")
        if self.connector:
            self.connector.shutdown()
        logger.info("Bot stopped. Total trades: %d", len(self._trade_history))

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def get_statistics(self) -> Dict:
        """Return trading statistics."""
        if not self._trade_history:
            return {'total_trades': 0, 'win_rate': 0, 'profit_factor': 0}

        wins = [t for t in self._trade_history if t.get('pnl', 0) > 0]
        losses = [t for t in self._trade_history if t.get('pnl', 0) <= 0]
        total_win = sum(t['pnl'] for t in wins)
        total_loss = abs(sum(t['pnl'] for t in losses))

        return {
            'total_trades': len(self._trade_history),
            'wins': len(wins),
            'losses': len(losses),
            'win_rate': len(wins) / len(self._trade_history) * 100 if self._trade_history else 0,
            'profit_factor': total_win / total_loss if total_loss > 0 else float('inf'),
            'total_pnl': total_win - total_loss,
        }
