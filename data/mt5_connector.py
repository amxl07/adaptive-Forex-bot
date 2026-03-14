"""
MetaTrader 5 connector — wraps the MT5 Python API for data fetching and order execution.
Gracefully handles missing MT5 (for dry-run / backtest usage).
"""
import logging
from typing import Optional, Dict, List

import pandas as pd

logger = logging.getLogger('mt5_connector')

try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    HAS_MT5 = False
    logger.info("MetaTrader5 not installed — running in offline mode")

# MT5 timeframe mapping
TF_MAP = {
    'M1':  mt5.TIMEFRAME_M1 if HAS_MT5 else 1,
    'M5':  mt5.TIMEFRAME_M5 if HAS_MT5 else 5,
    'M15': mt5.TIMEFRAME_M15 if HAS_MT5 else 15,
    'M30': mt5.TIMEFRAME_M30 if HAS_MT5 else 30,
    'H1':  mt5.TIMEFRAME_H1 if HAS_MT5 else 60,
    'H4':  mt5.TIMEFRAME_H4 if HAS_MT5 else 240,
    'D1':  mt5.TIMEFRAME_D1 if HAS_MT5 else 1440,
    'W1':  mt5.TIMEFRAME_W1 if HAS_MT5 else 10080,
}


class MT5Connector:
    """
    Wrapper around MetaTrader5 Python API.

    Usage:
        connector = MT5Connector()
        connector.initialize()
        df = connector.get_rates('EURUSD', 'H1', 500)
        connector.shutdown()
    """

    def __init__(self, login: int = 0, password: str = '', server: str = ''):
        self.login = login
        self.password = password
        self.server = server
        self._initialized = False

    def initialize(self) -> bool:
        """Connect to MetaTrader 5 terminal."""
        if not HAS_MT5:
            logger.error("MetaTrader5 package not installed")
            return False

        if not mt5.initialize():
            logger.error("MT5 initialize() failed: %s", mt5.last_error())
            return False

        if self.login:
            authorized = mt5.login(self.login, password=self.password, server=self.server)
            if not authorized:
                logger.error("MT5 login failed: %s", mt5.last_error())
                mt5.shutdown()
                return False

        info = mt5.account_info()
        if info:
            logger.info("Connected to MT5: %s | Balance: $%.2f", info.server, info.balance)
        self._initialized = True
        return True

    def shutdown(self):
        """Disconnect from MT5."""
        if HAS_MT5 and self._initialized:
            mt5.shutdown()
            self._initialized = False
            logger.info("MT5 disconnected")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def get_rates(self, symbol: str, timeframe: str, count: int = 500) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data from MT5.

        Returns DataFrame with columns: time, open, high, low, close, tick_volume
        Index is datetime.
        """
        if not HAS_MT5 or not self._initialized:
            return None

        tf = TF_MAP.get(timeframe)
        if tf is None:
            logger.error("Unknown timeframe: %s", timeframe)
            return None

        rates = mt5.copy_rates_from_pos(symbol, tf, 0, count)
        if rates is None or len(rates) == 0:
            logger.warning("No data for %s %s: %s", symbol, timeframe, mt5.last_error())
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        df.rename(columns={'real_volume': 'volume'}, inplace=True, errors='ignore')
        return df

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def place_order(self, symbol: str, order_type: str, volume: float,
                    price: float, sl: float, tp: float,
                    magic: int = 0, comment: str = 'adaptive_bot') -> Optional[int]:
        """
        Place a market order.

        Args:
            order_type: 'BUY' or 'SELL'
            volume: Lot size

        Returns:
            Ticket number on success, None on failure
        """
        if not HAS_MT5 or not self._initialized:
            return None

        action_type = mt5.ORDER_TYPE_BUY if order_type == 'BUY' else mt5.ORDER_TYPE_SELL

        request = {
            'action': mt5.TRADE_ACTION_DEAL,
            'symbol': symbol,
            'volume': volume,
            'type': action_type,
            'price': price,
            'sl': sl,
            'tp': tp,
            'magic': magic,
            'comment': comment,
            'type_time': mt5.ORDER_TIME_GTC,
            'type_filling': mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None:
            logger.error("order_send returned None: %s", mt5.last_error())
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("Order failed: retcode=%d, comment=%s", result.retcode, result.comment)
            return None

        logger.info("Order placed: ticket=%d", result.order)
        return result.order

    def modify_position(self, ticket: int, sl: float = None, tp: float = None,
                        symbol: str = '') -> bool:
        """Modify SL/TP on an open position."""
        if not HAS_MT5 or not self._initialized:
            return False

        request = {
            'action': mt5.TRADE_ACTION_SLTP,
            'position': ticket,
            'symbol': symbol,
        }
        if sl is not None:
            request['sl'] = sl
        if tp is not None:
            request['tp'] = tp

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("Modify position #%d failed: %s", ticket,
                         result.comment if result else mt5.last_error())
            return False
        return True

    def close_position(self, ticket: int, symbol: str, volume: float) -> bool:
        """Close (or partially close) an open position."""
        if not HAS_MT5 or not self._initialized:
            return False

        position = mt5.positions_get(ticket=ticket)
        if not position:
            logger.error("Position #%d not found", ticket)
            return False

        pos = position[0]
        close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
        price = mt5.symbol_info_tick(symbol).bid if pos.type == 0 else mt5.symbol_info_tick(symbol).ask

        request = {
            'action': mt5.TRADE_ACTION_DEAL,
            'symbol': symbol,
            'volume': volume,
            'type': close_type,
            'position': ticket,
            'price': price,
            'magic': pos.magic,
            'comment': 'close',
            'type_time': mt5.ORDER_TIME_GTC,
            'type_filling': mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error("Close position #%d failed: %s", ticket,
                         result.comment if result else mt5.last_error())
            return False

        logger.info("Closed %.2f lots of #%d", volume, ticket)
        return True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_positions(self, symbol: str = None, magic: int = None) -> list:
        """Get open positions, optionally filtered by symbol/magic."""
        if not HAS_MT5 or not self._initialized:
            return []

        if symbol:
            positions = mt5.positions_get(symbol=symbol)
        else:
            positions = mt5.positions_get()

        if positions is None:
            return []

        if magic is not None:
            positions = [p for p in positions if p.magic == magic]

        return list(positions)

    def get_history_deals(self, symbol: str, days: int = 30) -> List[Dict]:
        """Get deal history for analysis."""
        if not HAS_MT5 or not self._initialized:
            return []

        from datetime import datetime, timedelta, timezone
        date_from = datetime.now(timezone.utc) - timedelta(days=days)
        date_to = datetime.now(timezone.utc)

        deals = mt5.history_deals_get(date_from, date_to, group=f"*{symbol}*")
        if deals is None:
            return []

        return [
            {
                'ticket': d.ticket,
                'time': datetime.fromtimestamp(d.time, tz=timezone.utc),
                'type': d.type,
                'volume': d.volume,
                'price': d.price,
                'profit': d.profit,
                'symbol': d.symbol,
                'magic': d.magic,
                'comment': d.comment,
            }
            for d in deals
        ]

    def spread_pips(self, symbol: str) -> float:
        """Get current spread in pips."""
        if not HAS_MT5 or not self._initialized:
            return 0.0

        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return 99.0  # return high spread to block trading

        info = mt5.symbol_info(symbol)
        point = info.point if info else 0.00001
        digits = info.digits if info else 5

        spread_points = tick.ask - tick.bid
        if digits == 5 or digits == 3:
            return spread_points / (point * 10)
        return spread_points / point

    def account_info(self) -> Optional[Dict]:
        """Get account info."""
        if not HAS_MT5 or not self._initialized:
            return None

        info = mt5.account_info()
        if info is None:
            return None

        return {
            'balance': info.balance,
            'equity': info.equity,
            'margin': info.margin,
            'free_margin': info.margin_free,
            'profit': info.profit,
            'leverage': info.leverage,
        }

    def symbol_info(self, symbol: str) -> Optional[Dict]:
        """Get symbol info for position sizing."""
        if not HAS_MT5 or not self._initialized:
            return None

        info = mt5.symbol_info(symbol)
        if info is None:
            return None

        return {
            'volume_min': info.volume_min,
            'volume_max': info.volume_max,
            'volume_step': info.volume_step,
            'point': info.point,
            'digits': info.digits,
            'trade_contract_size': info.trade_contract_size,
        }
