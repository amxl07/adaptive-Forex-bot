"""
Risk management — daily drawdown limits, max losses, position limits.
"""
import logging
from datetime import datetime, timezone
from typing import Tuple

logger = logging.getLogger('risk_manager')


class RiskManager:
    """
    Enforces risk limits:
        - Daily drawdown limit (default 3%)
        - Max consecutive losses per day (default 3)
        - Max open positions (default 2)
    """

    def __init__(
        self,
        max_daily_drawdown_pct: float = 0.03,
        max_daily_losses: int = 3,
        max_open_positions: int = 2,
    ):
        self.max_daily_dd_pct = max_daily_drawdown_pct
        self.max_daily_losses = max_daily_losses
        self.max_positions = max_open_positions

        # Daily tracking state
        self._current_date = None
        self._day_start_balance = 0.0
        self._daily_loss_count = 0
        self._daily_pnl = 0.0

    def check_new_day(self, current_balance: float):
        """Reset daily counters if a new day has started."""
        today = datetime.now(timezone.utc).date()
        if today != self._current_date:
            self._current_date = today
            self._day_start_balance = current_balance
            self._daily_loss_count = 0
            self._daily_pnl = 0.0
            logger.info("New trading day: %s | Start balance: $%.2f", today, current_balance)

    def record_trade(self, pnl: float):
        """Record a completed trade's P&L."""
        self._daily_pnl += pnl
        if pnl < 0:
            self._daily_loss_count += 1

    def can_trade(self, current_balance: float, open_position_count: int) -> Tuple[bool, str]:
        """
        Check if a new trade is allowed.

        Returns:
            (allowed: bool, reason: str)
        """
        # Max open positions check
        if open_position_count >= self.max_positions:
            return False, f"max_positions ({self.max_positions})"

        # Daily loss count check
        if self._daily_loss_count >= self.max_daily_losses:
            return False, f"max_daily_losses ({self.max_daily_losses})"

        # Daily drawdown check
        if self._day_start_balance > 0:
            dd = self._day_start_balance - current_balance
            if dd > 0:
                dd_pct = dd / self._day_start_balance
                if dd_pct >= self.max_daily_dd_pct:
                    return False, f"daily_drawdown ({dd_pct*100:.1f}% >= {self.max_daily_dd_pct*100:.1f}%)"

        return True, "ok"

    def daily_stats(self) -> dict:
        """Return current daily risk stats."""
        return {
            'date': str(self._current_date),
            'day_start_balance': self._day_start_balance,
            'daily_pnl': self._daily_pnl,
            'daily_losses': self._daily_loss_count,
            'max_daily_losses': self.max_daily_losses,
            'max_daily_dd_pct': self.max_daily_dd_pct,
        }
