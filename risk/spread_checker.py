"""
Spread validation — ensures spreads are acceptable before trade entry.
"""
import logging
from typing import Optional, Callable

logger = logging.getLogger('spread_checker')


class SpreadChecker:
    """
    Checks if the current spread is within acceptable limits.

    Usage:
        checker = SpreadChecker(max_spread_pips=2.0)
        checker.set_spread_provider(connector.spread_pips)
        if checker.is_acceptable('EURUSD'):
            # proceed with trade
    """

    def __init__(self, max_spread_pips: float = 2.0):
        self.max_spread = max_spread_pips
        self._spread_provider: Optional[Callable] = None

    def set_spread_provider(self, provider: Callable):
        """Set the function that returns current spread in pips."""
        self._spread_provider = provider

    def is_acceptable(self, symbol: str) -> bool:
        """Check if spread is within limits."""
        if self._spread_provider is None:
            logger.debug("No spread provider set — allowing trade")
            return True

        try:
            spread = self._spread_provider(symbol)
            if spread > self.max_spread:
                logger.info("Spread too wide: %.1f pips > %.1f max for %s",
                           spread, self.max_spread, symbol)
                return False
            return True
        except Exception as e:
            logger.warning("Spread check error: %s — allowing trade", e)
            return True
