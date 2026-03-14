"""
Dynamic position sizing with risk-based lot calculation and Kelly Criterion adjustment.
"""
import logging
from typing import Optional, Dict

logger = logging.getLogger('position_sizer')


class PositionSizer:
    """
    Calculates position size based on:
        - Account balance and risk percentage
        - Stop-loss distance (pips)
        - Kelly Criterion (optional, based on confidence)
        - Symbol volume constraints
    """

    def __init__(
        self,
        risk_pct: float = 0.01,
        pip_value_per_lot: float = 10.0,
        min_lots: float = 0.01,
        max_lots: float = 10.0,
        use_kelly: bool = True,
        kelly_fraction: float = 0.25,  # Use 25% of Kelly (conservative)
    ):
        self.risk_pct = risk_pct
        self.pip_value = pip_value_per_lot
        self.min_lots = min_lots
        self.max_lots = max_lots
        self.use_kelly = use_kelly
        self.kelly_fraction = kelly_fraction

    def calculate_lots(
        self,
        balance: float,
        sl_pips: float,
        symbol_info: Optional[Dict] = None,
        confidence: float = 0.5,
        win_rate: float = 0.55,
    ) -> float:
        """
        Calculate lot size based on risk parameters.

        Args:
            balance: Account balance
            sl_pips: Stop loss in pips
            symbol_info: Dict with volume_min, volume_max, volume_step
            confidence: Classifier confidence (0-1)
            win_rate: Historical win rate for Kelly calculation

        Returns:
            Lot size (rounded to volume_step)
        """
        if sl_pips <= 0 or balance <= 0:
            return 0.0

        # Base risk amount
        risk_pct = self.risk_pct

        # Kelly Criterion adjustment
        if self.use_kelly and confidence > 0.5:
            kelly = self._kelly_criterion(win_rate, confidence)
            # Use fractional Kelly, capped at 2× base risk
            kelly_risk = kelly * self.kelly_fraction
            risk_pct = min(kelly_risk, self.risk_pct * 2)
            risk_pct = max(risk_pct, self.risk_pct * 0.5)  # Floor at half base risk

        risk_amount = balance * risk_pct
        lots = risk_amount / (sl_pips * self.pip_value)

        # Apply confidence scaling: reduce size for low-confidence signals
        if confidence < 0.7:
            lots *= (0.5 + confidence)  # Scale: 0.5x at 0.0 conf, 1.2x at 0.7

        # Enforce min/max
        lots = max(self.min_lots, min(self.max_lots, lots))

        # Round to symbol volume step
        if symbol_info:
            step = symbol_info.get('volume_step', 0.01)
            vol_min = symbol_info.get('volume_min', 0.01)
            vol_max = symbol_info.get('volume_max', 100.0)
            lots = round(lots / step) * step
            lots = max(vol_min, min(vol_max, lots))
        else:
            lots = round(lots * 100) / 100

        return lots

    @staticmethod
    def _kelly_criterion(win_rate: float, avg_rr: float) -> float:
        """
        Kelly Criterion: f* = (p * b - q) / b

        Where:
            p = win probability
            b = reward/risk ratio
            q = 1 - p (loss probability)
        """
        if avg_rr <= 0:
            return 0.0
        q = 1 - win_rate
        kelly = (win_rate * avg_rr - q) / avg_rr
        return max(0, kelly)
