"""
Adaptive Multi-Layer Trend-Following Strategy for EUR/USD.

Layer 1: Macro Trend Direction (Daily/H4 EMA200 + SuperTrend)
Layer 2: Adaptive SuperTrend Entry (H1 with K-Means factor optimization)
Layer 3: Confirmation Gate (ADX + RSI + MACD + Volume)
Layer 4: AI Signal Classifier (XGBoost — optional)

Only trades when ALL layers agree.
"""
import logging
from typing import Optional, Tuple, Dict
from enum import IntEnum

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import indicators as ind

logger = logging.getLogger('strategy')


class Signal(IntEnum):
    NONE = 0
    LONG = 1
    SHORT = -1


class AdaptiveStrategy:
    """
    Adaptive SuperTrend with multi-timeframe confirmation and ML factor selection.
    """

    def __init__(
        self,
        # SuperTrend adaptive params
        atr_period: int = 10,
        min_factor: float = 1.0,
        max_factor: float = 6.0,
        factor_step: float = 0.25,
        perf_alpha: float = 10.0,
        perf_lookback: int = 200,
        n_clusters: int = 4,
        cluster_choice: str = "Best",
        # Confirmation params
        adx_period: int = 14,
        adx_threshold: float = 18.0,
        rsi_period: int = 14,
        rsi_long_range: Tuple[float, float] = (35, 75),
        rsi_short_range: Tuple[float, float] = (25, 65),
        macd_fast: int = 12,
        macd_slow: int = 26,
        macd_signal: int = 9,
        macd_tolerance: float = 0.00005,
        volume_ma_period: int = 20,
        volume_multiplier: float = 1.0,
        # Stop/target params
        sl_atr_mult: float = 2.0,
        sl_min_pips: float = 30,
        sl_max_pips: float = 80,
        tp1_rr: float = 1.5,
        tp2_rr: float = 2.5,
    ):
        self.atr_period = atr_period
        self.min_factor = min_factor
        self.max_factor = max_factor
        self.factor_step = factor_step
        self.perf_alpha = perf_alpha
        self.perf_lookback = perf_lookback
        self.n_clusters = n_clusters
        self.cluster_choice = cluster_choice

        self.adx_period = adx_period
        self.adx_threshold = adx_threshold
        self.rsi_period = rsi_period
        self.rsi_long_range = rsi_long_range
        self.rsi_short_range = rsi_short_range
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.macd_tolerance = macd_tolerance
        self.volume_ma_period = volume_ma_period
        self.volume_multiplier = volume_multiplier

        self.sl_atr_mult = sl_atr_mult
        self.sl_min_pips = sl_min_pips
        self.sl_max_pips = sl_max_pips
        self.tp1_rr = tp1_rr
        self.tp2_rr = tp2_rr

        self._factors = np.arange(min_factor, max_factor + factor_step / 2, factor_step)
        self._last_optimal_factor = (min_factor + max_factor) / 2

    # ------------------------------------------------------------------
    # Layer 1: Macro Trend Direction
    # ------------------------------------------------------------------

    def macro_trend(self, daily_df: pd.DataFrame, h4_df: pd.DataFrame) -> int:
        """
        Determine macro trend direction from Daily and H4 data.

        Returns:
            1  = Bullish (only longs allowed)
            -1 = Bearish (only shorts allowed)
            0  = Conflicting (no trade)
        """
        if daily_df is None or len(daily_df) < 201:
            return 0
        if h4_df is None or len(h4_df) < 201:
            return 0

        # Daily EMA(200) trend
        daily_ema200 = ind.ema(daily_df['close'], 200)
        daily_above = daily_df['close'].iloc[-1] > daily_ema200.iloc[-1]

        # H4 SuperTrend with fixed factor=3.0 for trend determination
        h4_st = ind.supertrend(h4_df['high'], h4_df['low'], h4_df['close'],
                               atr_period=14, factor=3.0)
        h4_trend_up = h4_st['trend'].iloc[-1] == 1

        if daily_above and h4_trend_up:
            return 1
        elif not daily_above and not h4_trend_up:
            return -1
        else:
            return 0

    # ------------------------------------------------------------------
    # Layer 2: Adaptive SuperTrend Entry Signal
    # ------------------------------------------------------------------

    def _calculate_multi_supertrends(self, df: pd.DataFrame) -> Dict[float, pd.DataFrame]:
        """
        Calculate SuperTrend for all factors in the range.
        For each factor, compute volatility-adjusted performance score.
        Uses vectorized pandas EMA for speed.
        """
        close = df['close']
        vol = close.rolling(window=self.atr_period).std()
        norm_vol = ind.normalize(vol, 50)

        supertrends = {}

        for factor in self._factors:
            st = ind.supertrend(df['high'], df['low'], df['close'],
                                self.atr_period, factor)

            # Calculate performance: EMA of (price_change * alignment_with_trend)
            price_change = close.diff()
            direction = np.sign(close.shift(1) - st['output'].shift(1))
            raw_perf = price_change * direction

            # Volatility-adjusted performance
            vol_adj = raw_perf / (1 + norm_vol)
            vol_adj = vol_adj.fillna(0)

            # Vectorized EMA of vol-adjusted performance (much faster than loop)
            perf = vol_adj.ewm(span=self.perf_alpha, adjust=False).mean()

            result = st.copy()
            result['perf'] = perf
            result['vol_adj_perf'] = vol_adj
            supertrends[round(factor, 4)] = result

        return supertrends

    def _select_optimal_factor(self, supertrends: Dict[float, pd.DataFrame]) -> Tuple[float, float]:
        """
        Use K-Means clustering on factor performances to select optimal factor.

        Returns (optimal_factor, performance_score)
        """
        performances = []
        factors = []
        for factor, st in supertrends.items():
            perf = st['perf'].iloc[-self.perf_lookback:].mean()
            if np.isnan(perf):
                perf = 0.0
            performances.append(perf)
            factors.append(factor)

        performances = np.array(performances).reshape(-1, 1)
        factors = np.array(factors)

        n_unique = len(set(performances.flatten()))
        if n_unique < self.n_clusters:
            best_idx = np.argmax(performances.flatten())
            return float(factors[best_idx]), float(performances.flatten()[best_idx])

        kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        kmeans.fit(performances)

        centers = kmeans.cluster_centers_.flatten()
        sorted_indices = np.argsort(centers)

        cluster_map = {"Worst": 0, "Poor": 1, "Good": 2, "Best": 3}
        if self.n_clusters == 3:
            cluster_map = {"Worst": 0, "Average": 1, "Best": 2}

        choice = self.cluster_choice
        if choice not in cluster_map:
            choice = "Best"

        target_rank = cluster_map[choice]
        if target_rank >= len(sorted_indices):
            target_rank = len(sorted_indices) - 1

        target_label = sorted_indices[target_rank]
        cluster_factors = factors[kmeans.labels_ == target_label]

        if len(cluster_factors) == 0:
            best_idx = np.argmax(performances)
            return factors[best_idx], float(performances[best_idx])

        optimal = float(np.mean(cluster_factors))
        score = float(centers[target_label])
        self._last_optimal_factor = optimal
        return optimal, score

    def entry_signal(self, df: pd.DataFrame) -> Tuple[Signal, float]:
        """
        Detect SuperTrend trend flip on entry timeframe.

        Returns (Signal, optimal_factor)
        """
        if len(df) < self.perf_lookback + 50:
            return Signal.NONE, self._last_optimal_factor

        supertrends = self._calculate_multi_supertrends(df)
        optimal_factor, score = self._select_optimal_factor(supertrends)

        # Find nearest factor in our computed set
        nearest = min(supertrends.keys(), key=lambda x: abs(x - optimal_factor))
        st = supertrends[nearest]

        current_trend = st['trend'].iloc[-1]
        prev_trend = st['trend'].iloc[-2]

        if current_trend == 1 and prev_trend == -1:
            return Signal.LONG, optimal_factor
        elif current_trend == -1 and prev_trend == 1:
            return Signal.SHORT, optimal_factor
        else:
            return Signal.NONE, optimal_factor

    # ------------------------------------------------------------------
    # Layer 3: Confirmation Gate
    # ------------------------------------------------------------------

    def check_confirmations(self, df: pd.DataFrame, signal: Signal) -> Tuple[bool, str]:
        """
        Check all confirmation indicators.
        Returns (passed: bool, reason: str)
        """
        if signal == Signal.NONE:
            return False, "no_signal"

        close = df['close']
        high = df['high']
        low = df['low']

        # 1. ADX > threshold (market is trending)
        adx = ind.adx(high, low, close, self.adx_period)
        adx_val = adx.iloc[-1]
        if np.isnan(adx_val) or adx_val < self.adx_threshold:
            return False, f"adx_too_low:{adx_val:.1f}<{self.adx_threshold}"

        # 2. RSI in valid range
        rsi = ind.rsi(close, self.rsi_period)
        rsi_val = rsi.iloc[-1]
        if np.isnan(rsi_val):
            return False, "rsi_nan"

        if signal == Signal.LONG:
            if not (self.rsi_long_range[0] <= rsi_val <= self.rsi_long_range[1]):
                return False, f"rsi_out_of_range:{rsi_val:.1f}"
        else:
            if not (self.rsi_short_range[0] <= rsi_val <= self.rsi_short_range[1]):
                return False, f"rsi_out_of_range:{rsi_val:.1f}"

        # 3. MACD histogram confirms direction
        macd_data = ind.macd(close, self.macd_fast, self.macd_slow, self.macd_signal)
        hist = macd_data['histogram'].iloc[-1]
        if np.isnan(hist):
            return False, "macd_nan"

        if signal == Signal.LONG and hist < -self.macd_tolerance:
            return False, f"macd_bearish:{hist:.5f}"
        if signal == Signal.SHORT and hist > self.macd_tolerance:
            return False, f"macd_bullish:{hist:.5f}"

        # 4. Volume confirmation
        if 'tick_volume' in df.columns:
            vol = df['tick_volume']
            vol_ma = ind.volume_ma(vol, self.volume_ma_period)
            current_vol = vol.iloc[-1]
            avg_vol = vol_ma.iloc[-1]
            if not np.isnan(avg_vol) and avg_vol > 0:
                if current_vol < avg_vol * self.volume_multiplier:
                    return False, f"volume_low:{current_vol:.0f}<{avg_vol * self.volume_multiplier:.0f}"

        return True, "all_confirmed"

    # ------------------------------------------------------------------
    # Calculate SL/TP levels
    # ------------------------------------------------------------------

    def calculate_sl_tp(self, df: pd.DataFrame, signal: Signal, entry_price: float,
                        pip_size: float = 0.0001) -> Dict:
        """
        Calculate dynamic SL and multi-level TP based on ATR.

        Returns dict with:
            sl_price, sl_pips,
            tp1_price, tp1_pips,
            tp2_price, tp2_pips,
            chandelier_stop (for trailing the remaining portion)
        """
        atr_series = ind.atr(df['high'], df['low'], df['close'], self.atr_period)
        current_atr = atr_series.iloc[-1]

        if np.isnan(current_atr) or current_atr <= 0:
            current_atr = 0.001  # fallback

        # SL in pips
        sl_pips = (current_atr * self.sl_atr_mult) / pip_size
        sl_pips = max(self.sl_min_pips, min(self.sl_max_pips, sl_pips))

        # TP levels
        tp1_pips = sl_pips * self.tp1_rr
        tp2_pips = sl_pips * self.tp2_rr

        # Convert to prices
        sl_dist = sl_pips * pip_size
        tp1_dist = tp1_pips * pip_size
        tp2_dist = tp2_pips * pip_size

        if signal == Signal.LONG:
            sl_price = entry_price - sl_dist
            tp1_price = entry_price + tp1_dist
            tp2_price = entry_price + tp2_dist
        else:
            sl_price = entry_price + sl_dist
            tp1_price = entry_price - tp1_dist
            tp2_price = entry_price - tp2_dist

        # Chandelier exit for trailing
        chand = ind.chandelier_exit(df['high'], df['low'], df['close'])

        return {
            'sl_price': sl_price,
            'sl_pips': sl_pips,
            'tp1_price': tp1_price,
            'tp1_pips': tp1_pips,
            'tp2_price': tp2_price,
            'tp2_pips': tp2_pips,
            'atr': current_atr,
            'chandelier_long': chand['long_stop'].iloc[-1] if signal == Signal.LONG else None,
            'chandelier_short': chand['short_stop'].iloc[-1] if signal == Signal.SHORT else None,
        }

    # ------------------------------------------------------------------
    # Full Signal Pipeline
    # ------------------------------------------------------------------

    def generate_signal(
        self,
        entry_df: pd.DataFrame,
        h4_df: pd.DataFrame,
        daily_df: pd.DataFrame,
        classifier=None,
        classifier_threshold: float = 0.65,
    ) -> Tuple[Signal, Optional[Dict]]:
        """
        Run the full 4-layer signal pipeline.

        Returns:
            (Signal.LONG/SHORT/NONE, metadata_dict or None)
        """
        # Layer 1: Macro trend
        macro = self.macro_trend(daily_df, h4_df)
        if macro == 0:
            logger.debug("Layer 1 BLOCKED: conflicting macro trend")
            return Signal.NONE, None

        # Layer 2: Entry signal
        signal, optimal_factor = self.entry_signal(entry_df)
        if signal == Signal.NONE:
            return Signal.NONE, None

        # Check alignment: long only if macro bullish, short only if macro bearish
        if signal == Signal.LONG and macro != 1:
            logger.debug("Layer 1 BLOCKED: long signal but macro bearish")
            return Signal.NONE, None
        if signal == Signal.SHORT and macro != -1:
            logger.debug("Layer 1 BLOCKED: short signal but macro bullish")
            return Signal.NONE, None

        logger.info("Layer 2 PASS: %s signal, optimal factor=%.2f",
                     "LONG" if signal == Signal.LONG else "SHORT", optimal_factor)

        # Layer 3: Confirmations
        confirmed, reason = self.check_confirmations(entry_df, signal)
        if not confirmed:
            logger.info("Layer 3 BLOCKED: %s", reason)
            return Signal.NONE, None

        logger.info("Layer 3 PASS: %s", reason)

        # Layer 4: AI Classifier (optional)
        confidence = 1.0
        if classifier is not None:
            features = self._build_classifier_features(entry_df, h4_df, signal)
            if features is not None:
                confidence = classifier.predict_probability(features)
                if confidence < classifier_threshold:
                    logger.info("Layer 4 BLOCKED: confidence %.2f < threshold %.2f",
                                confidence, classifier_threshold)
                    return Signal.NONE, None
                logger.info("Layer 4 PASS: confidence %.2f", confidence)

        # Calculate SL/TP
        entry_price = entry_df['close'].iloc[-1]
        levels = self.calculate_sl_tp(entry_df, signal, entry_price)

        metadata = {
            'signal': signal,
            'macro_trend': macro,
            'optimal_factor': optimal_factor,
            'confidence': confidence,
            'entry_price': entry_price,
            **levels,
        }

        logger.info("SIGNAL GENERATED: %s | Entry=%.5f | SL=%.5f (%.1f pips) | "
                     "TP1=%.5f (%.1f pips) | TP2=%.5f (%.1f pips)",
                     "LONG" if signal == Signal.LONG else "SHORT",
                     entry_price, levels['sl_price'], levels['sl_pips'],
                     levels['tp1_price'], levels['tp1_pips'],
                     levels['tp2_price'], levels['tp2_pips'])

        return signal, metadata

    def _build_classifier_features(self, entry_df, h4_df, signal) -> Optional[Dict]:
        """Build feature dict for the XGBoost classifier."""
        try:
            close = entry_df['close']
            high = entry_df['high']
            low = entry_df['low']

            atr_series = ind.atr(high, low, close, self.atr_period)
            atr_val = atr_series.iloc[-1]
            atr_mean = atr_series.rolling(50).mean().iloc[-1]

            rsi_val = ind.rsi(close, self.rsi_period).iloc[-1]
            adx_val = ind.adx(high, low, close, self.adx_period).iloc[-1]
            macd_data = ind.macd(close, self.macd_fast, self.macd_slow, self.macd_signal)
            bb = ind.bollinger_bands(close)

            # Time features
            last_time = entry_df.index[-1]
            if hasattr(last_time, 'hour'):
                hour = last_time.hour
                day_of_week = last_time.dayofweek
            else:
                hour = 12
                day_of_week = 2

            features = {
                'signal_direction': int(signal),
                'atr_ratio': atr_val / atr_mean if atr_mean > 0 else 1.0,
                'rsi': rsi_val,
                'adx': adx_val,
                'macd_histogram': macd_data['histogram'].iloc[-1],
                'bb_percent_b': bb['percent_b'].iloc[-1],
                'bb_bandwidth': bb['bandwidth'].iloc[-1],
                'hour': hour,
                'day_of_week': day_of_week,
                'is_overlap': 1 if 13 <= hour < 17 else 0,
                'atr_normalized': atr_val / atr_mean if atr_mean > 0 else 1.0,
                'close_vs_ema9': (close.iloc[-1] - ind.ema(close, 9).iloc[-1]) / atr_val if atr_val > 0 else 0,
                'close_vs_ema21': (close.iloc[-1] - ind.ema(close, 21).iloc[-1]) / atr_val if atr_val > 0 else 0,
                'consecutive_direction': self._count_consecutive(close, signal),
            }

            # Volume features
            if 'tick_volume' in entry_df.columns:
                vol = entry_df['tick_volume']
                vol_ma = ind.volume_ma(vol, 20)
                features['volume_ratio'] = vol.iloc[-1] / vol_ma.iloc[-1] if vol_ma.iloc[-1] > 0 else 1.0

            # H4 trend strength
            if h4_df is not None and len(h4_df) > 50:
                h4_atr = ind.atr(h4_df['high'], h4_df['low'], h4_df['close'], 14)
                h4_adx = ind.adx(h4_df['high'], h4_df['low'], h4_df['close'], 14)
                features['h4_adx'] = h4_adx.iloc[-1]
                features['h4_atr_ratio'] = h4_atr.iloc[-1] / h4_atr.rolling(50).mean().iloc[-1] if h4_atr.rolling(50).mean().iloc[-1] > 0 else 1.0

            # Clean NaN
            for k, v in features.items():
                if isinstance(v, float) and np.isnan(v):
                    features[k] = 0.0

            return features
        except Exception as e:
            logger.warning("Failed to build classifier features: %s", e)
            return None

    @staticmethod
    def _count_consecutive(close: pd.Series, signal: Signal) -> int:
        """Count consecutive candles in signal direction."""
        changes = close.diff()
        count = 0
        for i in range(len(changes) - 1, max(len(changes) - 20, 0), -1):
            if signal == Signal.LONG and changes.iloc[i] > 0:
                count += 1
            elif signal == Signal.SHORT and changes.iloc[i] < 0:
                count += 1
            else:
                break
        return count
