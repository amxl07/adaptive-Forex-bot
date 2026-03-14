"""
Technical indicators library — vectorized numpy/pandas, no talib dependency.

Provides: EMA, ATR, ADX, RSI, MACD, Bollinger Bands, SuperTrend,
Chandelier Exit, Volume MA, crossover detection, normalize.
"""
import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Moving Averages
# ------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=period, adjust=False).mean()


def sma(series: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=period).mean()


# ------------------------------------------------------------------
# ATR (Average True Range)
# ------------------------------------------------------------------

def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Calculate True Range."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range using Wilder's smoothing (RMA)."""
    tr = _true_range(high, low, close)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


# ------------------------------------------------------------------
# RSI (Relative Strength Index)
# ------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI using Wilder's smoothing."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    return result.fillna(50)


# ------------------------------------------------------------------
# ADX (Average Directional Index)
# ------------------------------------------------------------------

def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average Directional Index."""
    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)

    atr_val = atr(high, low, close, period)

    plus_di = 100 * (plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr_val)
    minus_di = 100 * (minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean() / atr_val)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_val = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    return adx_val.fillna(0)


# ------------------------------------------------------------------
# MACD
# ------------------------------------------------------------------

def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD with signal line and histogram."""
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    macd_line = ema_fast - ema_slow
    signal_line = ema(macd_line, signal)
    histogram = macd_line - signal_line

    return pd.DataFrame({
        'macd': macd_line,
        'signal': signal_line,
        'histogram': histogram,
    }, index=close.index)


# ------------------------------------------------------------------
# Bollinger Bands
# ------------------------------------------------------------------

def bollinger_bands(close: pd.Series, period: int = 20, std_dev: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands with %B and bandwidth."""
    mid = sma(close, period)
    std = close.rolling(window=period).std()

    upper = mid + std_dev * std
    lower = mid - std_dev * std

    bandwidth = (upper - lower) / mid
    percent_b = (close - lower) / (upper - lower)

    return pd.DataFrame({
        'upper': upper,
        'middle': mid,
        'lower': lower,
        'bandwidth': bandwidth,
        'percent_b': percent_b.clip(0, 1),
    }, index=close.index)


# ------------------------------------------------------------------
# SuperTrend
# ------------------------------------------------------------------

def supertrend(high: pd.Series, low: pd.Series, close: pd.Series,
               atr_period: int = 10, factor: float = 3.0) -> pd.DataFrame:
    """
    SuperTrend indicator.

    Returns DataFrame with columns:
        - output: SuperTrend line value
        - trend: 1 (uptrend / bullish) or -1 (downtrend / bearish)
    """
    hl2 = (high + low) / 2
    atr_val = atr(high, low, close, atr_period)

    basic_upper = hl2 + factor * atr_val
    basic_lower = hl2 - factor * atr_val

    n = len(close)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    trend = np.full(n, np.nan)
    output = np.full(n, np.nan)

    close_arr = close.values
    bu_arr = basic_upper.values
    bl_arr = basic_lower.values

    # Find first valid index (where ATR is not NaN)
    start = 0
    for j in range(n):
        if not np.isnan(bu_arr[j]) and not np.isnan(bl_arr[j]):
            start = j
            break

    upper[start] = bu_arr[start]
    lower[start] = bl_arr[start]
    trend[start] = 1
    output[start] = lower[start]

    for i in range(start + 1, n):
        if np.isnan(bu_arr[i]) or np.isnan(bl_arr[i]):
            upper[i] = upper[i - 1]
            lower[i] = lower[i - 1]
            trend[i] = trend[i - 1]
            output[i] = output[i - 1]
            continue

        # Lower band: only rises (tightens for longs)
        if bl_arr[i] > lower[i - 1] or close_arr[i - 1] < lower[i - 1]:
            lower[i] = bl_arr[i]
        else:
            lower[i] = lower[i - 1]

        # Upper band: only falls (tightens for shorts)
        if bu_arr[i] < upper[i - 1] or close_arr[i - 1] > upper[i - 1]:
            upper[i] = bu_arr[i]
        else:
            upper[i] = upper[i - 1]

        # Trend determination
        if trend[i - 1] == 1:
            if close_arr[i] < lower[i]:
                trend[i] = -1
                output[i] = upper[i]
            else:
                trend[i] = 1
                output[i] = lower[i]
        else:
            if close_arr[i] > upper[i]:
                trend[i] = 1
                output[i] = lower[i]
            else:
                trend[i] = -1
                output[i] = upper[i]

    return pd.DataFrame({
        'output': output,
        'trend': trend,
        'upper': upper,
        'lower': lower,
    }, index=close.index)


# ------------------------------------------------------------------
# Chandelier Exit
# ------------------------------------------------------------------

def chandelier_exit(high: pd.Series, low: pd.Series, close: pd.Series,
                    period: int = 22, multiplier: float = 3.0) -> pd.DataFrame:
    """
    Chandelier Exit — trailing stop based on ATR from recent extremes.

    Returns DataFrame with:
        - long_stop:  highest_high(period) - multiplier * ATR
        - short_stop: lowest_low(period)  + multiplier * ATR
    """
    atr_val = atr(high, low, close, period)
    highest = high.rolling(window=period).max()
    lowest = low.rolling(window=period).min()

    long_stop = highest - multiplier * atr_val
    short_stop = lowest + multiplier * atr_val

    return pd.DataFrame({
        'long_stop': long_stop,
        'short_stop': short_stop,
    }, index=close.index)


# ------------------------------------------------------------------
# Volume Moving Average
# ------------------------------------------------------------------

def volume_ma(volume: pd.Series, period: int = 20) -> pd.Series:
    """Simple moving average of volume."""
    return volume.rolling(window=period).mean()


# ------------------------------------------------------------------
# Crossover Detection
# ------------------------------------------------------------------

def crossover(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """Detect bullish crossover: fast crosses above slow. Returns bool Series."""
    return (fast > slow) & (fast.shift(1) <= slow.shift(1))


def crossunder(fast: pd.Series, slow: pd.Series) -> pd.Series:
    """Detect bearish crossunder: fast crosses below slow. Returns bool Series."""
    return (fast < slow) & (fast.shift(1) >= slow.shift(1))


# ------------------------------------------------------------------
# Normalize
# ------------------------------------------------------------------

def normalize(series: pd.Series, period: int = 50) -> pd.Series:
    """Min-max normalize over a rolling window. Returns 0-1 range."""
    roll_min = series.rolling(window=period).min()
    roll_max = series.rolling(window=period).max()
    diff = roll_max - roll_min
    return ((series - roll_min) / diff.replace(0, np.nan)).fillna(0.5)
