"""
Configuration constants for the Adaptive Forex Bot.
All tunable parameters in one place.
"""

# ------------------------------------------------------------------
# Symbol & Timeframes
# ------------------------------------------------------------------
SYMBOL = 'EURUSD'
ENTRY_TIMEFRAME = 'H1'
TREND_TIMEFRAME = 'H4'
MACRO_TIMEFRAME = 'D1'

# ------------------------------------------------------------------
# SuperTrend Adaptive Parameters
# ------------------------------------------------------------------
ATR_PERIOD = 10
MIN_FACTOR = 1.0
MAX_FACTOR = 6.0
FACTOR_STEP = 0.25
PERFORMANCE_ALPHA = 10.0
PERFORMANCE_LOOKBACK = 200
N_CLUSTERS = 4
CLUSTER_CHOICE = "Best"

# ------------------------------------------------------------------
# Confirmation Gate Parameters
# ------------------------------------------------------------------
ADX_PERIOD = 14
ADX_THRESHOLD = 25.0
RSI_PERIOD = 14
RSI_LONG_RANGE = (40, 70)
RSI_SHORT_RANGE = (30, 60)
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
VOLUME_MA_PERIOD = 20
VOLUME_MULTIPLIER = 1.2

# ------------------------------------------------------------------
# Stop Loss / Take Profit
# ------------------------------------------------------------------
SL_ATR_MULTIPLIER = 2.0
SL_MIN_PIPS = 30
SL_MAX_PIPS = 80
TP1_RR = 1.5      # TP1 = 1.5 × SL
TP2_RR = 2.5      # TP2 = 2.5 × SL
TP1_CLOSE_PCT = 0.40   # Close 40% at TP1
TP2_CLOSE_PCT = 0.30   # Close 30% at TP2

# Pip size for EURUSD (0.0001 for 4-digit, 0.00001 for 5-digit)
PIP_SIZE = 0.0001
PIP_VALUE_PER_LOT = 10.0  # USD per pip per standard lot

# ------------------------------------------------------------------
# Risk Management
# ------------------------------------------------------------------
RISK_PER_TRADE = 0.01       # 1% of account per trade
MAX_DAILY_DRAWDOWN = 0.03   # 3% daily max drawdown
MAX_DAILY_LOSSES = 3
MAX_OPEN_POSITIONS = 2

# ------------------------------------------------------------------
# Session Filtering (UTC hours)
# ------------------------------------------------------------------
LONDON_OPEN = 8
LONDON_CLOSE = 16
NY_OPEN = 13
NY_CLOSE = 22
OVERLAP_START = 13
OVERLAP_END = 17

# Active trading window
SESSION_START = 8    # London open
SESSION_END = 22     # NY close

# ------------------------------------------------------------------
# Spread Limits
# ------------------------------------------------------------------
MAX_SPREAD_PIPS = 2.0  # Skip trade if spread > 2 pips

# ------------------------------------------------------------------
# XGBoost Classifier
# ------------------------------------------------------------------
CLASSIFIER_THRESHOLD = 0.65
CLASSIFIER_MODEL_PATH = 'models/signal_classifier.json'

# ------------------------------------------------------------------
# MetaTrader 5
# ------------------------------------------------------------------
MAGIC_NUMBER = 777888
DRY_RUN = True   # Set False for live trading

# ------------------------------------------------------------------
# Backtesting
# ------------------------------------------------------------------
BACKTEST_INITIAL_BALANCE = 10000
BACKTEST_SPREAD_PIPS = 1.0
BACKTEST_SLIPPAGE_PIPS = 0.5

# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------
LOG_DIR = 'logs'
MODEL_DIR = 'models'
DATA_DIR = 'data_cache'
