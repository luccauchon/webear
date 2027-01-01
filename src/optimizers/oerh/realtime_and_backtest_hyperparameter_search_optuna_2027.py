"""
🎯 RULE-BASED TECHNICAL FORECASTING SYSTEM (JIT-ACCELERATED)
====================================================================================================
🔧 ENHANCED: Added "floor", "short_any", "ceiling", "any_2B", "any_2B_for_sell", "any_4B" and "any_4B_for_sell" target modes
🌙 NEW: Added `--ignore-overnight` flag to automatically filter out trades that span across trading days/midnight.
📐 NEW: Added `--threshold-atr-14-pct` — a VOLATILITY-ADAPTIVE threshold that REPLACES `--threshold-pct`.
⚖️ NEW: SCALE-INVARIANCE guarantee + optional VOLATILITY-REGIME normalization
        (`--atr-normalize-window`, `--atr-baseline-pct`) for datasets spanning many decades (e.g. 1960→2026).
🧭 NEW: SCALE-INVARIANT ONE-EURO FILTER INPUT (`--one-euro-normalize {none,log,rolling}`)
        ⇒ the ENTIRE pipeline (signals + labels) becomes invariant to the price level.
🔎 NEW: `--optimize-atr-window` — Optuna SEARCHES the ATR regime-normalization window (default 252→2520)
        with a cached, per-window label factory (labels depend on the window, ATR% does not).

📋 OVERVIEW
-----------
This system implements a multi-indicator, rule-based forecasting engine for financial time series.
It combines adaptive signal smoothing, momentum/reversion logic, and flexible target labeling to
generate actionable trading signals with configurable lookahead horizons.

🔧 CORE ALGORITHMS
------------------

1️⃣ ONE-EURO FILTER (Adaptive Smoothing) — NOW SCALE-INVARIANT (opt-in)
   ├─ Purpose: Reduce noise while preserving rapid price movements
   ├─ Mechanism: Dynamic cutoff frequency = one_euro_min + one_euro_factor × |dx|
   ├─ ⚠️ LEGACY ISSUE: dx is the ABSOLUTE price derivative, so the same 1% move produces
   │     dx≈5 at SPX 500 (1960s) but dx≈74 at SPX 7400 (2026) ⇒ different smoothing per era.
   ├─ 🧭 FIX (`--one-euro-normalize`):
   │  • "log" (RECOMMENDED, EXACT):
   │        x(t)        = LOG_SCALE × ln(Close(t))          [LOG_SCALE=100 ⇒ dx ≈ percent moves]
   │        OneEuro(t)  = exp(filter(x)(t) / LOG_SCALE)
   │     WHY EXACT: the One-Euro filter is affine-equivariant. Adding a constant c to x leaves
   │     dx, edx, cutoff and alpha untouched, and (by induction from y0=x0) shifts y by exactly c.
   │     Since ln(k·P) = ln(k) + ln(P), we get filter(ln kP) = filter(ln P) + ln k, hence
   │        OneEuro(k·P) = k · OneEuro(P)     ← EXACT scale invariance, no approximation.
   │     Also level-invariant WITHIN the series: dx is a log-return, identical at 500 and 7400.
   │     Requires strictly positive prices (falls back to "none" with a warning otherwise).
   │  • "rolling" (arithmetic space):
   │        scale(t)     = causal rolling median of Close over `--one-euro-norm-window` bars
   │        x(t)         = REF_LEVEL × Close(t) / scale(t)   [REF_LEVEL=100]
   │        OneEuro(t)   = filter(x)(t) × scale(t) / REF_LEVEL
   │     Exactly unit-invariant (median is homogeneous), approximately level-invariant within
   │     the series (a slow scale drift leaks into dx). Uses past bars only (no look-ahead).
   │  • "none" (DEFAULT): legacy behaviour, bit-identical to previous versions.
   ├─ ⚠️ PARAMETER UNITS: with normalization ON, dx is percent-like (≈1) instead of points (≈5–70),
   │     so `one_euro_factor` (beta) is searched over log-uniform [0.1, 100] instead of [0.01, 1].
   │     Only the product beta × LOG_SCALE matters ⇒ LOG_SCALE is a readability convention.
   └─ Output: Smoothed price series (ALWAYS mapped back to price units, so `Close > OneEuro`
              keeps its exact original meaning and plots are unchanged)

2️⃣ RSI – RELATIVE STRENGTH INDEX (Wilder's Method) [✅ JIT-ACCELERATED]
   ├─ Purpose: Measure momentum and identify overbought/oversold conditions
   ├─ Two Operating Modes:
   │  • "momentum"  : Buy when RSI > overbought (trend continuation)
   │  • "reversion" : Buy when RSI < oversold (mean reversion)
   ├─ Parameters:
   │  • rsi_period    : Lookback window for RSI calculation (default: 14)
   │  • rsi_oversold  : Lower threshold for oversold signal (default: 30)
   │  • rsi_overbought: Upper threshold for overbought signal (default: 70)
   ├─ ⚖️ Naturally scale-invariant (gains and losses both scale by k ⇒ RS unchanged)
   └─ Output: Oscillator [0–100] used in conjunction with trend filters

3️⃣ MACD – MOVING AVERAGE CONVERGENCE DIVERGENCE [✅ JIT-ACCELERATED]
   ├─ Purpose: Identify trend direction, strength, and potential reversals
   ├─ Components:
   │  • MACD Line     : EMA(fast) − EMA(slow)
   │  • Signal Line   : EMA of MACD Line
   │  • Histogram     : MACD − Signal (momentum accelerator)
   ├─ Parameters:
   │  • macd_fast   : Fast EMA period (default: 12)
   │  • macd_slow   : Slow EMA period (default: 26)
   │  • macd_signal : Signal line EMA period (default: 9)
   ├─ ⚖️ Scale-invariant in the tests used here (EMA is linear ⇒ sign and "rising" comparisons
   │     are preserved under multiplication by k > 0; no absolute thresholds are used)
   └─ Output: Trend confirmation + momentum divergence signals

4️⃣ ATR-14 – AVERAGE TRUE RANGE (Wilder's Method) [✅ JIT-ACCELERATED]
   ├─ Purpose: Measure per-candle volatility to build a DYNAMIC (adaptive) target threshold
   ├─ True Range: max(High−Low, |High−PrevClose|, |Low−PrevClose|)
   ├─ Smoothing : Wilder RMA (alpha = 1/14), seeded with the SMA of the first 14 TR values
   ├─ Activation: `--threshold-atr-14-pct MULT` (default: None → static `--threshold-pct` is used)
   ├─ Formula   : ATR%(t)          = ATR14(t) / Close(t)                ← dimensionless
   │              threshold_pct(t) = MULT × ATR%(t)
   │              ⇒ target level(t) = Close(t) + MULT × ATR14(t)
   │              ⇒ for bearish modes use a NEGATIVE MULT (same convention as `--threshold-pct`)
   ├─ Warm-up   : the first 13 bars have no ATR ⇒ their labels are NaN (excluded, never fake losses)
   └─ Output    : extra columns `ATR14`, `ATRPct`, (`ATRBaseline`, `ATRRelVol`), `ThresholdPct`

5️⃣ TARGET LABELING STRATEGIES (Forecast Ground Truth)
   ├─ Purpose: Define what constitutes a "successful" prediction
   ├─ Eleven Modes:
   │  • "exact"      : Price must exceed threshold EXACTLY at t + lookahead_bars
   │  • "any"        : Price must exceed threshold ANYWHERE in [t+1, t+lookahead_bars]
   │  • "any_half_B" : Price must exceed threshold in SECOND HALF of window [t+B//2+1, t+B]
   │  • "any_half_B_for_sell" : Price must drop below threshold in SECOND HALF of window [t+B//2+1, t+B]
   │  • "floor"      : Price must NEVER fall below threshold in [t+1, t+lookahead_bars]
   │  • "short_any"  : Price must drop below threshold ANYWHERE in [t+1, t+lookahead_bars]
   │  • "ceiling"    : Price must NEVER rise above threshold in [t+1, t+lookahead_bars]
   │  • "any_2B"     : Price must exceed threshold in the LAST TWO BARS of the window [t+B-1, t+B]
   │  • "any_2B_for_sell" : Price must drop below threshold in the LAST TWO BARS of the window [t+B-1, t+B]
   │  • "any_4B"     : Price must exceed threshold in the LAST FOUR BARS of the window [t+B-3, t+B]
   │  • "any_4B_for_sell" : Price must drop below threshold in the LAST FOUR BARS of the window [t+B-3, t+B]
   ├─ Parameters:
   │  • lookahead_bars        : Forecast horizon in bars (default: 5)
   │  • threshold_pct         : Minimum price move to trigger positive label (default: 0.01 = 1%)
   │  • threshold_atr_14_pct  : If set, REPLACES threshold_pct with MULT × ATR14(t) / Close(t)
   │  • atr_normalize_window  : Regime-normalize ATR% by its causal rolling median (fixed OR searched)
   │  • atr_baseline_pct      : Reference ATR% used when normalizing (default: 0.01 = 1%)
   └─ Output: Binary labels (1 = target met, 0 = not met) for signal evaluation

🔎 OPTIMIZING THE REGIME WINDOW (`--optimize-atr-window`)
--------------------------------------------------------
   The normalization window W is a real modelling trade-off:
     • small W (252 ≈ 1y)  → tight equalization across eras, but relvol ≈ 1 always (ATR adds little)
     • large W (2520 ≈10y) → very stable baseline, but lags badly at regime transitions (2008, 2020)
   Instead of guessing, let Optuna search it:
     • `--atr-window-min 252 --atr-window-max 2520 --atr-window-step 63` (≈ quarterly grid, 37 values)
     • `--atr-window-step 252` gives the 10 yearly choices (252, 504, ..., 2520)
   ⚙️ IMPLEMENTATION: labels DEPEND on W, so they can no longer be precomputed once globally.
     • ATR% is computed ONCE on the training set (it does not depend on W)
     • a per-window LABEL CACHE builds threshold + labels only once per distinct W
     • diagnostic columns are skipped during the search (compute_threshold_columns=False)
     • the winning W is stored in best_params + metadata ⇒ `--realtime` reuses it automatically
     • a score-per-window summary table is printed after the search

⚖️ INVARIANCE PROPERTIES (important for multi-decade datasets, e.g. SPX 1960→2026)
----------------------------------------------------------------------------------
✅ PRICE-LEVEL / SCALE INVARIANT LABELS (always, by construction):
   TR is homogeneous of degree 1 in prices and both the SMA seed and Wilder's RMA are linear, so
       ATR(k·P) = k·ATR(P)   ⇒   ATR(k·P)/(k·Close) = ATR(P)/Close
   MULT=-1 means "1 ATR below entry" whether Close=500 (ATR≈5 → −5 pts) or Close=7400 (ATR≈74 → −74 pts).
   Splits, re-basing and currency scaling cancel out.

✅ PRICE-LEVEL / SCALE INVARIANT SIGNALS (when `--one-euro-normalize log|rolling`):
   One-Euro becomes homogeneous (OneEuro(kP) = k·OneEuro(P)), RSI is a ratio, MACD tests are linear
   ⇒ the FULL PIPELINE (Signal AND FutureLabel) is identical at any price scale.
   With `--one-euro-normalize none` (legacy) the signals are NOT invariant.

🔍 `--validate-jit` PROVES all of the above at runtime: it rescales a synthetic OHLC series by
   ×0.01, ×14.8, ×1000 and asserts identical ATR ratios, thresholds, labels AND signals for the
   normalized modes — and prints how many signals the legacy "none" mode flips.

⚠️ NOT VOLATILITY-REGIME INVARIANT by default:
   ATR% itself drifts across decades (≈0.4–0.6% in the 1960s, ≈0.3% in 2017, ≈2–4% in 2008/2020).
   With MULT=-1 the floor is ≈−0.5% in 1962 but ≈−3% in 2008. To equalize the AVERAGE difficulty:

       baseline(t)      = rolling_median(ATR%, W)(t)          ← past bars only (causal, no look-ahead)
       relative_vol(t)  = ATR%(t) / baseline(t)               ≈ 1 in every era
       threshold_pct(t) = MULT × atr_baseline_pct × relative_vol(t)

   ⇒ the threshold averages MULT × atr_baseline_pct in EVERY decade, while still widening on
     relative volatility spikes. With normalization ON, MULT is expressed in multiples of the
     baseline % (not in ATR units anymore). Only the product MULT × baseline_pct matters.

⚙️ SIGNAL GENERATION LOGIC [✅ OPTIONAL JIT]
--------------------------
A trading signal is generated when ALL of the following conditions align:

🟢 LONG SIGNAL (Signal = +1):
   ✓ Price > One-Euro Filter (uptrend confirmation)
   ✓ RSI condition (mode-dependent):
       - momentum: RSI > overbought AND rising vs. previous bar
       - reversion: RSI < oversold AND rising vs. previous bar
   ✓ MACD Histogram > 0 AND increasing vs. previous bar (bullish momentum)

🔴 SHORT SIGNAL (Signal = -1):
   ✓ Price < One-Euro Filter (downtrend confirmation)
   ✓ RSI condition (mode-dependent):
       - momentum: RSI < 50 (bearish territory) AND falling vs. previous bar (relaxed for better short signal generation)
       - reversion: RSI > overbought AND falling vs. previous bar
   ✓ MACD Histogram < 0 AND decreasing vs. previous bar (bearish momentum)

⚪ NO SIGNAL (Signal = 0): Default when conditions are not met
🌙 OVERNIGHT FILTER: Signals entering near market close that extend into the next day are forced to 0 if `--ignore-overnight` is set.
📐 NOTE: The ATR threshold affects LABELS ONLY (the ground truth), never the signal generation logic.

📊 EVALUATION METRICS
---------------------
After signal generation, the system computes:
   • Overall Accuracy     : % of signals where prediction matched actual outcome
   • Long Accuracy        : % of long signals that correctly predicted upward move
   • Short Accuracy       : % of short signals that correctly predicted downward move
   • Signal Frequency     : Total signals generated vs. total bars analyzed

💡 USAGE EXAMPLES
-----------------
   # Legacy behaviour (unchanged, bit-identical to previous versions)
   python script.py --threshold-pct 0.01 --target-type any

   # Dynamic threshold = 1.5 × ATR14 above the entry close (price-level invariant labels)
   python script.py --threshold-atr-14-pct 1.5 --target-type any

   # Dynamic floor = 2.0 × ATR14 BELOW the entry close (negative multiplier, like threshold_pct)
   python script.py --threshold-atr-14-pct -2.0 --target-type floor --optimize-target put_credit

   # FULLY scale-invariant pipeline + FIXED regime window (5 years):
   python script.py --threshold-atr-14-pct -1.0 --atr-normalize-window 1260 --atr-baseline-pct 0.01 \
                    --one-euro-normalize log --target-type exact --lookahead-bars 3 --optimize-target put_credit

   # 🔎 Let Optuna SEARCH the regime window (252→2520, quarterly grid):
   python script.py --threshold-atr-14-pct -1.0 --atr-baseline-pct 0.01 \
                    --optimize-atr-window --atr-window-min 252 --atr-window-max 2520 --atr-window-step 63 \
                    --one-euro-normalize log --one-euro-log-scale 100 \
                    --target-type exact --lookahead-bars 3 --optimize-target put_credit --validate-jit

   # Same but averaging -0.1% instead of -1%:
   python script.py --threshold-atr-14-pct -1.0 --atr-baseline-pct 0.001 ...

====================================================================================================
"""

try:
    from version import sys__name, sys__version
except ImportError:
    # Fallback: dynamically add parent directory to path if 'version' module isn't found
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import numpy as np
import pandas as pd
from functools import lru_cache
from numba import njit, prange
import math
import copy
import matplotlib.pyplot as plt
from typing import Optional, Tuple, Union
import pickle
import argparse
from utils import get_filename_for_dataset
from fetchers.data_factory import factory_load_data
import os
import warnings
import optuna
from sklearn.model_selection import TimeSeriesSplit
import datetime
import sys

# Suppress Optuna & pandas_ta debug logs
optuna.logging.set_verbosity(optuna.logging.WARNING)
pd.options.mode.chained_assignment = None
# ============================================
# 1. ONE-EURO FILTER (Adaptive Smoothing)
# ============================================
from algorithms.one_euro_filter import one_euro_filter
from utils import get_next_step

# ============================================
# GLOBAL CONSTANTS
# ============================================
ATR_PERIOD = 14                    # ATR lookback used by --threshold-atr-14-pct (fixed at 14 by design)
DEFAULT_ATR_BASELINE_PCT = 0.01    # Reference ATR% (1%) used when regime normalization is enabled

# 🔎 Optuna search grid for the ATR regime-normalization window
DEFAULT_ATR_WINDOW_MIN = 252       # ≈ 1 year of daily bars
DEFAULT_ATR_WINDOW_MAX = 2520      # ≈ 10 years of daily bars
DEFAULT_ATR_WINDOW_STEP = 63       # ≈ 1 quarter → 37 distinct values (cache-friendly)

# 🧭 One-Euro input normalization
ONE_EURO_NORMALIZE_MODES = ("none", "log", "rolling")
DEFAULT_ONE_EURO_NORMALIZE = "none"     # legacy behaviour by default (reproducibility)
DEFAULT_ONE_EURO_LOG_SCALE = 100.0      # x = 100·ln(Close) ⇒ dx ≈ percent moves (1% → 1.0)
DEFAULT_ONE_EURO_NORM_WINDOW = 252      # causal rolling-median window for "rolling" mode
DEFAULT_ONE_EURO_REF_LEVEL = 100.0      # reference level for "rolling" mode (x ≈ 100)

# Beta search ranges (dx units differ between legacy points and normalized percent-like units)
ONE_EURO_FACTOR_RANGE_LEGACY = (0.01, 1.0)
ONE_EURO_FACTOR_RANGE_NORMALIZED = (0.1, 100.0)  # sampled log-uniformly

# A threshold can be a scalar (static %) or a per-candle Series (dynamic ATR-based %)
ThresholdLike = Union[float, pd.Series]

# Track tickers for which we already warned about missing High/Low columns
_ATR_FALLBACK_WARNED = set()
_OE_FALLBACK_WARNED = set()


# ============================================
# JIT-ACCELERATED NUMERICAL CORES
# ============================================

@njit(cache=True, fastmath=True)
def _rsi_numba(values: np.ndarray, period: int) -> np.ndarray:
    """Numba-accelerated RSI using Wilder's smoothing method."""
    n = len(values)
    rsi = np.empty(n, dtype=np.float64)
    rsi[:] = np.nan

    if n < 2:
        return rsi

    # Calculate price deltas
    delta = np.empty(n, dtype=np.float64)
    delta[0] = 0.0
    for i in range(1, n):
        delta[i] = values[i] - values[i - 1]

    # Separate gains and losses
    gain = np.zeros(n, dtype=np.float64)
    loss = np.zeros(n, dtype=np.float64)

    for i in range(1, n):
        if delta[i] > 0:
            gain[i] = delta[i]
        else:
            loss[i] = -delta[i]

    # Initial average (simple mean for first period)
    if n > period:
        avg_gain = np.mean(gain[1:period + 1])
        avg_loss = np.mean(loss[1:period + 1])
    else:
        avg_gain = np.mean(gain[1:])
        avg_loss = np.mean(loss[1:])

    # Wilder's smoothing: RSI calculation
    for i in range(period, n):
        if i > period:
            avg_gain = (avg_gain * (period - 1) + gain[i]) / period
            avg_loss = (avg_loss * (period - 1) + loss[i]) / period

        if avg_loss == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))

    return rsi


@njit(cache=True, fastmath=True)
def _ema_numba(values: np.ndarray, span: int) -> np.ndarray:
    """Numba-accelerated exponential moving average (Wilder's style)."""
    n = len(values)
    result = np.empty(n, dtype=np.float64)
    result[:] = np.nan

    if n == 0:
        return result

    # Alpha for EMA: same as pandas ewm(span=span, adjust=False)
    alpha = 2.0 / (span + 1)
    result[0] = values[0]

    for i in range(1, n):
        result[i] = alpha * values[i] + (1.0 - alpha) * result[i - 1]

    return result


@njit(cache=True, fastmath=True)
def _macd_numba(close: np.ndarray, fast: int, slow: int, signal: int) -> tuple:
    """Compute MACD components - returns (macd_line, signal_line, histogram)."""
    ema_fast = _ema_numba(close, fast)
    ema_slow = _ema_numba(close, slow)
    macd_line = np.empty(len(close), dtype=np.float64)

    for i in range(len(close)):
        if np.isnan(ema_fast[i]) or np.isnan(ema_slow[i]):
            macd_line[i] = np.nan
        else:
            macd_line[i] = ema_fast[i] - ema_slow[i]

    signal_line = _ema_numba(macd_line, signal)
    histogram = np.empty(len(close), dtype=np.float64)

    for i in range(len(close)):
        if np.isnan(macd_line[i]) or np.isnan(signal_line[i]):
            histogram[i] = np.nan
        else:
            histogram[i] = macd_line[i] - signal_line[i]

    return macd_line, signal_line, histogram


@njit(cache=True)  # ⚠️ No fastmath here: we rely on strict NaN propagation for the ATR warm-up
def _atr_numba(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """
    Numba-accelerated Average True Range (Wilder's smoothing).

    TR[0] = High[0] - Low[0]                       (no previous close available)
    TR[i] = max(H-L, |H-Cprev|, |L-Cprev|)         for i >= 1
    ATR[period-1] = mean(TR[0:period])             (SMA seed)
    ATR[i] = (ATR[i-1] * (period-1) + TR[i]) / period   (Wilder RMA, alpha = 1/period)

    Bars before index `period-1` are NaN (warm-up).

    ⚖️ HOMOGENEITY: TR is homogeneous of degree 1 and the seed/RMA are linear, therefore
       ATR(k·H, k·L, k·C) == k·ATR(H, L, C). This is what makes ATR/Close scale-invariant.
    """
    n = len(close)
    atr = np.empty(n, dtype=np.float64)
    atr[:] = np.nan

    if n == 0 or period <= 0:
        return atr

    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]

    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        v = hl
        if hc > v:
            v = hc
        if lc > v:
            v = lc
        tr[i] = v

    if n < period:
        return atr

    s = 0.0
    for i in range(period):
        s += tr[i]
    atr[period - 1] = s / period

    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period

    return atr


@njit(cache=True, parallel=True, fastmath=True)
def _generate_candidates_numba(
        close: np.ndarray,
        one_euro: np.ndarray,
        rsi: np.ndarray,
        histogram: np.ndarray,
        rsi_oversold: float,
        rsi_overbought: float,
        rsi_mode_momentum: bool,
) -> np.ndarray:
    """Pass 1: Numba-accelerated candidate signal generation with parallel processing."""
    n = len(close)
    candidates = np.zeros(n, dtype=np.int8)

    for i in prange(1, n):
        # Skip if any required value is NaN
        if (np.isnan(rsi[i]) or np.isnan(histogram[i]) or
                np.isnan(one_euro[i]) or np.isnan(close[i])):
            continue

        # Handle previous values with fallback
        rsi_prev = rsi[i - 1] if not np.isnan(rsi[i - 1]) else rsi[i]
        hist_prev = histogram[i - 1] if not np.isnan(histogram[i - 1]) else histogram[i]

        # RSI condition based on mode
        if rsi_mode_momentum:
            long_rsi = (rsi[i] > rsi_overbought) and (rsi[i] > rsi_prev)
            short_rsi = (rsi[i] < 50.0) and (rsi[i] < rsi_prev)  # Relaxed short momentum: bearish territory and falling
        else:  # reversion mode
            long_rsi = (rsi[i] < rsi_oversold) and (rsi[i] > rsi_prev)
            short_rsi = (rsi[i] > rsi_overbought) and (rsi[i] < rsi_prev)

        # Long signal condition
        if ((close[i] > one_euro[i]) and long_rsi and
                (histogram[i] > 0) and (histogram[i] > hist_prev)):
            candidates[i] = 1
        # Short signal condition
        elif ((close[i] < one_euro[i]) and short_rsi and
              (histogram[i] < 0) and (histogram[i] < hist_prev)):
            candidates[i] = -1

    return candidates


@njit(cache=True, fastmath=True)
def _apply_cooldown(candidates: np.ndarray, cooldown: int) -> np.ndarray:
    """Pass 2: Sequential sweep to enforce minimum bars between signals."""
    n = len(candidates)
    signals = np.zeros(n, dtype=np.int8)
    if cooldown <= 0:
        for i in range(n):
            signals[i] = candidates[i]
        return signals

    last_signal_idx = -cooldown - 1
    for i in range(n):
        if candidates[i] != 0:
            if i - last_signal_idx >= cooldown:
                signals[i] = candidates[i]
                last_signal_idx = i
    return signals


# ============================================
# PANDAS WRAPPERS FOR JIT FUNCTIONS
# ============================================

def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Calculate RSI using Wilder's smoothing - JIT-accelerated core."""
    values = close.to_numpy(dtype=np.float64)
    rsi_array = _rsi_numba(values, period)
    return pd.Series(rsi_array, index=close.index, name='RSI', dtype=float)


def calculate_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """Calculate MACD line, signal line, and histogram - JIT-accelerated core."""
    values = close.to_numpy(dtype=np.float64)
    macd_arr, sig_arr, hist_arr = _macd_numba(values, fast, slow, signal)

    return pd.DataFrame({
        'MACD': pd.Series(macd_arr, index=close.index, dtype=float),
        'Signal': pd.Series(sig_arr, index=close.index, dtype=float),
        'Histogram': pd.Series(hist_arr, index=close.index, dtype=float)
    })


def calculate_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = ATR_PERIOD) -> pd.Series:
    """Calculate ATR (Wilder) - JIT-accelerated core. First `period-1` bars are NaN."""
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    atr_array = _atr_numba(h, l, c, period)
    return pd.Series(atr_array, index=close.index, name=f'ATR{period}', dtype=float)


def _resolve_high_low(df: pd.DataFrame, price_col: str, ticker: str) -> Tuple[pd.Series, pd.Series]:
    """
    Locate the High/Low columns matching `price_col` (e.g. Close_SPY -> High_SPY / Low_SPY).

    Falls back to the close series for both when OHLC is unavailable: the True Range then
    degenerates to |Close(t) - Close(t-1)|, which is still a usable (scale-invariant) volatility proxy.
    """
    close = df[price_col]

    def _find(base: str) -> Optional[pd.Series]:
        candidates = [
            f'{base}_{ticker}',
            base,
            price_col.replace('Close', base),
            f'{base}_{ticker}'.lower(),
            base.lower(),
        ]
        for cand in candidates:
            if cand in df.columns:
                return df[cand]
        # Case-insensitive fuzzy scan (handles odd capitalization / suffixes)
        base_l, tick_l = base.lower(), str(ticker).lower()
        for col in df.columns:
            lc = str(col).lower()
            if lc.startswith(base_l) and (tick_l in lc or lc == base_l):
                return df[col]
        return None

    high = _find('High')
    low = _find('Low')

    if high is None or low is None:
        key = str(ticker)
        if key not in _ATR_FALLBACK_WARNED:
            _ATR_FALLBACK_WARNED.add(key)
            warnings.warn(
                f"[ATR] High/Low columns not found for '{ticker}' "
                f"(looked for High_{ticker}/Low_{ticker}). "
                f"Falling back to close-to-close True Range for ATR-{ATR_PERIOD}.",
                RuntimeWarning,
            )
        high = close if high is None else high
        low = close if low is None else low

    return high.astype(float), low.astype(float)


# ============================================
# 🧭 SCALE-INVARIANT ONE-EURO FILTER INPUT
# ============================================
def _causal_price_scale(close: pd.Series, window: int) -> pd.Series:
    """
    Causal rolling MEDIAN of the close (past bars only, current bar included, NO look-ahead).

    Warm-up bars are filled with an expanding median (also causal). The median is homogeneous
    of degree 1 ⇒ scale(k·P) = k·scale(P), which keeps the "rolling" normalization unit-invariant.
    """
    w = max(2, int(window))
    mp = max(2, min(w, max(2, w // 10)))
    scale = close.rolling(window=w, min_periods=mp).median()
    expanding = close.expanding(min_periods=1).median()
    scale = scale.where(scale.notna(), expanding)
    scale = scale.where(scale > 0.0)
    return scale.rename('OneEuroScale')


def one_euro_filter_normalized(close: pd.Series,
                               one_euro_min: float,
                               one_euro_factor: float,
                               mode: str = DEFAULT_ONE_EURO_NORMALIZE,
                               log_scale: float = DEFAULT_ONE_EURO_LOG_SCALE,
                               norm_window: int = DEFAULT_ONE_EURO_NORM_WINDOW,
                               ref_level: float = DEFAULT_ONE_EURO_REF_LEVEL,
                               ticker: str = "") -> Tuple[np.ndarray, dict]:
    """
    🧭 Apply the One-Euro filter on a SCALE-INVARIANT representation of the price, then map the
       result BACK to price units so that `Close > OneEuro` keeps its exact original meaning.

    mode="none"    : legacy — filter(Close)                                     [NOT scale-invariant]
    mode="log"     : filter(LOG_SCALE·ln Close) → exp(y/LOG_SCALE)              [EXACTLY invariant]
    mode="rolling" : filter(REF_LEVEL·Close/scale) → y·scale/REF_LEVEL          [invariant, causal scale]

    Returns (one_euro_in_price_units, info dict with the effective mode and the scale series).
    """
    values = np.asarray(close.to_numpy(dtype=np.float64))
    info = {'mode': mode, 'scale': None, 'log_scale': log_scale, 'ref_level': ref_level}

    if mode not in ONE_EURO_NORMALIZE_MODES:
        raise ValueError(f"Unknown one_euro_normalize '{mode}'. Valid: {list(ONE_EURO_NORMALIZE_MODES)}")

    if mode == "none":
        out = np.asarray(one_euro_filter(values, one_euro_min, one_euro_factor), dtype=np.float64)
        info['mode'] = 'none'
        return out, info

    if mode == "log":
        if not np.all(values > 0.0):
            key = f"log::{ticker}"
            if key not in _OE_FALLBACK_WARNED:
                _OE_FALLBACK_WARNED.add(key)
                warnings.warn(
                    f"[OneEuro] Non-positive prices found for '{ticker}': log normalization is "
                    f"undefined. Falling back to --one-euro-normalize none (NOT scale-invariant).",
                    RuntimeWarning,
                )
            out = np.asarray(one_euro_filter(values, one_euro_min, one_euro_factor), dtype=np.float64)
            info['mode'] = 'none'
            return out, info

        ls = float(log_scale) if float(log_scale) != 0.0 else DEFAULT_ONE_EURO_LOG_SCALE
        x = ls * np.log(values)
        y = np.asarray(one_euro_filter(x, one_euro_min, one_euro_factor), dtype=np.float64)
        out = np.exp(y / ls)
        info['log_scale'] = ls
        return out, info

    # mode == "rolling"
    scale = _causal_price_scale(close, norm_window)
    scale_vals = scale.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(scale_vals)) or not np.all(scale_vals > 0.0):
        key = f"rolling::{ticker}"
        if key not in _OE_FALLBACK_WARNED:
            _OE_FALLBACK_WARNED.add(key)
            warnings.warn(
                f"[OneEuro] Invalid causal scale for '{ticker}' (NaN/non-positive). "
                f"Falling back to --one-euro-normalize none (NOT scale-invariant).",
                RuntimeWarning,
            )
        out = np.asarray(one_euro_filter(values, one_euro_min, one_euro_factor), dtype=np.float64)
        info['mode'] = 'none'
        info['scale'] = None
        return out, info

    rl = float(ref_level) if float(ref_level) != 0.0 else DEFAULT_ONE_EURO_REF_LEVEL
    x = rl * values / scale_vals
    y = np.asarray(one_euro_filter(x, one_euro_min, one_euro_factor), dtype=np.float64)
    out = y * scale_vals / rl
    info['scale'] = scale
    info['ref_level'] = rl
    return out, info


def _describe_one_euro_mode(mode: str,
                            log_scale: float = DEFAULT_ONE_EURO_LOG_SCALE,
                            norm_window: int = DEFAULT_ONE_EURO_NORM_WINDOW,
                            ref_level: float = DEFAULT_ONE_EURO_REF_LEVEL) -> str:
    """Human-readable description of the One-Euro input normalization mode."""
    if mode == "log":
        return (f"LOG-normalized: x = {log_scale:g}·ln(Close), OneEuro = exp(y/{log_scale:g}) "
                f"[EXACTLY scale-invariant]")
    if mode == "rolling":
        return (f"ROLLING-normalized: x = {ref_level:g}·Close/median(Close,{int(norm_window)}), "
                f"OneEuro = y·median/{ref_level:g} [scale-invariant, causal]")
    return "RAW price (legacy) [NOT scale-invariant]"


# ============================================
# ⚖️ SCALE-INVARIANT VOLATILITY THRESHOLD
# ============================================
def compute_atr_pct(df: pd.DataFrame, price_col: str, ticker: str,
                    period: int = ATR_PERIOD) -> Tuple[pd.Series, pd.Series]:
    """
    ⚖️ Return (ATR, ATR%) where ATR% = ATR / Close is DIMENSIONLESS.

    Because ATR(k·prices) = k·ATR(prices), the ratio ATR% is invariant to the price level:
    SPX 500 with ATR 5 and SPX 7400 with ATR 74 both give ATR% = 1%.

    🔎 NOTE: ATR% does NOT depend on the normalization window ⇒ compute it ONCE and reuse it
       for every candidate window during the Optuna search.
    """
    close = df[price_col].astype(float)
    high, low = _resolve_high_low(df, price_col, ticker)
    atr = calculate_atr(high, low, close, period)
    safe_close = close.where(close > 0.0)  # guard against 0/negative prices -> NaN -> excluded bar
    atr_pct = (atr / safe_close).rename('ATRPct')
    return atr, atr_pct


def rolling_atr_baseline(atr_pct: pd.Series, window: Optional[int],
                         min_periods: Optional[int] = None) -> Optional[pd.Series]:
    """
    ⚖️ Causal rolling MEDIAN of ATR% (past bars only, current bar included, NO look-ahead).

    Used to normalize the volatility regime across decades: ATR% / baseline ≈ 1 in every era.
    Returns None when normalization is disabled. Non-positive/NaN baselines become NaN.
    """
    if window is None or int(window) <= 1:
        return None
    w = int(window)
    mp = int(min_periods) if min_periods else max(ATR_PERIOD, w // 5)
    mp = max(1, min(mp, w))
    baseline = atr_pct.rolling(window=w, min_periods=mp).median()
    baseline = baseline.where(baseline > 0.0)
    return baseline.rename('ATRBaseline')


def atr_baseline_min_periods(window: int) -> int:
    """🔎 Warm-up length implied by a normalization window (used to report excluded bars)."""
    w = int(window)
    return max(1, min(w, max(ATR_PERIOD, w // 5)))


def threshold_from_atr_pct(atr_pct: pd.Series,
                           threshold_atr_14_pct: float,
                           normalize_window: Optional[int] = None,
                           baseline_pct: float = DEFAULT_ATR_BASELINE_PCT) -> pd.Series:
    """
    🔎 FAST PATH: build the per-candle threshold from an ALREADY-COMPUTED ATR% series.

    This is the single source of truth for the threshold formula, and it lets the Optuna search
    vary the normalization window without recomputing the ATR itself.
    """
    baseline = rolling_atr_baseline(atr_pct, normalize_window)
    if baseline is not None:
        thr = float(threshold_atr_14_pct) * float(baseline_pct) * (atr_pct / baseline)
    else:
        thr = float(threshold_atr_14_pct) * atr_pct
    return thr.rename('ThresholdPct')


def compute_threshold_details(df: pd.DataFrame, price_col: str, ticker: str,
                              threshold_atr_14_pct: float,
                              period: int = ATR_PERIOD,
                              normalize_window: Optional[int] = None,
                              baseline_pct: float = DEFAULT_ATR_BASELINE_PCT) -> dict:
    """
    ⚖️ Build the DYNAMIC per-candle threshold. Both variants are PRICE-LEVEL INVARIANT.

    RAW (normalize_window=None) — multiplier expressed in ATR units:
        threshold_pct(t) = MULT × ATR%(t)
        target level(t)  = Close(t) + MULT × ATR_period(t)

    REGIME-NORMALIZED (normalize_window=W) — multiplier expressed in multiples of baseline_pct:
        baseline(t)      = rolling_median(ATR%, W)(t)        (causal)
        relative_vol(t)  = ATR%(t) / baseline(t)             ≈ 1 in every decade
        threshold_pct(t) = MULT × baseline_pct × relative_vol(t)
        ⇒ average threshold ≈ MULT × baseline_pct in EVERY era (1960s == 2020s)

    Use a NEGATIVE multiplier for floor / ceiling / *_for_sell modes (same convention as --threshold-pct).

    Returns dict with keys: atr, atr_pct, baseline, relative_vol, threshold
    """
    atr, atr_pct = compute_atr_pct(df, price_col, ticker, period)
    baseline = rolling_atr_baseline(atr_pct, normalize_window)
    threshold = threshold_from_atr_pct(atr_pct, threshold_atr_14_pct, normalize_window, baseline_pct)
    relative_vol = (atr_pct / baseline).rename('ATRRelVol') if baseline is not None else None
    return {
        'atr': atr,
        'atr_pct': atr_pct,
        'baseline': baseline,
        'relative_vol': relative_vol,
        'threshold': threshold,
    }


def compute_atr_threshold(df: pd.DataFrame, price_col: str, ticker: str,
                          threshold_atr_14_pct: float,
                          period: int = ATR_PERIOD,
                          normalize_window: Optional[int] = None,
                          baseline_pct: float = DEFAULT_ATR_BASELINE_PCT) -> Tuple[pd.Series, pd.Series]:
    """Backwards-compatible wrapper: returns (threshold_pct_series, atr_series)."""
    details = compute_threshold_details(
        df=df, price_col=price_col, ticker=ticker,
        threshold_atr_14_pct=threshold_atr_14_pct, period=period,
        normalize_window=normalize_window, baseline_pct=baseline_pct,
    )
    return details['threshold'], details['atr']


# ============================================
# MODEL SAVING & LOADING & REAL-TIME EXECUTION
# ============================================
def load_model(model_path: str) -> dict:
    """Load a saved model file and return its parameters."""
    import os
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with open(model_path, 'rb') as f:
        model_data = pickle.load(f)
    return model_data


def save_best_model(output_dir, best_params, metrics_train, metrics_val, args, signal_density, command_line):
    """Save the best model parameters and metadata to a pickle file."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.optimize_target == "put_credit":
        metric = "long_accuracy"
    elif args.optimize_target == "call_credit":
        metric = "short_accuracy"
    else:
        metric = "accuracy"
    score = metrics_val.get(metric, 0.0)

    # Encode the threshold mode in the filename (static % vs ATR multiplier vs normalized ATR)
    threshold_atr_14_pct = getattr(args, 'threshold_atr_14_pct', None)
    # 🔎 best_params wins: the window may have been OPTIMIZED by Optuna
    atr_normalize_window = best_params.get('atr_normalize_window', getattr(args, 'atr_normalize_window', None))
    atr_baseline_pct = getattr(args, 'atr_baseline_pct', DEFAULT_ATR_BASELINE_PCT)
    if threshold_atr_14_pct is not None:
        threshold_tag = f"thATR{ATR_PERIOD}x{threshold_atr_14_pct:.4f}"
        if atr_normalize_window:
            threshold_tag += f"nw{int(atr_normalize_window)}bp{atr_baseline_pct:.4f}"
    else:
        threshold_tag = f"th{args.threshold_pct:.5f}"

    # 🧭 Encode the One-Euro normalization mode
    oe_mode = getattr(args, 'one_euro_normalize', DEFAULT_ONE_EURO_NORMALIZE)
    oe_log_scale = getattr(args, 'one_euro_log_scale', DEFAULT_ONE_EURO_LOG_SCALE)
    oe_norm_window = getattr(args, 'one_euro_norm_window', DEFAULT_ONE_EURO_NORM_WINDOW)
    oe_ref_level = getattr(args, 'one_euro_ref_level', DEFAULT_ONE_EURO_REF_LEVEL)
    if oe_mode == "log":
        oe_tag = f"__oelog{oe_log_scale:g}"
    elif oe_mode == "rolling":
        oe_tag = f"__oeroll{int(oe_norm_window)}r{oe_ref_level:g}"
    else:
        oe_tag = ""

    model_name = f"oerh2027__m{metric}__la{args.lookahead_bars}__{threshold_tag}__tt{args.target_type}__twr{score:.4f}__sd{signal_density:.4f}__ds{args.dataset_id}__cdb{best_params.get('cooldown_bars', 0)}__{args.ticker}{oe_tag}__{timestamp}.pkl"
    model_filename = os.path.join(output_dir, model_name)
    model_data = {
        'best_params': best_params,
        'metadata': {
            'lookahead_bars': args.lookahead_bars,
            'dataset_id': args.dataset_id,
            'ticker': args.ticker,
            'threshold_pct': args.threshold_pct,
            'threshold_atr_14_pct': threshold_atr_14_pct,   # None => static threshold mode
            'atr_period': ATR_PERIOD,
            'atr_normalize_window': atr_normalize_window,   # effective (possibly optimized) window
            'atr_baseline_pct': atr_baseline_pct,
            'atr_window_optimized': bool(getattr(args, 'optimize_atr_window', False)),
            'one_euro_normalize': oe_mode,                  # 🧭 none | log | rolling
            'one_euro_log_scale': oe_log_scale,
            'one_euro_norm_window': oe_norm_window,
            'one_euro_ref_level': oe_ref_level,
            'target_type': args.target_type,
            'metric': metric,
            'ignore_overnight': getattr(args, 'ignore_overnight', False)
        },
        'user_attrs': {
            'signal_ratio': signal_density,
            'metric_used': metric,
            'train_long_win_rate': metrics_train.get('long_accuracy', 0.0),
            'val_long_win_rate': metrics_val.get('long_accuracy', 0.0),
            'train_short_win_rate': metrics_train.get('short_accuracy', 0.0),
            'val_short_win_rate': metrics_val.get('short_accuracy', 0.0),
            'train_accuracy': metrics_train.get('accuracy', 0.0),
            'val_accuracy': metrics_val.get('accuracy', 0.0),
        },
        'command_line': command_line,
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(model_filename, 'wb') as f:
        pickle.dump(model_data, f)

    print(f"\n💾 Best model saved as: {model_filename}")


def _describe_target_mode(target_type: str, lookahead_bars: int) -> str:
    """Human-readable description of a target labeling mode (used by --realtime)."""
    B = lookahead_bars
    if target_type == "any":
        return f"any point in window [t+1, t+{B}]"
    if target_type == "any_half_B":
        return f"any point in second half [t+{B // 2 + 1}, t+{B}]"
    if target_type == "any_half_B_for_sell":
        return f"any point in second half [t+{B // 2 + 1}, t+{B}] (bearish)"
    if target_type == "floor":
        return f"NEVER falls below floor [t+1, t+{B}] 🛡️"
    if target_type == "short_any":
        return f"price drops below threshold ANYWHERE in window [t+1, t+{B}] 📉"
    if target_type == "ceiling":
        return f"NEVER rises above ceiling [t+1, t+{B}] 🧢"
    if target_type == "any_2B":
        win_size = min(2, B)
        first = B - win_size + 1
        return f"only the LAST {win_size} bar(s) count: price exceeds threshold in [t+{first}, t+{B}] 🎯"
    if target_type == "any_2B_for_sell":
        win_size = min(2, B)
        first = B - win_size + 1
        return f"only the LAST {win_size} bar(s) count: price drops below threshold in [t+{first}, t+{B}] 📉"
    if target_type == "any_4B":
        win_size = min(4, B)
        first = B - win_size + 1
        return f"only the LAST {win_size} bar(s) count: price exceeds threshold in [t+{first}, t+{B}] 🎯"
    if target_type == "any_4B_for_sell":
        win_size = min(4, B)
        first = B - win_size + 1
        return f"only the LAST {win_size} bar(s) count: price drops below threshold in [t+{first}, t+{B}] 📉"
    return "exact future point"


def _describe_threshold_mode(threshold_pct: float, threshold_atr_14_pct: Optional[float],
                             normalize_window: Optional[int] = None,
                             baseline_pct: float = DEFAULT_ATR_BASELINE_PCT) -> str:
    """Human-readable description of the active threshold mode."""
    if threshold_atr_14_pct is None:
        return f"{threshold_pct * 100:.4f}% of close [static]"
    if normalize_window:
        return (f"{threshold_atr_14_pct:g} × {baseline_pct:.4%} × [ATR% / rolling_median(ATR%, {int(normalize_window)})] "
                f"[dynamic, regime-normalized, scale-invariant]")
    return (f"ATR({ATR_PERIOD}) × {threshold_atr_14_pct:g} "
            f"[dynamic, scale-invariant; replaces --threshold-pct]")


def run_realtime(model_path: str, output_signal_only: bool, verbose: bool, clip_n: int, use_realtime_data: bool, return_values_as_dict: bool):
    """Run forecast in real-time mode using saved model parameters."""
    # Load model
    model_data = load_model(model_path)
    command_line = model_data['command_line'] if 'command_line' in model_data else ""
    params = model_data['best_params']
    metadata = model_data.get('metadata', {})
    assert 'lookahead_bars' in metadata
    lookahead_bars = params.get('lookahead_bars', metadata.get('lookahead_bars', 5))
    dataset_id = metadata.get('dataset_id')
    ticker = metadata.get('ticker')

    df = factory_load_data(_dataset_id=dataset_id, _ticker=ticker, _args={"clip_n": clip_n, "realtime": use_realtime_data})
    assert isinstance(df.columns, pd.MultiIndex)
    df.columns = ['_'.join(str(c) for c in col).strip('_') for col in df.columns]
    price_col = f'Close_{ticker}'

    test_signal_ratio = model_data['user_attrs']['signal_ratio']  # C'est la valeur de test
    metric_used = model_data['user_attrs']['metric_used']
    assert 'threshold_pct' in metadata
    threshold_pct = params.get('threshold_pct', metadata.get('threshold_pct', 0.))
    # Dynamic ATR-based threshold multiplier (None => static threshold_pct mode)
    threshold_atr_14_pct = params.get('threshold_atr_14_pct', metadata.get('threshold_atr_14_pct', None))
    # 🔎 params first: the window may have been optimized by Optuna
    atr_normalize_window = params.get('atr_normalize_window', metadata.get('atr_normalize_window', None))
    atr_baseline_pct = params.get('atr_baseline_pct', metadata.get('atr_baseline_pct', DEFAULT_ATR_BASELINE_PCT))
    # 🧭 One-Euro input normalization (old models default to legacy "none")
    oe_mode = params.get('one_euro_normalize', metadata.get('one_euro_normalize', DEFAULT_ONE_EURO_NORMALIZE))
    oe_log_scale = params.get('one_euro_log_scale', metadata.get('one_euro_log_scale', DEFAULT_ONE_EURO_LOG_SCALE))
    oe_norm_window = params.get('one_euro_norm_window', metadata.get('one_euro_norm_window', DEFAULT_ONE_EURO_NORM_WINDOW))
    oe_ref_level = params.get('one_euro_ref_level', metadata.get('one_euro_ref_level', DEFAULT_ONE_EURO_REF_LEVEL))

    if metric_used == 'long_accuracy':
        train_win_rate = model_data['user_attrs']['train_long_win_rate']
        val_win_rate = model_data['user_attrs']['val_long_win_rate']
    elif metric_used == 'short_accuracy':
        train_win_rate = model_data['user_attrs']['train_short_win_rate']
        val_win_rate = model_data['user_attrs']['val_short_win_rate']
    elif metric_used == 'accuracy':
        train_win_rate = model_data['user_attrs'].get('train_accuracy', 0.0)
        val_win_rate = model_data['user_attrs'].get('val_accuracy', 0.0)
    else:
        print(model_data)
        assert False, f"TODO: {metric_used}"
    if verbose:
        print(f"\n🛠 Command Line: {command_line}")
        print(f"\n📊 Dataset Loaded: {ticker} | {dataset_id} | Lookahead {lookahead_bars} bars | {metric_used} @ {threshold_pct:.4%}")
        if threshold_atr_14_pct is not None:
            print(f"   ⚖️ Threshold mode: {_describe_threshold_mode(threshold_pct, threshold_atr_14_pct, atr_normalize_window, atr_baseline_pct)}")
            if metadata.get('atr_window_optimized', False):
                print(f"   🔎 Regime window was OPTIMIZED by Optuna: W={atr_normalize_window}")
        print(f"   🧭 One-Euro input: {_describe_one_euro_mode(oe_mode, oe_log_scale, oe_norm_window, oe_ref_level)}")
        print(f"   Bars: {len(df):,} | Range: {df.index[0].strftime('%Y%m%d_%H%M')}  ->  {df.index[-1].strftime('%Y%m%d_%H%M')} | Train Win Rate: {train_win_rate:.2%} "
              f":: Test Win Rate: {val_win_rate:.2%} @{test_signal_ratio:.2%} signal density")
        if use_realtime_data: print(f"   Using realtime data (actual value is {df.iloc[-1][price_col]:.1f})")

    # Determine minimum history needed for indicators
    assert 'rsi_period' in params and 'macd_slow' in params
    min_history = max(
        params.get('rsi_period', 14),
        params.get('macd_slow', 26),
        params.get('rsi_period', 14) + params.get('macd_slow', 26),  # safety margin
        100
    )
    # Wilder's ATR needs a longer warm-up to converge (recursive smoothing)
    if threshold_atr_14_pct is not None:
        min_history = max(min_history, ATR_PERIOD * 20)
        # Regime normalization needs enough history to fill the rolling baseline window
        if atr_normalize_window:
            min_history = max(min_history, int(atr_normalize_window) + ATR_PERIOD + 10)
    # 🧭 Rolling One-Euro normalization needs a stabilized causal scale
    if oe_mode == "rolling":
        min_history = max(min_history, int(oe_norm_window) * 2)

    # Get latest window of data (needed for indicator calculations)
    latest_df = df.iloc[-min_history:].copy()

    # Extract parameters for run_forecast (filter only valid ones)
    valid_params = {k: v for k, v in params.items() if k in [
        'rsi_period', 'rsi_oversold', 'rsi_overbought', 'rsi_mode',
        'macd_fast', 'macd_slow', 'macd_signal',
        'one_euro_min', 'one_euro_factor',
        'one_euro_normalize', 'one_euro_log_scale', 'one_euro_norm_window', 'one_euro_ref_level',
        'lookahead_bars', 'threshold_pct', 'threshold_atr_14_pct',
        'atr_normalize_window', 'atr_baseline_pct', 'target_type', 'cooldown_bars'
    ]}
    assert 'target_type' in metadata
    target_type = metadata['target_type']
    ignore_overnight = metadata.get('ignore_overnight', False)
    valid_params.update({'target_type': target_type, 'ignore_overnight': ignore_overnight})
    valid_params['threshold_atr_14_pct'] = threshold_atr_14_pct
    valid_params['atr_normalize_window'] = atr_normalize_window
    valid_params['atr_baseline_pct'] = atr_baseline_pct
    valid_params['one_euro_normalize'] = oe_mode
    valid_params['one_euro_log_scale'] = oe_log_scale
    valid_params['one_euro_norm_window'] = oe_norm_window
    valid_params['one_euro_ref_level'] = oe_ref_level

    # Run forecast on the window
    df_results, _ = run_forecast(
        df=latest_df,
        price_col=price_col,
        ticker=str(ticker),
        **valid_params
    )

    # Get the very latest signal
    latest_row = df_results.iloc[-1]
    signal = latest_row['Signal']
    current_price = latest_row[price_col]
    current_date = latest_row.name  # Index is datetime

    # In ATR mode, the effective threshold is candle-specific (and scale-invariant)
    atr14_value = None
    atr_pct_value = None
    atr_baseline_value = None
    atr_relvol_value = None
    if threshold_atr_14_pct is not None:
        atr14_value = float(latest_row['ATR14']) if 'ATR14' in df_results.columns else float('nan')
        atr_pct_value = float(latest_row['ATRPct']) if 'ATRPct' in df_results.columns else float('nan')
        if 'ATRBaseline' in df_results.columns:
            atr_baseline_value = float(latest_row['ATRBaseline'])
        if 'ATRRelVol' in df_results.columns:
            atr_relvol_value = float(latest_row['ATRRelVol'])
        dynamic_pct = float(latest_row['ThresholdPct']) if 'ThresholdPct' in df_results.columns else float('nan')
        if np.isfinite(dynamic_pct):
            threshold_pct = dynamic_pct
        else:
            if verbose:
                print(f"⚠️  ATR({ATR_PERIOD}) threshold unavailable on the latest bar "
                      f"(insufficient/invalid history for ATR or baseline). "
                      f"Falling back to static threshold {threshold_pct:.4%}.")

    # Get config values (prefer params, fallback to metadata)
    assert 'metric' in metadata
    the_metric = params.get('metric', metadata.get('metric', 'long_accuracy'))
    assert the_metric == metric_used

    # Handle signal safely whether it's scalar or array
    if hasattr(signal, 'item'):
        signal = signal.item()
    elif hasattr(signal, 'values'):
        signal = signal.values[0]
    signal = int(signal)

    if signal == 1 and the_metric in ['long_accuracy', 'accuracy']:
        signal = 1
    elif signal == -1 and the_metric in ['short_accuracy', 'accuracy']:  # Sell signal
        signal = -1
    else:
        signal = 0

    # Calculate target price and date
    if signal == 1:
        target_price = current_price * (1 + threshold_pct)
        direction = "BuySignal"
        operator = ">"
    elif signal == -1:  # Sell signal
        target_price = current_price * (1 - threshold_pct)
        direction = "SellSignal"
        operator = "<"
    else:
        target_price = None
        direction = "NoSignal"
        operator = ""

    # Estimate target date
    target_date = get_next_step(the_date=current_date, dataset_id=dataset_id, nn=lookahead_bars)

    # Format output
    ticker_display = ticker if ticker != "^GSPC" else "SPX500"
    if threshold_atr_14_pct is not None and np.isfinite(threshold_pct):
        pts = current_price * threshold_pct
        if atr_normalize_window and atr_relvol_value is not None and np.isfinite(atr_relvol_value):
            threshold_display = (f"{threshold_atr_14_pct:g} × {atr_baseline_pct:.4%} × relvol {atr_relvol_value:.3f} "
                                 f"= {pts:+.2f} pts ({threshold_pct * 100:+.4f}%) "
                                 f"[ATR%={atr_pct_value:.4%}, baseline={atr_baseline_value:.4%}, W={int(atr_normalize_window)}]")
        elif atr14_value is not None and np.isfinite(atr14_value):
            threshold_display = (f"ATR({ATR_PERIOD})={atr14_value:.4f} ({atr_pct_value:.4%} of close) × {threshold_atr_14_pct:g} "
                                 f"= {pts:+.2f} pts ({threshold_pct * 100:+.4f}%)")
        else:
            threshold_display = f"{threshold_pct * 100:.4f}%"
    else:
        threshold_display = f"{threshold_pct * 100:.4f}%"

    if verbose:
        if output_signal_only:
            # Minimal output for automation/scripts
            if signal == 1:
                print(f"BUY|{current_date.strftime('%Y-%m-%d')}|{current_price:.2f}|+{lookahead_bars}bars|{target_price:.2f}")
            elif signal == -1:
                print(f"SELL|{current_date.strftime('%Y-%m-%d')}|{current_price:.2f}|+{lookahead_bars}bars|{target_price:.2f}")
            else:
                print(f"HOLD|{current_date.strftime('%Y-%m-%d')}|{current_price:.2f}")
        else:
            # Human-readable output
            if signal != 0:
                target_mode_desc = _describe_target_mode(target_type, lookahead_bars)
                print(f"\n🎯 Real-Time Signal Detected:")
                print(f"On {current_date.strftime('%Y-%m-%d_%H%M')} {ticker_display} is at {current_price:.2f} and {direction} activated for +{lookahead_bars}Bars , {ticker_display} {operator} {target_price:.2f} on {target_date.strftime('%Y-%m-%d_%H%M')}")
                print(f"   Threshold: {threshold_display} | Target Mode: '{target_type}' ({target_mode_desc}) | Model: {os.path.basename(model_path)}\n")
            else:
                print(f"\n⏸️  No signal on {current_date.strftime('%Y-%m-%d_%H%M')}: {ticker_display} at {current_price:.2f}")
                print(f"   (Threshold: {threshold_display}, Lookahead: {lookahead_bars} bars, Target Mode: '{target_type}', Metric: {the_metric})\n")
    if return_values_as_dict:
        return {"signal": signal,
                "current_price": current_price,
                "current_date": current_date.strftime("%Y-%m-%d"),
                "target_price": target_price,
                "target_date": target_date,
                "train_win_rate": train_win_rate,
                "val_win_rate": val_win_rate,
                "threshold_pct": threshold_pct,
                "threshold_atr_14_pct": threshold_atr_14_pct,
                "atr_normalize_window": atr_normalize_window,
                "atr_baseline_pct": atr_baseline_pct,
                "atr14": atr14_value,
                "atr_pct": atr_pct_value,
                "atr_baseline": atr_baseline_value,
                "atr_relvol": atr_relvol_value,
                "one_euro_normalize": oe_mode,
                "metric_target_type": f"{metric_used}::{target_type}",
                "dataset_id": dataset_id,
                "ticker": ticker,
                "lookahead_bars": lookahead_bars, }
    else:
        return signal, current_price, current_date.strftime('%Y-%m-%d'), target_price, target_date, train_win_rate, val_win_rate, threshold_pct, f"{metric_used}::{target_type}", dataset_id, ticker, lookahead_bars


# ============================================
# 4. LOOK-AHEAD LABELING (Forecast Target)
# ============================================
# NOTE: every `threshold_pct` argument below accepts EITHER a float (static %)
#       OR a pd.Series aligned on `close.index` (dynamic ATR-based % per candle).
#       `close * (1 + threshold_pct)` broadcasts element-wise in both cases.
def create_target_exact(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """Exact: Checks price exactly at t + lookahead_bars"""
    future_close = close.shift(-lookahead_bars)
    labels = (future_close > close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan
    return labels


def create_target_any(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    Any: Checks if price EXCEEDS threshold at ANY point from t to t+lookahead_bars.
    Uses a forward-looking rolling maximum for efficient vectorized computation.
    """
    # Version optimisée (Exclut le prix actuel t, regarde uniquement de t+1 à t+lookahead_bars)
    future_max = close.iloc[::-1].rolling(window=lookahead_bars, min_periods=lookahead_bars).max().iloc[::-1].shift(-1)

    # True if max in window > threshold
    labels = (future_max > close * (1 + threshold_pct)).astype(float)

    # Mask out last lookahead_bars where future data is incomplete
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_any_at_half_B(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    Any at half B: Checks if price EXCEEDS threshold at ANY point from t+B//2+1 to t+B.
    (i.e., the second half of the lookahead window, excluding the midpoint itself)
    Uses a forward-looking rolling maximum for efficient vectorized computation.

    Parameters
    ----------
    close : pd.Series
        Closing prices series
    lookahead_bars : int
        Number of bars to look ahead (B)
    threshold_pct : float or pd.Series, optional
        Percentage threshold for target (default: 0.0). A Series means a per-candle
        (ATR-based) threshold.

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold exceeded in window, 0 otherwise), with NaN for incomplete windows
    """
    half_B = lookahead_bars // 2
    window_size = lookahead_bars - half_B  # Size of window from t+half_B+1 to t+B inclusive

    # Handle edge case where window would be empty
    if window_size <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    # Get max over the window [t+half_B+1, t+B] for each t
    # Reverse series, apply rolling max, reverse back, then shift to align window
    future_max = close.iloc[::-1].rolling(window=window_size, min_periods=window_size).max().iloc[::-1].shift(-(half_B + 1))

    # True if max in window > threshold
    labels = (future_max > close * (1 + threshold_pct)).astype(float)

    # Mask out last lookahead_bars where future data is incomplete
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_any_at_half_B_for_sell(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    Any at half B (bearish): Checks if price DROPS BELOW threshold at ANY point
    from t+B//2+1 to t+B (i.e., the second half of the lookahead window).
    Uses a forward-looking rolling minimum for efficient vectorized computation.

    Parameters
    ----------
    close : pd.Series
        Closing prices series
    lookahead_bars : int
        Number of bars to look ahead (B)
    threshold_pct : float or pd.Series, optional
        Percentage threshold for target (default: 0.0)

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold breached in window, 0 otherwise), with NaN for incomplete windows
    """
    half_B = lookahead_bars // 2
    window_size = lookahead_bars - half_B  # Size of window from t+half_B+1 to t+B inclusive

    # Handle edge case where window would be empty
    if window_size <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    # Get MIN over the window [t+half_B+1, t+B] for each t
    # Reverse series, apply rolling min, reverse back, then shift to align window
    future_min = close.iloc[::-1].rolling(window=window_size, min_periods=window_size).min().iloc[::-1].shift(-(half_B + 1))

    # True if min in window < threshold
    labels = (future_min < close * (1 + threshold_pct)).astype(float)

    # Mask out last lookahead_bars where future data is incomplete
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_floor(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    FLOOR MODE: Label = 1 only if price NEVER falls below threshold
    throughout the entire lookahead window [t+1, t+B].

    Ideal for put credit spreads / defined-risk bullish strategies where you profit
    if price stays ABOVE your short put strike (the "floor").

    ⚠️ IMPORTANT: Use NEGATIVE threshold_pct for floor mode!
       • threshold_pct = -0.015 means floor = entry_price × 0.985 (1.5% below entry)
       • Label = 1 only if price MINIMUM in window > floor level
       • With --threshold-atr-14-pct, use a NEGATIVE multiplier (e.g. -2.0):
         floor = entry_price − 2.0 × ATR14(entry bar)

    Parameters
    ----------
    close : pd.Series
        Closing prices series
    lookahead_bars : int
        Number of bars to look ahead (B)
    threshold_pct : float or pd.Series, optional
        Percentage threshold for floor (default: 0.0)
        For floor protection: use NEGATIVE value (e.g., -0.015 = -1.5% floor)

    Returns
    -------
    pd.Series
        Binary labels (1 if price NEVER fell below floor, 0 otherwise),
        with NaN for incomplete windows
    """
    # Get MINIMUM price in forward window [t+1, t+lookahead_bars]
    # Reverse series → rolling min → reverse back → shift to exclude current bar
    future_min = close.iloc[::-1].rolling(window=lookahead_bars, min_periods=lookahead_bars).min().iloc[::-1].shift(-1)

    # Label = 1 if minimum stays ABOVE floor level throughout window
    # floor_level = entry_price × (1 + threshold_pct)
    # For threshold_pct = -0.015: floor = entry × 0.985
    labels = (future_min > close * (1 + threshold_pct)).astype(float)

    # Mask out last lookahead_bars where future data is incomplete
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_short_any(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    SHORT ANY MODE: Checks if price DROPS below threshold at ANY point from t+1 to t+lookahead_bars.
    A win (1) means the price successfully dropped by threshold_pct.
    Symmetrical to "any" mode but for short targets.
    """
    future_min = close.iloc[::-1].rolling(window=lookahead_bars, min_periods=lookahead_bars).min().iloc[::-1].shift(-1)
    # For shorts, we want the minimum to be LOWER than (1 + threshold_pct)
    labels = (future_min < close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan
    return labels


def create_target_ceiling(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    CEILING MODE: Label = 1 only if price NEVER rises above the ceiling.
    Ideal for call credit spreads / defined-risk bearish strategies.
    Symmetrical to "floor" mode but for short targets.
    """
    future_max = close.iloc[::-1].rolling(window=lookahead_bars, min_periods=lookahead_bars).max().iloc[::-1].shift(-1)
    # Label = 1 if maximum stays BELOW ceiling level
    labels = (future_max < close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan
    return labels


def create_target_any_last_2B(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    ANY-2B MODE ("any_2B"): Label = 1 if the price EXCEEDS the threshold at ANY point
    inside the LAST TWO BARS of the lookahead window, i.e. [t+B-1, t+B].

    Parameters
    ----------
    close : pd.Series
        Closing prices series.
    lookahead_bars : int
        Number of bars to look ahead (B).
    threshold_pct : float or pd.Series, optional
        Percentage threshold for the target (default: 0.0).

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold exceeded within the last 2 bars, 0 otherwise),
        with NaN for the last `lookahead_bars` rows where the forward window is incomplete.
    """
    if lookahead_bars <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    window_size = min(2, lookahead_bars)
    start_offset = lookahead_bars - window_size + 1

    future_max = (
        close.iloc[::-1]
        .rolling(window=window_size, min_periods=window_size).max()
        .iloc[::-1]
        .shift(-start_offset)
    )

    labels = (future_max > close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_any_last_2B_for_sell(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    ANY-2B FOR SELL MODE ("any_2B_for_sell"): Label = 1 if the price DROPS BELOW the threshold
    at ANY point inside the LAST TWO BARS of the lookahead window, i.e. [t+B-1, t+B].

    Bearish counterpart to `any_2B`, designed specifically for `call_credit` strategies.

    Parameters
    ----------
    close : pd.Series
        Closing prices series.
    lookahead_bars : int
        Number of bars to look ahead (B).
    threshold_pct : float or pd.Series, optional
        Percentage threshold for the target (default: 0.0).

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold breached downwards within the last 2 bars, 0 otherwise),
        with NaN for the last `lookahead_bars` rows where the forward window is incomplete.
    """
    if lookahead_bars <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    window_size = min(2, lookahead_bars)
    start_offset = lookahead_bars - window_size + 1

    future_min = (
        close.iloc[::-1]
        .rolling(window=window_size, min_periods=window_size).min()
        .iloc[::-1]
        .shift(-start_offset)
    )

    # Bearish: Win if min in the last 2 bars drops below threshold
    labels = (future_min < close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_any_last_4B(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    ANY-4B MODE ("any_4B"): Label = 1 if the price EXCEEDS the threshold at ANY point
    inside the LAST FOUR BARS of the lookahead window, i.e. [t+B-3, t+B].

    Parameters
    ----------
    close : pd.Series
        Closing prices series.
    lookahead_bars : int
        Number of bars to look ahead (B).
    threshold_pct : float or pd.Series, optional
        Percentage threshold for the target (default: 0.0).

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold exceeded within the last 4 bars, 0 otherwise),
        with NaN for the last `lookahead_bars` rows where the forward window is incomplete.
    """
    if lookahead_bars <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    window_size = min(4, lookahead_bars)
    start_offset = lookahead_bars - window_size + 1

    future_max = (
        close.iloc[::-1]
        .rolling(window=window_size, min_periods=window_size).max()
        .iloc[::-1]
        .shift(-start_offset)
    )

    labels = (future_max > close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


def create_target_any_last_4B_for_sell(close: pd.Series, lookahead_bars: int, threshold_pct: ThresholdLike = 0.0) -> pd.Series:
    """
    ANY-4B FOR SELL MODE ("any_4B_for_sell"): Label = 1 if the price DROPS BELOW the threshold
    at ANY point inside the LAST FOUR BARS of the lookahead window, i.e. [t+B-3, t+B].

    Bearish counterpart to `any_4B`, designed specifically for `call_credit` strategies.

    Parameters
    ----------
    close : pd.Series
        Closing prices series.
    lookahead_bars : int
        Number of bars to look ahead (B).
    threshold_pct : float or pd.Series, optional
        Percentage threshold for the target (default: 0.0).

    Returns
    -------
    pd.Series
        Binary labels (1 if threshold breached downwards within the last 4 bars, 0 otherwise),
        with NaN for the last `lookahead_bars` rows where the forward window is incomplete.
    """
    if lookahead_bars <= 0:
        return pd.Series(np.nan, index=close.index, dtype=float)

    window_size = min(4, lookahead_bars)
    start_offset = lookahead_bars - window_size + 1

    future_min = (
        close.iloc[::-1]
        .rolling(window=window_size, min_periods=window_size).min()
        .iloc[::-1]
        .shift(-start_offset)
    )

    # Bearish: Win if min in the last 4 bars drops below threshold
    labels = (future_min < close * (1 + threshold_pct)).astype(float)
    labels.iloc[-lookahead_bars:] = np.nan

    return labels


# Registry: target_type string → (labeling function, direction, required optimize_target(s))
# direction: "long"  → FutureLabel == 1 means price went UP past the threshold (bullish win condition)
#            "short" → FutureLabel == 1 means price went DOWN past the threshold (bearish win condition)
TARGET_MODES = {
    "exact": (create_target_exact, "long", ["put_credit"]),
    "any": (create_target_any, "long", ["put_credit"]),
    "any_half_B": (create_target_any_at_half_B, "long", ["put_credit"]),
    "any_half_B_for_sell": (create_target_any_at_half_B_for_sell, "short", ["call_credit"]),
    "floor": (create_target_floor, "long", ["put_credit"]),
    "short_any": (create_target_short_any, "short", ["call_credit"]),
    "ceiling": (create_target_ceiling, "short", ["call_credit"]),
    "any_2B": (create_target_any_last_2B, "long", ["put_credit"]),
    "any_2B_for_sell": (create_target_any_last_2B_for_sell, "short", ["call_credit"]),
    "any_4B": (create_target_any_last_4B, "long", ["put_credit"]),
    "any_4B_for_sell": (create_target_any_last_4B_for_sell, "short", ["call_credit"]),
}


def build_labels(close: pd.Series, target_type: str, lookahead_bars: int, threshold_pct: ThresholdLike) -> pd.Series:
    """
    Single entry point that dispatches to the correct labeling function.

    `threshold_pct` may be a float (static) or a pd.Series (dynamic ATR-14 based).
    Bars where the dynamic threshold is NaN (ATR / baseline warm-up) are masked to NaN so they
    are EXCLUDED from evaluation instead of being counted as losses.
    """
    if target_type not in TARGET_MODES:
        raise ValueError(
            f"Unknown target_type '{target_type}'. Valid options: {sorted(TARGET_MODES.keys())}"
        )
    func, _direction, _opt = TARGET_MODES[target_type]

    if isinstance(threshold_pct, pd.Series):
        threshold_pct = threshold_pct.reindex(close.index).astype(float)

    labels = func(close, lookahead_bars, threshold_pct)

    if isinstance(threshold_pct, pd.Series):
        labels = labels.where(threshold_pct.notna())

    return labels


def is_short_target_type(target_type: str) -> bool:
    """True when FutureLabel == 1 represents a bearish (downward) outcome."""
    return TARGET_MODES.get(target_type, (None, "long", None))[1] == "short"


# ============================================
# 5. RULE-BASED FORECASTING SYSTEM
# ============================================
class ForecastSystem:
    def __init__(self, rsi_period: int = 14, rsi_oversold: float = 30, rsi_overbought: float = 70,
                 macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
                 one_euro_min: float = 10, one_euro_factor: float = 0.2,
                 lookahead_bars: int = 5, threshold_pct: float = 0.01,
                 rsi_mode: str = "momentum", target_type: str = "any",
                 use_jit_signals: bool = False, cooldown_bars: int = 0,
                 ignore_overnight: bool = False,
                 threshold_atr_14_pct: Optional[float] = None,   # None => static threshold_pct
                 atr_normalize_window: Optional[int] = None,     # None => no regime normalization
                 atr_baseline_pct: float = DEFAULT_ATR_BASELINE_PCT,
                 one_euro_normalize: str = DEFAULT_ONE_EURO_NORMALIZE,      # 🧭 none | log | rolling
                 one_euro_log_scale: float = DEFAULT_ONE_EURO_LOG_SCALE,
                 one_euro_norm_window: int = DEFAULT_ONE_EURO_NORM_WINDOW,
                 one_euro_ref_level: float = DEFAULT_ONE_EURO_REF_LEVEL,
                 compute_threshold_columns: bool = True,  # 🔎 False during search (labels injected)
                 precomputed_labels: Optional[pd.Series] = None):
        self.rsi_period = rsi_period
        self.rsi_oversold = rsi_oversold
        self.rsi_overbought = rsi_overbought
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal
        self.one_euro_min = one_euro_min
        self.one_euro_factor = one_euro_factor
        self.one_euro_normalize = one_euro_normalize
        self.one_euro_log_scale = one_euro_log_scale
        self.one_euro_norm_window = one_euro_norm_window
        self.one_euro_ref_level = one_euro_ref_level
        self.lookahead_bars = lookahead_bars
        self.threshold_pct = threshold_pct
        self.threshold_atr_14_pct = threshold_atr_14_pct
        self.atr_normalize_window = atr_normalize_window
        self.atr_baseline_pct = atr_baseline_pct
        self.rsi_mode = rsi_mode
        self.target_type = target_type
        self.use_jit_signals = use_jit_signals  # Enable JIT for signal generation
        self.cooldown_bars = cooldown_bars
        self.ignore_overnight = ignore_overnight
        self.compute_threshold_columns = compute_threshold_columns
        self.precomputed_labels = precomputed_labels

    def generate_signals(self, df: pd.DataFrame, price_col, ticker) -> pd.DataFrame:
        df = df.copy()
        close = df[price_col]

        # 🧭 ONE-EURO FILTER on a scale-invariant input, mapped back to price units
        _tmp_array, oe_info = one_euro_filter_normalized(
            close=close,
            one_euro_min=self.one_euro_min,
            one_euro_factor=self.one_euro_factor,
            mode=self.one_euro_normalize,
            log_scale=self.one_euro_log_scale,
            norm_window=self.one_euro_norm_window,
            ref_level=self.one_euro_ref_level,
            ticker=str(ticker),
        )
        assert len(_tmp_array) == len(close)
        df['OneEuro'] = _tmp_array
        if oe_info.get('scale') is not None:
            df['OneEuroScale'] = oe_info['scale']

        df['RSI'] = calculate_rsi(close, self.rsi_period)
        macd_df = calculate_macd(close, self.macd_fast, self.macd_slow, self.macd_signal)
        df['MACD'] = macd_df['MACD']
        df['MACD_Signal'] = macd_df['Signal']
        df['Histogram'] = macd_df['Histogram']

        # ⚖️ THRESHOLD RESOLUTION: scale-invariant ATR-based (per candle) or static percentage
        # 🔎 Skip the (rolling-median) diagnostics when labels are injected during the search.
        effective_threshold = self.threshold_pct
        need_labels = self.precomputed_labels is None
        if self.threshold_atr_14_pct is not None and (need_labels or self.compute_threshold_columns):
            details = compute_threshold_details(
                df=df, price_col=price_col, ticker=ticker,
                threshold_atr_14_pct=self.threshold_atr_14_pct, period=ATR_PERIOD,
                normalize_window=self.atr_normalize_window, baseline_pct=self.atr_baseline_pct,
            )
            df['ATR14'] = details['atr']
            df['ATRPct'] = details['atr_pct']
            if details['baseline'] is not None:
                df['ATRBaseline'] = details['baseline']
                df['ATRRelVol'] = details['relative_vol']
            df['ThresholdPct'] = details['threshold']
            effective_threshold = details['threshold']

        # ✅ DYNAMIC TARGET SELECTION
        if self.precomputed_labels is not None:
            # Inject precomputed labels to save compute time during optimization
            df['FutureLabel'] = self.precomputed_labels.reindex(df.index)
        else:
            df['FutureLabel'] = build_labels(
                close=close,
                target_type=self.target_type,
                lookahead_bars=self.lookahead_bars,
                threshold_pct=effective_threshold,
            )

        # ✅ SIGNAL GENERATION: JIT or vectorized pandas
        if self.use_jit_signals and len(df) > 100:  # JIT overhead not worth it for small datasets
            close_vals = close.to_numpy(dtype=np.float64)
            one_euro_vals = df['OneEuro'].to_numpy(dtype=np.float64)
            rsi_vals = df['RSI'].to_numpy(dtype=np.float64)
            hist_vals = df['Histogram'].to_numpy(dtype=np.float64)
            rsi_mode_momentum = (self.rsi_mode == "momentum")

            # Pass 1: Parallel Candidates
            candidates = _generate_candidates_numba(
                close_vals, one_euro_vals, rsi_vals, hist_vals,
                self.rsi_oversold, self.rsi_overbought, rsi_mode_momentum
            )
            # Pass 2: Sequential Cooldown
            signal_array = _apply_cooldown(candidates, self.cooldown_bars)

            # 🌙 OVERNIGHT FILTER (JIT PATH)
            if self.ignore_overnight:
                try:
                    all_dates = df.index.date
                    future_dates = pd.Series(all_dates).shift(-self.lookahead_bars).values
                    is_overnight = (all_dates != future_dates)
                    is_overnight = np.where(pd.isna(future_dates), False, is_overnight)
                    signal_array[is_overnight] = 0
                except Exception:
                    pass

            df['Signal'] = signal_array
        else:
            # Original vectorized pandas approach
            df['Candidate'] = 0
            rsi_shift = df['RSI'].shift(1).fillna(df['RSI'])
            hist_shift = df['Histogram'].shift(1).fillna(df['Histogram'])

            if self.rsi_mode == "reversion":
                long_rsi_cond = df['RSI'] < self.rsi_oversold
                short_rsi_cond = df['RSI'] > self.rsi_overbought
            else:  # momentum
                long_rsi_cond = df['RSI'] > self.rsi_overbought
                short_rsi_cond = df['RSI'] < 50.0  # Relaxed short momentum: bearish territory

            long_cond = ((close > df['OneEuro']) & long_rsi_cond & (df['RSI'] > rsi_shift) &
                         (df['Histogram'] > 0) & (df['Histogram'] > hist_shift))
            short_cond = ((close < df['OneEuro']) & short_rsi_cond & (df['RSI'] < rsi_shift) &
                          (df['Histogram'] < 0) & (df['Histogram'] < hist_shift))

            df.loc[long_cond, 'Candidate'] = 1
            df.loc[short_cond, 'Candidate'] = -1

            # Apply Cooldown in Pandas
            df['Signal'] = 0
            if self.cooldown_bars > 0:
                signals = np.zeros(len(df), dtype=np.int8)
                last_idx = -self.cooldown_bars - 1
                cand_arr = df['Candidate'].to_numpy()
                for i in range(len(df)):
                    if cand_arr[i] != 0:
                        if i - last_idx >= self.cooldown_bars:
                            signals[i] = cand_arr[i]
                            last_idx = i
                df['Signal'] = signals
            else:
                df['Signal'] = df['Candidate']

            # 🌙 OVERNIGHT FILTER (PANDAS PATH)
            if self.ignore_overnight:
                try:
                    all_dates = df.index.date
                    future_dates = pd.Series(all_dates).shift(-self.lookahead_bars).values
                    is_overnight = (all_dates != future_dates)
                    is_overnight = np.where(pd.isna(future_dates), False, is_overnight)
                    df.loc[is_overnight, 'Signal'] = 0
                except Exception:
                    pass

            # Clean up temp column
            df.drop(columns=['Candidate'], inplace=True, errors='ignore')
            df['Signal'] = df['Signal'].fillna(0)

        return df

    def evaluate_signals(self, df: pd.DataFrame, price_col) -> dict:
        valid = df[['Signal', 'FutureLabel']].dropna()
        if len(valid) == 0: return {}
        valid = valid[valid['Signal'] != 0].copy()
        if len(valid) == 0: return {'total_signals': 0}

        is_short_target = is_short_target_type(self.target_type)

        long_signals = valid[valid['Signal'] == 1]
        short_signals = valid[valid['Signal'] == -1]

        # For standard targets (bullish), FutureLabel == 1 is a win for Long, and FutureLabel == 0 is a win for Short.
        # For short targets (bearish), FutureLabel == 1 is a win for Short, and FutureLabel == 0 is a win for Long.
        if is_short_target:
            long_correct = (long_signals['FutureLabel'] == 0).sum() if len(long_signals) > 0 else 0
            short_correct = (short_signals['FutureLabel'] == 1).sum() if len(short_signals) > 0 else 0
        else:
            long_correct = (long_signals['FutureLabel'] == 1).sum() if len(long_signals) > 0 else 0
            short_correct = (short_signals['FutureLabel'] == 0).sum() if len(short_signals) > 0 else 0

        total = len(valid)
        correct = long_correct + short_correct

        return {
            'total_signals': total,
            'total_bars': len(df),
            'accuracy': correct / total if total > 0 else 0,
            'long_signals': len(long_signals),
            'long_accuracy': long_correct / len(long_signals) if len(long_signals) > 0 else 0,
            'short_signals': len(short_signals),
            'short_accuracy': short_correct / len(short_signals) if len(short_signals) > 0 else 0,
        }


# ============================================
# JIT WARMUP & VALIDATION UTILITIES
# ============================================

def warmup_jit():
    """Pre-compile JIT functions to avoid first-run overhead."""
    dummy = np.array([100.0, 101.0, 99.5, 102.0, 100.5, 103.0, 101.5, 104.0], dtype=np.float64)
    _ = _rsi_numba(dummy, 14)
    _ = _ema_numba(dummy, 12)
    _ = _macd_numba(dummy, 12, 26, 9)
    _ = _atr_numba(dummy + 1.0, dummy - 1.0, dummy, ATR_PERIOD)
    cands = _generate_candidates_numba(dummy, dummy, dummy, dummy, 30.0, 70.0, True)
    _ = _apply_cooldown(cands, 2)


def _validate_scale_invariance(verbose: bool = True,
                               factors: Tuple[float, ...] = (0.01, 1.0, 14.8, 1000.0)) -> bool:
    """
    ⚖️ PROOF TEST: the pipeline must be invariant to the price level.

    Rescales a synthetic OHLC series by several factors (SPX 500 → 7400 → split-adjusted) and asserts:
      1. ATR scales linearly: ATR(k·P) == k·ATR(P)
      2. ATR% (ATR/Close) is IDENTICAL
      3. threshold_pct is IDENTICAL
      4. LABELS are IDENTICAL for several target modes
      5. For one_euro_normalize in {log, rolling}: OneEuro(k·P) == k·OneEuro(P) AND the SIGNALS
         are IDENTICAL (full-pipeline invariance)
      6. For one_euro_normalize == none: reports how many signals flip (expected: NOT invariant)
    """
    if verbose:
        print("⚖️  Running price-level scale-invariance proof (labels + signals)...")

    try:
        rng = np.random.RandomState(123)
        n = 1500
        base_close = 500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.009, n)))
        base_high = base_close * (1.0 + rng.uniform(0.001, 0.012, n))
        base_low = base_close * (1.0 - rng.uniform(0.001, 0.012, n))
        idx = pd.date_range("1960-01-04", periods=n, freq="B")

        target_types = ["exact", "any", "floor", "any_4B_for_sell"]
        thr_modes = [(None, DEFAULT_ATR_BASELINE_PCT), (252, DEFAULT_ATR_BASELINE_PCT)]
        oe_modes = list(ONE_EURO_NORMALIZE_MODES)

        ref_thr = {}
        ref_pipe = {}
        legacy_flips = {}

        for k in factors:
            df_k = pd.DataFrame({
                'Close_T': base_close * k,
                'High_T': base_high * k,
                'Low_T': base_low * k,
            }, index=idx)

            # ---------- LABEL / THRESHOLD INVARIANCE ----------
            for norm_window, base_pct in thr_modes:
                details = compute_threshold_details(
                    df=df_k, price_col='Close_T', ticker='T',
                    threshold_atr_14_pct=-1.0, period=ATR_PERIOD,
                    normalize_window=norm_window, baseline_pct=base_pct,
                )
                atr = details['atr'].to_numpy()
                atr_pct = details['atr_pct'].to_numpy()
                thr = details['threshold'].to_numpy()
                labels = {
                    tt: build_labels(df_k['Close_T'], tt, 3, details['threshold']).to_numpy()
                    for tt in target_types
                }

                key = (norm_window, base_pct)
                if key not in ref_thr:
                    ref_thr[key] = {'k': k, 'atr': atr, 'atr_pct': atr_pct, 'thr': thr, 'labels': labels}
                    continue

                ref = ref_thr[key]
                assert np.allclose(atr / k, ref['atr'] / ref['k'], rtol=1e-9, atol=1e-12, equal_nan=True), \
                    f"ATR is not homogeneous (k={k}, norm_window={norm_window})"
                assert np.allclose(atr_pct, ref['atr_pct'], rtol=1e-9, atol=1e-12, equal_nan=True), \
                    f"ATR% changed with price scale (k={k}, norm_window={norm_window})"
                assert np.allclose(thr, ref['thr'], rtol=1e-9, atol=1e-12, equal_nan=True), \
                    f"threshold_pct changed with price scale (k={k}, norm_window={norm_window})"
                for tt in target_types:
                    assert np.array_equal(labels[tt], ref['labels'][tt], equal_nan=True), \
                        f"Labels changed with price scale (k={k}, target={tt}, norm_window={norm_window})"

            # ---------- FULL PIPELINE (SIGNALS) INVARIANCE ----------
            for oe in oe_modes:
                system = ForecastSystem(
                    rsi_mode="momentum", use_jit_signals=False, cooldown_bars=2,
                    lookahead_bars=3, target_type="exact",
                    threshold_atr_14_pct=-1.0,
                    one_euro_normalize=oe,
                    one_euro_log_scale=DEFAULT_ONE_EURO_LOG_SCALE,
                    one_euro_norm_window=100,
                    one_euro_ref_level=DEFAULT_ONE_EURO_REF_LEVEL,
                )
                res = system.generate_signals(df_k.copy(), 'Close_T', 'T')
                sig = res['Signal'].to_numpy()
                oe_arr = res['OneEuro'].to_numpy(dtype=np.float64)
                lab = res['FutureLabel'].to_numpy()

                if oe not in ref_pipe:
                    ref_pipe[oe] = {'k': k, 'sig': sig, 'oe': oe_arr, 'lab': lab}
                    continue

                ref = ref_pipe[oe]
                # Labels must always be invariant (ATR-based threshold)
                assert np.array_equal(lab, ref['lab'], equal_nan=True), \
                    f"Labels changed with price scale (k={k}, one_euro={oe})"

                if oe == "none":
                    # Legacy mode is NOT invariant: just measure and report the damage
                    flips = int(np.sum(sig != ref['sig']))
                    legacy_flips[k] = flips
                else:
                    assert np.allclose(oe_arr / k, ref['oe'] / ref['k'], rtol=1e-7, atol=1e-9, equal_nan=True), \
                        f"OneEuro is not homogeneous (k={k}, mode={oe})"
                    mismatches = int(np.sum(sig != ref['sig']))
                    assert mismatches == 0, \
                        f"Signals changed with price scale: {mismatches} mismatches (k={k}, mode={oe})"

        if verbose:
            print(f"✅ Labels/thresholds PROVEN invariant for price factors {factors} "
                  f"(raw ATR + regime-normalized, {len(target_types)} target modes)")
            print(f"✅ Signals PROVEN invariant for one_euro_normalize in {['log', 'rolling']} "
                  f"(OneEuro(k·P) = k·OneEuro(P), 0 signal changes)")
            if legacy_flips:
                total_sig = int(np.sum(ref_pipe['none']['sig'] != 0))
                flips_str = ", ".join(f"×{k:g}: {v} flips" for k, v in legacy_flips.items())
                print(f"⚠️  Legacy one_euro_normalize='none' is NOT invariant ({flips_str}; "
                      f"reference had {total_sig} signals) — this is exactly what normalization fixes.")
        return True

    except Exception as e:
        print(f"❌ Scale-invariance check FAILED: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False


def _validate_jit_consistency(verbose: bool = True) -> bool:
    """
    Sanity check: Assert JIT functions produce results consistent with expected behavior.
    Returns True if validation passes, False otherwise.
    """
    if verbose:
        print("🔍 Running JIT consistency validation...")

    try:
        np.random.seed(42)
        # Generate realistic test data
        test_prices = 100 + np.cumsum(np.random.randn(500) * 0.5)
        test_close = pd.Series(test_prices, name='Close')

        # Test RSI
        rsi_result = calculate_rsi(test_close, period=14)
        assert not rsi_result.isna().all(), "RSI: All values are NaN"
        assert rsi_result.min() >= 0 and rsi_result.max() <= 100, "RSI: Values out of [0, 100] range"

        # Test MACD
        macd_df = calculate_macd(test_close, fast=12, slow=26, signal=9)
        assert not macd_df['MACD'].isna().all(), "MACD: All values are NaN"
        assert len(macd_df) == len(test_close), "MACD: Length mismatch"

        # Test ATR-14 (Wilder) against an independent pandas reference
        test_high = test_close + 0.75
        test_low = test_close - 0.65
        atr_result = calculate_atr(test_high, test_low, test_close, ATR_PERIOD)
        assert atr_result.iloc[:ATR_PERIOD - 1].isna().all(), "ATR: warm-up bars must be NaN"
        assert (atr_result.dropna() > 0).all(), "ATR: values must be strictly positive"
        prev_close = test_close.shift(1)
        tr_ref = pd.concat([(test_high - test_low),
                            (test_high - prev_close).abs(),
                            (test_low - prev_close).abs()], axis=1).max(axis=1)
        assert abs(atr_result.iloc[ATR_PERIOD - 1] - tr_ref.iloc[:ATR_PERIOD].mean()) < 1e-9, "ATR: SMA seed mismatch"
        k = ATR_PERIOD + 5
        expected = (atr_result.iloc[k - 1] * (ATR_PERIOD - 1) + tr_ref.iloc[k]) / ATR_PERIOD
        assert abs(atr_result.iloc[k] - expected) < 1e-9, "ATR: Wilder recursion mismatch"

        # Test dynamic (Series) threshold labeling: level must equal Close + MULT × ATR14
        mult = 1.5
        dyn_thr = (atr_result * mult) / test_close
        dyn_labels = build_labels(test_close, "any", 5, dyn_thr)
        assert dyn_labels.iloc[:ATR_PERIOD - 1].isna().all(), "Dynamic labels: ATR warm-up must be NaN"
        lvl = (test_close * (1 + dyn_thr)).dropna()
        assert np.allclose(lvl.values, (test_close + mult * atr_result).dropna().values), "Dynamic level != Close + MULT*ATR"

        # 🔎 Fast path must match the full path for any window
        _atr, _atr_pct = compute_atr_pct(
            pd.DataFrame({'Close': test_close, 'High': test_high, 'Low': test_low}), 'Close', 'TEST')
        for w in (None, 63, 252):
            fast = threshold_from_atr_pct(_atr_pct, -1.0, w, DEFAULT_ATR_BASELINE_PCT)
            slow = compute_threshold_details(
                pd.DataFrame({'Close': test_close, 'High': test_high, 'Low': test_low}),
                'Close', 'TEST', -1.0, normalize_window=w)['threshold']
            assert np.allclose(fast.to_numpy(), slow.to_numpy(), equal_nan=True), \
                f"threshold_from_atr_pct mismatch vs compute_threshold_details (window={w})"

        # 🧭 One-Euro normalization: output must stay in price units and be finite
        for oe_mode in ONE_EURO_NORMALIZE_MODES:
            arr, info = one_euro_filter_normalized(test_close, 10.0, 0.2, mode=oe_mode, norm_window=50)
            assert len(arr) == len(test_close), f"OneEuro({oe_mode}): length mismatch"
            assert np.all(np.isfinite(arr)), f"OneEuro({oe_mode}): non-finite output"
            assert np.all(arr > 0), f"OneEuro({oe_mode}): output must be in price units (>0)"
            assert abs(float(np.nanmean(arr)) / float(test_close.mean()) - 1.0) < 0.25, \
                f"OneEuro({oe_mode}): output not in price units"

        # Test signal generation (both modes)
        for mode in ["momentum", "reversion"]:
            df_test = pd.DataFrame({'Close': test_close})
            df_test['OneEuro'] = one_euro_filter(test_close.values, 10.0, 0.2)
            df_test['RSI'] = calculate_rsi(test_close, 14)
            macd_test = calculate_macd(test_close, 12, 26, 9)
            df_test['Histogram'] = macd_test['Histogram']

            # Test pandas vectorized path
            system_pandas = ForecastSystem(rsi_mode=mode, use_jit_signals=False, cooldown_bars=0)
            result_pandas = system_pandas.generate_signals(df_test.copy(), 'Close', 'TEST')

            # Test JIT path
            system_jit = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=0)
            result_jit = system_jit.generate_signals(df_test.copy(), 'Close', 'TEST')

            assert (result_pandas['Signal'] == result_jit['Signal']).all(), \
                f"Signal mismatch in {mode} mode between pandas and JIT paths"

            # Test with cooldown
            system_pandas_cool = ForecastSystem(rsi_mode=mode, use_jit_signals=False, cooldown_bars=2)
            result_pandas_cool = system_pandas_cool.generate_signals(df_test.copy(), 'Close', 'TEST')

            system_jit_cool = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=2)
            result_jit_cool = system_jit_cool.generate_signals(df_test.copy(), 'Close', 'TEST')

            assert (result_pandas_cool['Signal'] == result_jit_cool['Signal']).all(), \
                f"Signal mismatch in {mode} mode between pandas and JIT paths WITH COOLDOWN"

            # Signals must be IDENTICAL with/without the ATR threshold (labels only, never signals)
            df_atr = pd.DataFrame({'Close': test_close, 'High': test_high, 'Low': test_low})
            for nw in (None, 100):
                system_atr = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=2,
                                            threshold_atr_14_pct=-1.5, atr_normalize_window=nw)
                result_atr = system_atr.generate_signals(df_atr.copy(), 'Close', 'TEST')
                assert (result_atr['Signal'].values == result_jit_cool['Signal'].values).all(), \
                    "ATR threshold must NOT alter signal generation"
                assert 'ATR14' in result_atr.columns and 'ATRPct' in result_atr.columns and 'ThresholdPct' in result_atr.columns, \
                    "ATR mode must expose ATR14 / ATRPct / ThresholdPct columns"
                if nw:
                    assert 'ATRBaseline' in result_atr.columns and 'ATRRelVol' in result_atr.columns, \
                        "Normalized ATR mode must expose ATRBaseline / ATRRelVol columns"

            # 🔎 Skipping diagnostics must not change signals NOR injected labels
            inj = build_labels(test_close, "exact", 3, dyn_thr)
            sys_full = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=2,
                                      threshold_atr_14_pct=-1.5, atr_normalize_window=100,
                                      compute_threshold_columns=True, precomputed_labels=inj)
            sys_skip = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=2,
                                      threshold_atr_14_pct=-1.5, atr_normalize_window=100,
                                      compute_threshold_columns=False, precomputed_labels=inj)
            r_full = sys_full.generate_signals(df_atr.copy(), 'Close', 'TEST')
            r_skip = sys_skip.generate_signals(df_atr.copy(), 'Close', 'TEST')
            assert (r_full['Signal'].values == r_skip['Signal'].values).all(), \
                "compute_threshold_columns must not change signals"
            assert np.array_equal(r_full['FutureLabel'].to_numpy(), r_skip['FutureLabel'].to_numpy(), equal_nan=True), \
                "compute_threshold_columns must not change injected labels"
            assert 'ThresholdPct' not in r_skip.columns, "diagnostics should be skipped"

            # 🧭 JIT vs pandas consistency WITH normalized One-Euro input
            for oe_mode in ("log", "rolling"):
                sys_pd = ForecastSystem(rsi_mode=mode, use_jit_signals=False, cooldown_bars=2,
                                        one_euro_normalize=oe_mode, one_euro_norm_window=50,
                                        one_euro_factor=20.0)
                sys_jit = ForecastSystem(rsi_mode=mode, use_jit_signals=True, cooldown_bars=2,
                                         one_euro_normalize=oe_mode, one_euro_norm_window=50,
                                         one_euro_factor=20.0)
                r_pd = sys_pd.generate_signals(df_test.copy(), 'Close', 'TEST')
                r_jit = sys_jit.generate_signals(df_test.copy(), 'Close', 'TEST')
                assert (r_pd['Signal'].values == r_jit['Signal'].values).all(), \
                    f"Signal mismatch between pandas and JIT paths with one_euro_normalize={oe_mode}"

        # ⚖️ Price-level invariance proof (1960 SPX≈500 vs 2026 SPX≈7400 vs split-adjusted)
        assert _validate_scale_invariance(verbose=verbose), "Scale-invariance proof failed"

        if verbose:
            print("✅ JIT validation passed: All functions produce consistent results")
        return True

    except Exception as e:
        print(f"❌ JIT validation FAILED: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        return False


# ============================================
# 6. RUN FORECAST (Updated to accept parameters)
# ============================================
def run_forecast(df: pd.DataFrame, price_col, ticker: str = "^GSPC",
                 rsi_period: int = 14, rsi_oversold: float = 30.0, rsi_overbought: float = 70.0, rsi_mode: str = "momentum",
                 macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
                 one_euro_min: float = 10.0, one_euro_factor: float = 0.2,
                 lookahead_bars: int = 5, threshold_pct: float = 0.01,
                 target_type: str = "any", use_jit_signals: bool = False,
                 cooldown_bars: int = 0, ignore_overnight: bool = False,
                 threshold_atr_14_pct: Optional[float] = None,
                 atr_normalize_window: Optional[int] = None,
                 atr_baseline_pct: float = DEFAULT_ATR_BASELINE_PCT,
                 one_euro_normalize: str = DEFAULT_ONE_EURO_NORMALIZE,
                 one_euro_log_scale: float = DEFAULT_ONE_EURO_LOG_SCALE,
                 one_euro_norm_window: int = DEFAULT_ONE_EURO_NORM_WINDOW,
                 one_euro_ref_level: float = DEFAULT_ONE_EURO_REF_LEVEL,
                 compute_threshold_columns: bool = True,
                 precomputed_labels: Optional[pd.Series] = None) -> Tuple[pd.DataFrame, dict]:
    if not pd.api.types.is_numeric_dtype(df[price_col].to_numpy().dtype if isinstance(df[price_col], pd.DataFrame) else df[price_col].dtype):
        df[price_col] = df[price_col].apply(pd.to_numeric, errors='coerce')
    df = df.dropna(subset=[price_col])

    system = ForecastSystem(
        rsi_period=rsi_period, rsi_oversold=rsi_oversold, rsi_overbought=rsi_overbought, rsi_mode=rsi_mode,
        macd_fast=macd_fast, macd_slow=macd_slow, macd_signal=macd_signal,
        one_euro_min=one_euro_min, one_euro_factor=one_euro_factor,
        lookahead_bars=lookahead_bars, threshold_pct=threshold_pct,
        target_type=target_type, use_jit_signals=use_jit_signals,
        cooldown_bars=cooldown_bars, ignore_overnight=ignore_overnight,
        threshold_atr_14_pct=threshold_atr_14_pct,
        atr_normalize_window=atr_normalize_window, atr_baseline_pct=atr_baseline_pct,
        one_euro_normalize=one_euro_normalize, one_euro_log_scale=one_euro_log_scale,
        one_euro_norm_window=one_euro_norm_window, one_euro_ref_level=one_euro_ref_level,
        compute_threshold_columns=compute_threshold_columns,
        precomputed_labels=precomputed_labels
    )
    df_signals = system.generate_signals(df=df, price_col=price_col, ticker=ticker)
    metrics = system.evaluate_signals(df=df_signals, price_col=price_col)
    return df_signals, metrics


# ============================================
# 7. PLOTTING HELPER (Unchanged)
# ============================================
def plot_forecast_results(df: pd.DataFrame, price_col, optimize_target, sample: int = 200, start_idx: int = -1,
                          highlight_signals: bool = True, zoom_region: Optional[Tuple[int, int]] = None, test_win_rate: float = 0.0, target_type: str = "any"):
    if start_idx == -1:
        start_idx = max(0, len(df) - sample)
    plot_df = df.iloc[start_idx:start_idx + sample].copy()

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [3, 1, 1]}, sharex=True)
    ax1, ax2, ax3 = axes

    is_short_target = is_short_target_type(target_type)

    ax1.plot(plot_df.index, plot_df[price_col], label='Close', alpha=0.7, linewidth=1, color='black')
    ax1.plot(plot_df.index, plot_df['OneEuro'], label='One-Euro Filter', color='blue', linewidth=2)

    longs = plot_df[(plot_df['Signal'] == 1) & plot_df['FutureLabel'].notna()]
    shorts = plot_df[(plot_df['Signal'] == -1) & plot_df['FutureLabel'].notna()]

    if optimize_target in ["put_credit", "both"]:
        ax1.scatter(longs.index, longs[price_col], marker='^', color='green', s=100, label='Long Signal', zorder=6, edgecolors='darkgreen', linewidth=1.5)

        # Add bold W for winning trades and L for losing trades (Longs)
        if is_short_target:
            long_wins = longs[longs['FutureLabel'] == 0]
            long_losses = longs[longs['FutureLabel'] == 1]
        else:
            long_wins = longs[longs['FutureLabel'] == 1]
            long_losses = longs[longs['FutureLabel'] == 0]

        for idx, row in long_wins.iterrows():
            ax1.annotate('W', xy=(idx, row[price_col]), xytext=(0, 10), textcoords='offset points',
                         color='darkgreen', fontweight='bold', fontsize=12, ha='center', va='bottom')
        for idx, row in long_losses.iterrows():
            ax1.annotate('L', xy=(idx, row[price_col]), xytext=(0, 10), textcoords='offset points',
                         color='darkred', fontweight='bold', fontsize=12, ha='center', va='bottom')

    if optimize_target in ["call_credit", "both"]:
        ax1.scatter(shorts.index, shorts[price_col], marker='v', color='red', s=100, label='Short Signal', zorder=6, edgecolors='darkred', linewidth=1.5)

        # Add bold W for winning trades and L for losing trades (Shorts)
        if is_short_target:
            short_wins = shorts[shorts['FutureLabel'] == 1]
            short_losses = shorts[shorts['FutureLabel'] == 0]
        else:
            # Note: For standard short signals, winning means price did NOT exceed threshold (FutureLabel == 0)
            short_wins = shorts[shorts['FutureLabel'] == 0]
            short_losses = shorts[shorts['FutureLabel'] == 1]

        for idx, row in short_wins.iterrows():
            ax1.annotate('W', xy=(idx, row[price_col]), xytext=(0, 10), textcoords='offset points',
                         color='darkgreen', fontweight='bold', fontsize=12, ha='center', va='bottom')
        for idx, row in short_losses.iterrows():
            ax1.annotate('L', xy=(idx, row[price_col]), xytext=(0, 10), textcoords='offset points',
                         color='darkred', fontweight='bold', fontsize=12, ha='center', va='bottom')

    if highlight_signals:
        for idx in longs.index: ax1.axvline(x=idx, color='green', linestyle=':', alpha=0.4, linewidth=0.8)
        for idx in shorts.index: ax1.axvline(x=idx, color='red', linestyle=':', alpha=0.4, linewidth=0.8)
    ax1.set_title('Price + One-Euro Filter + Trading Signals', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Price', fontsize=10);
    ax1.legend(loc='upper left', fontsize=9);
    ax1.grid(True, alpha=0.3, linestyle='--');
    ax1.set_axisbelow(True)

    ax2.plot(plot_df.index, plot_df['RSI'], label='RSI', color='purple', linewidth=1.5)
    ax2.axhline(70, color='red', linestyle='--', alpha=0.6, linewidth=1, label='Overbought/Oversold')
    ax2.axhline(30, color='red', linestyle='--', alpha=0.6, linewidth=1)
    ax2.axhline(50, color='gray', linestyle=':', alpha=0.3, linewidth=0.5)
    ax2.fill_between(plot_df.index, 70, 100, color='red', alpha=0.1)
    ax2.fill_between(plot_df.index, 0, 30, color='green', alpha=0.1)
    if highlight_signals:
        for idx in longs.index: ax2.axvline(x=idx, color='green', linestyle=':', alpha=0.4, linewidth=0.8)
        for idx in shorts.index: ax2.axvline(x=idx, color='red', linestyle=':', alpha=0.4, linewidth=0.8)
    ax2.set_ylabel('RSI', fontsize=10);
    ax2.set_ylim(0, 100);
    ax2.legend(loc='lower right', fontsize=9);
    ax2.grid(True, alpha=0.3, linestyle='--');
    ax2.set_axisbelow(True)

    colors = ['green' if val >= 0 else 'red' for val in plot_df['Histogram']]
    ax3.bar(plot_df.index, plot_df['Histogram'], color=colors, alpha=0.6, label='Histogram', width=1)
    ax3.plot(plot_df.index, plot_df['MACD'], label='MACD', color='blue', linewidth=1.2)
    ax3.plot(plot_df.index, plot_df['MACD_Signal'], label='Signal Line', color='orange', linewidth=1.2)
    ax3.axhline(0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)
    if highlight_signals:
        for idx in longs.index: ax3.axvline(x=idx, color='green', linestyle=':', alpha=0.4, linewidth=0.8)
        for idx in shorts.index: ax3.axvline(x=idx, color='red', linestyle=':', alpha=0.4, linewidth=0.8)
    ax3.set_ylabel('MACD', fontsize=10);
    ax3.set_xlabel('Date', fontsize=10);
    ax3.legend(loc='lower right', fontsize=9);
    ax3.grid(True, alpha=0.3, linestyle='--');
    ax3.set_axisbelow(True)

    if zoom_region is not None:
        zoom_start, zoom_end = zoom_region
        if zoom_start < len(plot_df) and zoom_end <= len(plot_df) and zoom_start < zoom_end:
            zoom_df = plot_df.iloc[zoom_start:zoom_end]
            from matplotlib.patches import Rectangle
            ax1_inset = ax1.inset_axes([0.62, 0.55, 0.35, 0.35])
            ax1_inset.plot(zoom_df.index, zoom_df[price_col], color='black', linewidth=1.5)
            ax1_inset.plot(zoom_df.index, zoom_df['OneEuro'], color='blue', linewidth=2)

            zoom_longs = zoom_df[(zoom_df['Signal'] == 1) & zoom_df['FutureLabel'].notna()]
            zoom_shorts = zoom_df[(zoom_df['Signal'] == -1) & zoom_df['FutureLabel'].notna()]

            ax1_inset.scatter(zoom_longs.index, zoom_longs[price_col], marker='^', color='green', s=50, zorder=5)
            ax1_inset.scatter(zoom_shorts.index, zoom_shorts[price_col], marker='v', color='red', s=50, zorder=5)

            if optimize_target in ["put_credit", "both"]:
                if is_short_target:
                    zoom_long_wins = zoom_longs[zoom_longs['FutureLabel'] == 0]
                    zoom_long_losses = zoom_longs[zoom_longs['FutureLabel'] == 1]
                else:
                    zoom_long_wins = zoom_longs[zoom_longs['FutureLabel'] == 1]
                    zoom_long_losses = zoom_longs[zoom_longs['FutureLabel'] == 0]

                for idx, row in zoom_long_wins.iterrows():
                    ax1_inset.annotate('W', xy=(idx, row[price_col]), xytext=(0, 8), textcoords='offset points', color='darkgreen', fontweight='bold', fontsize=10, ha='center', va='bottom')
                for idx, row in zoom_long_losses.iterrows():
                    ax1_inset.annotate('L', xy=(idx, row[price_col]), xytext=(0, 8), textcoords='offset points', color='darkred', fontweight='bold', fontsize=10, ha='center', va='bottom')
            if optimize_target in ["call_credit", "both"]:
                if is_short_target:
                    zoom_short_wins = zoom_shorts[zoom_shorts['FutureLabel'] == 1]
                    zoom_short_losses = zoom_shorts[zoom_shorts['FutureLabel'] == 0]
                else:
                    zoom_short_wins = zoom_shorts[zoom_shorts['FutureLabel'] == 0]
                    zoom_short_losses = zoom_shorts[zoom_shorts['FutureLabel'] == 1]

                for idx, row in zoom_short_wins.iterrows():
                    ax1_inset.annotate('W', xy=(idx, row[price_col]), xytext=(0, 8), textcoords='offset points', color='darkgreen', fontweight='bold', fontsize=10, ha='center', va='bottom')
                for idx, row in zoom_short_losses.iterrows():
                    ax1_inset.annotate('L', xy=(idx, row[price_col]), xytext=(0, 8), textcoords='offset points', color='darkred', fontweight='bold', fontsize=10, ha='center', va='bottom')

            ax1_inset.set_xticks([]);
            ax1_inset.set_yticks([]);
            ax1_inset.set_title('Zoom', fontsize=8, fontweight='bold');
            ax1_inset.grid(True, alpha=0.3)
            rect = Rectangle((zoom_df.index[0], plot_df[price_col].min()), zoom_df.index[-1] - zoom_df.index[0], plot_df[price_col].max() - plot_df[price_col].min(), linewidth=1.5, edgecolor='gold', facecolor='none', linestyle='--')
            ax1.add_patch(rect)
            ax1.indicate_inset_zoom(ax1_inset, edgecolor="gold", alpha=0.7)

    plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')
    for ax in [ax1, ax2]: ax.tick_params(labelbottom=False)
    plt.suptitle(f'🔗 Linked Technical Analysis Dashboard (Test Win Rate: {test_win_rate:.2%} | Zoom: sharex enabled)', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    fig.text(0.5, 0.01, "💡 Tip: Use mouse wheel to zoom, drag to pan — all panels stay synchronized!", ha='center', fontsize=9, style='italic', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    plt.show()


# ============================================
# 8. ARGPARSE & ENTRY POINT
# ============================================
def setup_argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rule-based Technical Forecasting System (One-Euro + RSI + MACD) [JIT-ACCELERATED]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    data_grp = parser.add_argument_group("Data & Environment")
    data_grp.add_argument("--dataset-id", type=str, default="day", help="Dataset identifier")
    data_grp.add_argument("--ticker", type=str, default="^GSPC", help="Ticker symbol to analyze")
    data_grp.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    data_grp.add_argument("--disable-print", action="store_true", help="Skip prints")
    data_grp.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=True, help='Print detailed progress, metrics, and explanations')
    data_grp.add_argument('--validate-jit', action='store_true', default=False,
                          help='Run JIT consistency sanity check + price-level scale-invariance proof (labels AND signals) at startup')
    data_grp.add_argument("--clip-n", type=int, default=0, help="Number of most recent bars to clip from the dataset.")
    data_grp.add_argument("--rclip-n", type=int, default=0, help="Number of most oldest bars to clip from the dataset.")
    data_grp.add_argument('--output-dir', type=str, default='models', help='Output directory')

    algo_grp = parser.add_argument_group("Algorithm Parameters")
    algo_grp.add_argument("--rsi-period", type=int, default=14, help="RSI calculation window")
    algo_grp.add_argument("--rsi-oversold", type=float, default=30.0, help="RSI oversold threshold")
    algo_grp.add_argument("--rsi-overbought", type=float, default=70.0, help="RSI overbought threshold")
    algo_grp.add_argument("--rsi-mode", type=str, choices=["momentum", "reversion"], default="momentum", help="RSI signal logic")
    algo_grp.add_argument("--macd-fast", type=int, default=12, help="MACD fast EMA period")
    algo_grp.add_argument("--macd-slow", type=int, default=26, help="MACD slow EMA period")
    algo_grp.add_argument("--macd-signal", type=int, default=9, help="MACD signal line period")
    algo_grp.add_argument("--one-euro-min", type=float, default=10.0, help="One-Euro filter min cutoff")
    algo_grp.add_argument("--one-euro-factor", type=float, default=0.2, help="One-Euro filter beta factor (default/fallback; optimized by Optuna)")
    # 🧭 Scale-invariant One-Euro input
    algo_grp.add_argument("--one-euro-normalize", type=str, choices=list(ONE_EURO_NORMALIZE_MODES),
                          default=DEFAULT_ONE_EURO_NORMALIZE,
                          help=("Normalize the One-Euro filter INPUT so smoothing no longer depends on the absolute "
                                "price level (SPX 500 in 1960 vs 7400 in 2026). "
                                "'log' (recommended, EXACT): filter(LOG_SCALE*ln Close) then exp(y/LOG_SCALE). "
                                "'rolling': filter(REF_LEVEL*Close/causal_rolling_median) then rescale back. "
                                "'none': legacy raw price (NOT scale-invariant). "
                                "NOTE: with log/rolling, one_euro_factor is searched over log-uniform [0.1, 100] "
                                "because the derivative is now in percent-like units instead of points."))
    algo_grp.add_argument("--one-euro-log-scale", type=float, default=DEFAULT_ONE_EURO_LOG_SCALE,
                          help="LOG_SCALE for --one-euro-normalize log: x = LOG_SCALE*ln(Close). 100 makes dx approximate percent moves (1%% -> 1.0). Only beta*LOG_SCALE matters. Must be non-zero.")
    algo_grp.add_argument("--one-euro-norm-window", type=int, default=DEFAULT_ONE_EURO_NORM_WINDOW,
                          help="Causal rolling-median window (bars) for --one-euro-normalize rolling. Past bars only, no look-ahead.")
    algo_grp.add_argument("--one-euro-ref-level", type=float, default=DEFAULT_ONE_EURO_REF_LEVEL,
                          help="Reference level for --one-euro-normalize rolling: x = REF_LEVEL*Close/scale (keeps dx in familiar units). Must be non-zero.")
    algo_grp.add_argument("--lookahead-bars", type=int, default=10, help="Future bars to forecast")
    algo_grp.add_argument("--threshold-pct", type=float, default=0.,
                          help="Min %% move to create the target (use NEGATIVE for floor mode). IGNORED when --threshold-atr-14-pct is set.")
    # ⚖️ Volatility-adaptive, price-level-invariant threshold
    algo_grp.add_argument("--threshold-atr-14-pct", type=float, default=None,
                          help=("If specified, REPLACES --threshold-pct: the threshold is computed per candle as "
                                "ATR(14) at that candle × this multiplier, i.e. threshold_pct(t) = MULT × ATR14(t) / Close(t) "
                                "(target level = Close(t) + MULT × ATR14(t)). SCALE-INVARIANT: the ratio ATR/Close is "
                                "dimensionless, so MULT means the same thing at SPX=500 and SPX=7400. Use a NEGATIVE "
                                "multiplier for floor/ceiling/*_for_sell modes. Default: None (static --threshold-pct)."))
    algo_grp.add_argument("--atr-normalize-window", type=int, default=None,
                          help=("FIXED volatility-regime normalization window (requires --threshold-atr-14-pct). "
                                "Divides ATR%% by its causal rolling median over this many bars, then multiplies by "
                                "--atr-baseline-pct. IGNORED when --optimize-atr-window is used (Optuna searches it). "
                                "Try 252 (1y) or 1260 (5y) on daily data. Default: None (off)."))
    algo_grp.add_argument("--atr-baseline-pct", type=float, default=DEFAULT_ATR_BASELINE_PCT,
                          help=("Reference ATR%% used when regime normalization is active (must be > 0; the sign comes from "
                                "the multiplier). With MULT=-1 and baseline=0.01 the threshold averages -1%% in every era; "
                                "use 0.001 for -0.1%%. Only MULT*baseline matters."))
    # 🔎 Optuna search of the regime window
    algo_grp.add_argument("--optimize-atr-window", action="store_true", default=False,
                          help=("Let Optuna SEARCH the ATR regime-normalization window between --atr-window-min and "
                                "--atr-window-max (requires --threshold-atr-14-pct). Labels depend on the window, so they "
                                "are rebuilt per distinct window through a cache (ATR%% itself is computed only once)."))
    algo_grp.add_argument("--atr-window-min", type=int, default=DEFAULT_ATR_WINDOW_MIN,
                          help="Lower bound of the searched regime window (bars). 252 ≈ 1 year of daily bars.")
    algo_grp.add_argument("--atr-window-max", type=int, default=DEFAULT_ATR_WINDOW_MAX,
                          help="Upper bound of the searched regime window (bars). 2520 ≈ 10 years of daily bars.")
    algo_grp.add_argument("--atr-window-step", type=int, default=DEFAULT_ATR_WINDOW_STEP,
                          help="Grid step for the searched window (bars). 63 ≈ quarterly (37 values, cache-friendly); 252 gives the 10 yearly choices.")
    algo_grp.add_argument("--density-target", type=float, default=0.04, help="Target trade density (signals per bar) for optimization penalty. A 0 value disable it.")
    algo_grp.add_argument('--train-ratio', type=float, default=0.9, help='Ratio of data to use for training (rest for validation). Use 1.0 to disable split.')
    algo_grp.add_argument('--use-jit-signals', action='store_true', default=True, help='Enable JIT acceleration for signal generation (recommended for large datasets)')
    algo_grp.add_argument('--ignore-overnight', action='store_true', default=False, help='Ignore trades that span overnight (entry date != date at entry+lookahead_bars)')
    algo_grp.add_argument("--n-trials", type=int, default=50, help="Number of trials for Optuna optimization")
    algo_grp.add_argument("--n-split", type=int, default=10, help="")
    algo_grp.add_argument("--alpha", type=float, default=1, help="")
    algo_grp.add_argument("--beta", type=float, default=4, help="")
    algo_grp.add_argument('--timeout', type=int, default=120, help='Max runtime (seconds)')
    algo_grp.add_argument(
        "--optuna-db",
        type=str,
        default=None,
        help="Storage location for Optuna (e.g., sqlite:///example.db). If specified and contains completed trials, prints the best candidate before optimization."
    )
    algo_grp.add_argument(
        "--optuna-study-name",
        type=str,
        default=None,
        help="Override the auto-generated Optuna study name (auto includes ticker/dataset/target + threshold, window-search and One-Euro modes so incompatible search spaces never mix)."
    )
    algo_grp.add_argument(
        "--optimize-target",
        type=str,
        choices=["put_credit", "call_credit"],
        default="put_credit",
        help="Target to optimize during Optuna search: 'put_credit', 'call_credit'"
    )
    # Target labeling mode
    algo_grp.add_argument(
        "--target-type",
        type=str,
        choices=sorted(TARGET_MODES.keys()),
        default="any_half_B",
        help=("Target labeling method: 'exact', 'any', 'any_half_B', 'any_half_B_for_sell', 'floor', "
              "'short_any', 'ceiling', 'any_2B', 'any_2B_for_sell', 'any_4B', or 'any_4B_for_sell' (bearish: only the LAST FOUR bars count for drop)")
    )

    viz_grp = parser.add_argument_group("Visualization")
    viz_grp.add_argument("--plot-sample", type=int, default=1000, help="Number of recent bars to plot")
    viz_grp.add_argument("--disable-plot-sample", action="store_true", default=False, help="Skip plotting section")

    realtime_grp = parser.add_argument_group("Real-Time Mode")
    realtime_grp.add_argument(
        "--realtime",
        action="store_true",
        help="Run in real-time mode: evaluate only the latest data point using a saved model"
    )
    realtime_grp.add_argument("--use-realtime-data", action=argparse.BooleanOptionalAction, default=False)
    realtime_grp.add_argument(
        "--model-path",
        type=str,
        help="Path to saved model file (.pkl) to load optimized parameters"
    )
    realtime_grp.add_argument(
        "--output-signal-only",
        action="store_true",
        help="In real-time mode, output only the signal decision (for automation)"
    )

    return parser


def entry(args):
    command_line = "python " + " ".join(sys.argv)
    # ✅ JIT VALIDATION + SCALE-INVARIANCE PROOF (optional, disabled by default)
    if getattr(args, 'validate_jit', False):
        if not _validate_jit_consistency(verbose=args.verbose):
            print("⚠️  JIT validation failed. Proceeding anyway (results may be inconsistent).")
            return None
        # Warmup jit after validation to cache compiled functions
        warmup_jit()

    # ✅ REAL-TIME MODE: Load model and evaluate latest point only
    if args.realtime:
        if not args.model_path:
            raise ValueError("--model-path is required when using --real-time")
        return run_realtime(output_signal_only=getattr(args, 'output_signal_only', False), model_path=args.model_path, return_values_as_dict=getattr(args, 'return_values_as_dict', False),
                            verbose=getattr(args, 'verbose', False), clip_n=getattr(args, 'clip_n', 0), use_realtime_data=getattr(args, 'use_realtime_data', True))

    if args.verbose:
        print("✅ __doc__ length:", len(__doc__ or ""))
        print("✅ First line:", __doc__.split('\n')[0] if __doc__ else "None")
        print(__doc__)

    # ✅ BATCH MODE: Original behavior with optional train/val split
    np.random.seed(args.seed)
    df = factory_load_data(_dataset_id=args.dataset_id, _ticker=args.ticker, _args={"clip_n": args.clip_n, "rclip_n": getattr(args, "rclip_n", 0)})
    # 🔥 Flatten MultiIndex columns to prevent KeyError during signal generation/evaluation
    assert isinstance(df.columns, pd.MultiIndex)
    df.columns = ['_'.join(str(c) for c in col).strip('_') for col in df.columns]
    price_col = f'Close_{args.ticker}'

    if args.target_type not in TARGET_MODES:
        raise ValueError(f"Unknown --target-type '{args.target_type}'. Valid: {sorted(TARGET_MODES.keys())}")

    if args.lookahead_bars == 1:
        # With a 1-bar horizon every window-based mode degenerates to a single future bar.
        assert args.target_type in ["exact", "any", "floor", "short_any", "ceiling", "any_2B", "any_2B_for_sell", "any_4B", "any_4B_for_sell"], (
            f"target_type '{args.target_type}' is not meaningful with --lookahead-bars 1"
        )

    # ⚖️ Active threshold mode
    use_atr_threshold = args.threshold_atr_14_pct is not None
    atr_normalize_window = getattr(args, 'atr_normalize_window', None)
    atr_baseline_pct = getattr(args, 'atr_baseline_pct', DEFAULT_ATR_BASELINE_PCT)

    # 🔎 Optuna search of the regime window
    optimize_atr_window = bool(getattr(args, 'optimize_atr_window', False))
    atr_win_min = int(getattr(args, 'atr_window_min', DEFAULT_ATR_WINDOW_MIN))
    atr_win_max = int(getattr(args, 'atr_window_max', DEFAULT_ATR_WINDOW_MAX))
    atr_win_step = int(getattr(args, 'atr_window_step', DEFAULT_ATR_WINDOW_STEP))
    if optimize_atr_window:
        if not use_atr_threshold:
            raise ValueError("--optimize-atr-window requires --threshold-atr-14-pct (the window only affects ATR-based labels).")
        if atr_win_min <= 1 or atr_win_max <= atr_win_min:
            raise ValueError(f"Invalid window bounds: need 1 < min < max (got {atr_win_min}, {atr_win_max}).")
        if atr_win_step < 1:
            raise ValueError("--atr-window-step must be >= 1.")
        if atr_baseline_pct <= 0:
            raise ValueError("--atr-baseline-pct must be > 0 (the sign comes from --threshold-atr-14-pct).")
        if atr_normalize_window is not None and args.verbose:
            print(f"🔎 --atr-normalize-window {atr_normalize_window} IGNORED: Optuna searches [{atr_win_min}, {atr_win_max}] step {atr_win_step}.")
        atr_normalize_window = None  # will be set from best_params after the search

    if atr_normalize_window is not None:
        if not use_atr_threshold:
            print("⚠️  --atr-normalize-window IGNORED: it requires --threshold-atr-14-pct.")
            atr_normalize_window = None
        elif int(atr_normalize_window) <= 1:
            raise ValueError("--atr-normalize-window must be > 1 (e.g. 252 or 1260).")
        elif atr_baseline_pct <= 0:
            raise ValueError("--atr-baseline-pct must be > 0 (the sign comes from --threshold-atr-14-pct).")
    use_atr_norm = use_atr_threshold and (optimize_atr_window or atr_normalize_window is not None)

    # 🧭 One-Euro input normalization
    oe_mode = getattr(args, 'one_euro_normalize', DEFAULT_ONE_EURO_NORMALIZE)
    oe_log_scale = getattr(args, 'one_euro_log_scale', DEFAULT_ONE_EURO_LOG_SCALE)
    oe_norm_window = getattr(args, 'one_euro_norm_window', DEFAULT_ONE_EURO_NORM_WINDOW)
    oe_ref_level = getattr(args, 'one_euro_ref_level', DEFAULT_ONE_EURO_REF_LEVEL)
    if oe_mode not in ONE_EURO_NORMALIZE_MODES:
        raise ValueError(f"Unknown --one-euro-normalize '{oe_mode}'. Valid: {list(ONE_EURO_NORMALIZE_MODES)}")
    if oe_mode == "log" and float(oe_log_scale) == 0.0:
        raise ValueError("--one-euro-log-scale must be non-zero.")
    if oe_mode == "rolling":
        if int(oe_norm_window) <= 1:
            raise ValueError("--one-euro-norm-window must be > 1 (e.g. 252).")
        if float(oe_ref_level) == 0.0:
            raise ValueError("--one-euro-ref-level must be non-zero.")
    oe_normalized = (oe_mode != "none")
    beta_lo, beta_hi = ONE_EURO_FACTOR_RANGE_NORMALIZED if oe_normalized else ONE_EURO_FACTOR_RANGE_LEGACY

    # ✅ OPTIMIZATION & TRAIN/VALIDATION SPLIT LOGIC
    min_history = max(args.rsi_period, args.macd_slow, 100) + args.lookahead_bars + 10
    total_len = len(df)

    if total_len < min_history:
        raise ValueError(f"Dataset too small ({total_len} bars) for indicators + lookahead. Need at least {min_history}.")

    train_end_idx = int(total_len * args.train_ratio)
    # Ensure training set has enough data for warmup
    train_end_idx = max(train_end_idx, min_history)

    df_train = df.iloc[:train_end_idx].copy()
    df_test = df.iloc[train_end_idx:].copy()
    cooldown_bars_values = (0, 60)

    # 🔎 Warn if the largest searched window would exclude a big chunk of the training set
    if optimize_atr_window:
        worst_warmup = atr_baseline_min_periods(atr_win_max)
        if worst_warmup > 0.10 * len(df_train):
            print(f"⚠️  Largest window {atr_win_max} excludes ~{worst_warmup} warm-up bars "
                  f"({worst_warmup / len(df_train):.1%} of the training set). Consider lowering --atr-window-max.")
        n_grid = (atr_win_max - atr_win_min) // atr_win_step + 1
        if args.verbose:
            print(f"🔎 Window search grid: {atr_win_min} → {atr_win_max} step {atr_win_step} "
                  f"({n_grid} candidate values, {atr_win_min / 252:.1f}y → {atr_win_max / 252:.1f}y on daily bars)")

    if args.verbose:
        str_tr = f"({df_train.index[0].strftime('%Y-%m-%d_%H%M')}::{df_train.index[-1].strftime('%Y-%m-%d_%H%M')})"
        str_te = f"({df_test.index[0].strftime('%Y-%m-%d_%H%M')}::{df_test.index[-1].strftime('%Y-%m-%d_%H%M')})"
        print(f"🔀 Data Split: Train={len(df_train)} bars ({args.train_ratio * 100:.1f}%) {str_tr}, Test={len(df_test)} bars ({(1 - args.train_ratio) * 100:.1f}%) {str_te} | Dataset: {args.dataset_id} | N-split: {getattr(args, 'n_split', 10)}")
        if use_atr_threshold:
            if optimize_atr_window:
                threshold_str = (f"{args.threshold_atr_14_pct:g} × {atr_baseline_pct:.4%} × "
                                 f"ATR%/median(ATR%, W) with W SEARCHED in [{atr_win_min},{atr_win_max}]")
            elif atr_normalize_window:
                threshold_str = f"{args.threshold_atr_14_pct:g} × {atr_baseline_pct:.4%} × ATR%/median(ATR%,{int(atr_normalize_window)})"
            else:
                threshold_str = f"ATR({ATR_PERIOD}) × {args.threshold_atr_14_pct:g}"
        else:
            threshold_str = f"{args.threshold_pct}"
        print(f"🔀 Lookahead bars: {args.lookahead_bars} | Threshold: {threshold_str} | Win Condition: {args.target_type} | Optimize: {args.optimize_target} | Target Density: {args.density_target} | Cooldown bars: optimized {cooldown_bars_values}")
        print(f"🧭 One-Euro input: {_describe_one_euro_mode(oe_mode, oe_log_scale, oe_norm_window, oe_ref_level)}")
        if oe_normalized:
            print(f"   ⚖️ Signals are now price-level invariant (SPX 500 in 1960 == SPX 7400 in 2026 for identical relative moves).")
            print(f"   ⚠️ one_euro_factor search range: log-uniform [{beta_lo:g}, {beta_hi:g}] (dx is percent-like, not points).")
        else:
            print(f"   ⚠️ Legacy raw-price input: smoothing depends on the absolute price level. "
                  f"Use --one-euro-normalize log to make signals scale-invariant.")
            print(f"   one_euro_factor search range: [{beta_lo:g}, {beta_hi:g}] (legacy points).")
        if use_atr_threshold:
            print(f"⚖️  Dynamic Threshold: ENABLED — "
                  f"{_describe_threshold_mode(args.threshold_pct, args.threshold_atr_14_pct, atr_normalize_window, atr_baseline_pct)}")
            print(f"   Price-level invariant by construction (ATR/Close is dimensionless).")
            if optimize_atr_window:
                print(f"   🔎 Regime window SEARCHED by Optuna ⇒ average threshold ≈ "
                      f"{args.threshold_atr_14_pct * atr_baseline_pct:.4%} in every decade, window chosen empirically.")
            elif atr_normalize_window:
                print(f"   Regime normalization ON (window={int(atr_normalize_window)} bars, baseline={atr_baseline_pct:.4%}) "
                      f"⇒ average threshold ≈ {args.threshold_atr_14_pct * atr_baseline_pct:.4%} in EVERY decade.")
            else:
                print(f"   Regime normalization OFF ⇒ the absolute %% scales with the era's volatility "
                      f"(use --optimize-atr-window, or --atr-normalize-window 1260 --atr-baseline-pct 0.01).")
            print(f"   (--threshold-pct={args.threshold_pct} is IGNORED)")
        if args.ignore_overnight:
            print(f"🌙 Ignore-Overnight: ENABLED (trades extending past market close/midnight will be filtered out)")

    # ✅ PRE-COMPUTE WHAT CAN BE PRE-COMPUTED (Before Optuna)
    close_train = df_train[price_col]
    _func, _direction, allowed_optimize = TARGET_MODES[args.target_type]
    assert args.optimize_target in allowed_optimize, (
        f"target_type '{args.target_type}' must be optimized with "
        f"--optimize-target in {allowed_optimize}, got '{args.optimize_target}'"
    )

    # 🔎 ATR% does NOT depend on the window ⇒ compute it ONCE for the whole search
    train_atr = None
    train_atr_pct = None
    if use_atr_threshold:
        train_atr, train_atr_pct = compute_atr_pct(df_train, price_col, args.ticker, ATR_PERIOD)

    # Per-window LABEL CACHE (labels DO depend on the window)
    _train_label_cache = {}

    def get_train_labels(window: Optional[int]) -> pd.Series:
        """🔎 Build (and cache) training labels for a given regime-normalization window."""
        key = int(window) if window is not None else -1
        if key not in _train_label_cache:
            thr = threshold_from_atr_pct(
                atr_pct=train_atr_pct,
                threshold_atr_14_pct=args.threshold_atr_14_pct,
                normalize_window=(None if key < 0 else key),
                baseline_pct=atr_baseline_pct,
            )
            _train_label_cache[key] = build_labels(
                close=close_train, target_type=args.target_type,
                lookahead_bars=args.lookahead_bars, threshold_pct=thr,
            )
        return _train_label_cache[key]

    if use_atr_threshold and not optimize_atr_window:
        # Fixed configuration ⇒ labels can be precomputed once globally (legacy fast path)
        precomputed_labels = get_train_labels(atr_normalize_window)
        train_threshold_series = threshold_from_atr_pct(
            train_atr_pct, args.threshold_atr_14_pct, atr_normalize_window, atr_baseline_pct)
    elif not use_atr_threshold:
        precomputed_labels = build_labels(
            close=close_train, target_type=args.target_type,
            lookahead_bars=args.lookahead_bars, threshold_pct=args.threshold_pct)
        train_threshold_series = None
    else:
        # 🔎 Window is a trial parameter ⇒ no single global label set
        precomputed_labels = None
        train_threshold_series = None

    if args.verbose:
        print(f"\n🏷️  Labels: target_type='{args.target_type}' (direction={_direction}) "
              f":: {_describe_target_mode(args.target_type, args.lookahead_bars)}")
        if use_atr_threshold:
            _ap = train_atr_pct.dropna()
            if len(_ap) > 0:
                print(f"📐 ATR({ATR_PERIOD})% on train (computed ONCE): median={_ap.median():.4%} | mean={_ap.mean():.4%} "
                      f"| min={_ap.min():.4%} | max={_ap.max():.4%}")
            if optimize_atr_window:
                print(f"🔎 Labels are rebuilt per candidate window through a cache (ATR% reused). "
                      f"Cached windows so far: {len(_train_label_cache)}")
            elif train_threshold_series is not None:
                _tt = train_threshold_series.dropna()
                if len(_tt) > 0:
                    print(f"📐 Effective threshold: mean={_tt.mean():.4%} | min={_tt.min():.4%} | max={_tt.max():.4%} "
                          f"|| {train_threshold_series.isna().sum()} warm-up bars excluded")
                    if isinstance(df_train.index, pd.DatetimeIndex):
                        by_decade = _tt.groupby((_tt.index.year // 10) * 10).mean()
                        if len(by_decade) > 1:
                            decades = " | ".join(f"{int(d)}s:{v:.3%}" for d, v in by_decade.items())
                            print(f"📅 Mean threshold by decade: {decades}")
                else:
                    print(f"⚠️  ATR({ATR_PERIOD}) produced no valid threshold on the training set — all labels will be NaN!")
        print(f"\n🚀 Starting Optuna Optimization with TimeSeriesSplit(n_splits={args.n_split}) for {args.n_trials} trials...")
        print(f"🎯 Optimization Target: {args.optimize_target.upper()} signals only")

    is_short_target = is_short_target_type(args.target_type)

    def objective(trial):
        rsi_period = trial.suggest_int("rsi_period", 5, 30)
        rsi_oversold = trial.suggest_float("rsi_oversold", 10.0, 45.0)
        rsi_overbought = trial.suggest_float("rsi_overbought", 55.0, 90.0)
        rsi_mode = trial.suggest_categorical("rsi_mode", ["momentum", "reversion"])
        macd_fast = trial.suggest_int("macd_fast", 6, 16)
        macd_slow = trial.suggest_int("macd_slow", 20, 40)
        macd_signal = trial.suggest_int("macd_signal", 5, 15)
        one_euro_min = trial.suggest_float("one_euro_min", 1.0, 50.0)
        # 🧭 beta units depend on the One-Euro input representation (points vs percent-like)
        if oe_normalized:
            one_euro_factor = trial.suggest_float("one_euro_factor", beta_lo, beta_hi, log=True)
        else:
            one_euro_factor = trial.suggest_float("one_euro_factor", beta_lo, beta_hi)
        cooldown_bars = trial.suggest_int("cooldown_bars", cooldown_bars_values[0], cooldown_bars_values[1])

        # 🔎 SEARCH THE REGIME-NORMALIZATION WINDOW (labels depend on it ⇒ cached per window)
        if optimize_atr_window:
            trial_window = trial.suggest_int("atr_normalize_window", atr_win_min, atr_win_max, step=atr_win_step)
            trial_labels = get_train_labels(trial_window)
        else:
            trial_window = atr_normalize_window
            trial_labels = precomputed_labels

        tscv = TimeSeriesSplit(n_splits=getattr(args, "n_split", 10))
        fold_scores = []
        fold_densities = []
        n_samples = len(df_train)
        X = np.arange(n_samples)

        # Run forecast on the FULL df_train.
        # This ensures RSI, MACD, and One-Euro filters have proper historical warmup data.
        df_signals, _ = run_forecast(
            df=df_train,  # <-- Pass full training data for accurate indicator calculation
            price_col=price_col,
            ticker=args.ticker,
            rsi_period=rsi_period,
            rsi_oversold=rsi_oversold,
            rsi_overbought=rsi_overbought,
            rsi_mode=rsi_mode,
            macd_fast=macd_fast,
            macd_slow=macd_slow,
            macd_signal=macd_signal,
            one_euro_min=one_euro_min,
            one_euro_factor=one_euro_factor,
            one_euro_normalize=oe_mode,
            one_euro_log_scale=oe_log_scale,
            one_euro_norm_window=oe_norm_window,
            one_euro_ref_level=oe_ref_level,
            lookahead_bars=args.lookahead_bars,
            threshold_pct=args.threshold_pct,
            threshold_atr_14_pct=args.threshold_atr_14_pct,
            atr_normalize_window=trial_window,
            atr_baseline_pct=atr_baseline_pct,
            target_type=args.target_type,
            use_jit_signals=args.use_jit_signals,
            cooldown_bars=cooldown_bars,
            ignore_overnight=args.ignore_overnight,
            compute_threshold_columns=False,  # 🔎 labels are injected: skip rolling-median diagnostics
            precomputed_labels=trial_labels
        )

        for train_idx, val_idx in tscv.split(X):
            # Manually evaluate metrics ONLY on the validation fold indices.
            # This prevents look-ahead bias while maintaining indicator accuracy.
            val_df = df_signals.iloc[val_idx].dropna(subset=['Signal', 'FutureLabel']).copy()
            fold_total_valid_bars = len(val_df)

            # Filter validation dataframe based on optimization target
            if args.optimize_target == "put_credit":
                val_df_filtered = val_df[val_df['Signal'] == 1].copy()  # Only long signals
            elif args.optimize_target == "call_credit":
                val_df_filtered = val_df[val_df['Signal'] == -1].copy()  # Only short signals
            else:
                val_df_filtered = val_df[val_df['Signal'] != 0].copy()  # Both long and short signals

            fold_density = len(val_df_filtered) / fold_total_valid_bars if fold_total_valid_bars > 0 else 0.0
            fold_densities.append(fold_density)

            if len(val_df_filtered) == 0:
                fold_scores.append(0.0)
                continue

            if is_short_target:
                val_df_filtered['ActualUp'] = (1 - val_df_filtered['FutureLabel'].astype(int))
                val_df_filtered['ActualDown'] = val_df_filtered['FutureLabel'].astype(int)
            else:
                val_df_filtered['ActualUp'] = val_df_filtered['FutureLabel'].astype(int)
                val_df_filtered['ActualDown'] = (1 - val_df_filtered['FutureLabel'].astype(int))

            # Calculate accuracy strictly based on the chosen optimization target
            if args.optimize_target == "put_credit":
                acc = val_df_filtered['ActualUp'].mean()
            elif args.optimize_target == "call_credit":
                acc = val_df_filtered['ActualDown'].mean()
            else:
                val_df_filtered['PredUp'] = (val_df_filtered['Signal'] == 1).astype(int)
                acc = (val_df_filtered['PredUp'] == val_df_filtered['ActualUp']).mean()

            fold_scores.append(acc)

        mean_score = float(np.mean(fold_scores))
        assert 0 <= mean_score <= 1
        std_score = float(np.std(fold_scores))

        mean_density = np.mean(fold_densities)
        density_penalty = abs(mean_density - args.density_target) if mean_density < args.density_target else 0.
        assert 0 <= density_penalty <= 1

        # Alpha controls how much we punish inconsistency across different time periods
        alpha = getattr(args, "alpha", 1.)
        beta = getattr(args, "beta", 4.)
        final_score = mean_score - (alpha * std_score) - (beta * density_penalty)

        # 🔎 Useful diagnostics attached to the trial
        trial.set_user_attr("mean_accuracy", mean_score)
        trial.set_user_attr("std_accuracy", std_score)
        trial.set_user_attr("mean_density", float(mean_density))
        if optimize_atr_window:
            trial.set_user_attr("atr_window_years", float(trial_window) / 252.0)

        return final_score

    sampler = optuna.samplers.TPESampler(seed=args.seed, n_startup_trials=99, )

    create_study_kwargs = {
        'direction': 'maximize',
        'sampler': sampler,
    }

    if args.optuna_db:
        # 🧭 Include the threshold + window-search + One-Euro modes so incompatible spaces never mix
        study_name = f"{args.ticker}_{args.dataset_id}_{args.target_type}"
        if use_atr_threshold:
            study_name += f"_atr{args.threshold_atr_14_pct:g}"
            if optimize_atr_window:
                study_name += f"_wopt{atr_win_min}-{atr_win_max}s{atr_win_step}_bp{atr_baseline_pct:g}"
            elif atr_normalize_window:
                study_name += f"_nw{int(atr_normalize_window)}_bp{atr_baseline_pct:g}"
        else:
            study_name += f"_th{args.threshold_pct:g}"
        if oe_mode != "none":
            study_name += f"_oe{oe_mode}"
        if getattr(args, 'optuna_study_name', None):
            study_name = args.optuna_study_name

        def parse_storage_url(url: str):
            """Convertit une chaîne d'URL en objet Storage Optuna adapté."""
            if url.startswith("journal://"):
                # Extrait le chemin après "journal://"
                file_path = url.replace("journal://", "", 1)
                return JournalStorage(JournalFileBackend(file_path))

            # Pour sqlite://, postgresql://, redis://, etc.
            return url

        storage = parse_storage_url(args.optuna_db)

        create_study_kwargs['storage'] = storage
        create_study_kwargs['study_name'] = study_name
        create_study_kwargs['load_if_exists'] = True

        if args.verbose:
            print(f"🗃️  Optuna study name: {study_name}")

        # Check for existing completed trials
        try:
            existing_study = optuna.load_study(
                study_name=study_name,
                storage=storage
            )
            completed_trials = [t for t in existing_study.trials if t.state == optuna.trial.TrialState.COMPLETE]
            if completed_trials:
                best_trial = existing_study.best_trial
                print("\n📂 Found existing Optuna study with completed trials!")
                print("🏆 Best Candidate so far:")
                for k, v in best_trial.params.items():
                    print(f"   {k}: {v}")
                print(f"   Best CV Accuracy: {best_trial.value:.8f}\n")
        except KeyError:
            pass  # Study does not exist yet, will be created

    def perfect_score_callback(study, trial):
        if study.best_value is not None and study.best_value >= 0.9999:
            print("\n🎯 Perfect score reached (≥ 0.9999). Stopping optimization early.")
            study.stop()

    study = optuna.create_study(**create_study_kwargs)
    study.optimize(objective, n_trials=args.n_trials, show_progress_bar=args.verbose, timeout=args.timeout, callbacks=[perfect_score_callback, ])

    best_params = study.best_params
    # 🔎 The winning window becomes the effective configuration
    effective_window = best_params.get('atr_normalize_window', atr_normalize_window)

    if args.verbose:
        print("\n✅ Optimization Complete!")
        print("🏆 Best Parameters:")
        for k, v in best_params.items():
            print(f"   {k}: {v}")
        print(f"   Best CV Accuracy: {study.best_value:.8f}")
        if optimize_atr_window:
            print(f"   🔎 Winning regime window: {effective_window} bars "
                  f"(≈ {float(effective_window) / 252.0:.2f} years on daily bars) "
                  f"| cached windows: {len(_train_label_cache)}\n")
        else:
            print("")

    # 🔎 Score-per-window summary: which window actually wins empirically?
    if optimize_atr_window and not args.disable_print:
        per_window = {}
        for t in study.trials:
            if t.state != optuna.trial.TrialState.COMPLETE or t.value is None:
                continue
            w = t.params.get('atr_normalize_window', None)
            if w is None:
                continue
            w = int(w)
            rec = per_window.setdefault(w, {'best': -np.inf, 'n': 0, 'acc': 0.0})
            rec['n'] += 1
            if t.value > rec['best']:
                rec['best'] = t.value
                rec['acc'] = t.user_attrs.get('mean_accuracy', float('nan'))
        if per_window:
            print("\n" + "=" * 68)
            print("🔎 ATR REGIME WINDOW — SCORE PER WINDOW (best trial for each)")
            print("=" * 68)
            print(f"{'Window':>8} {'≈Years':>8} {'Trials':>7} {'BestScore':>12} {'MeanAcc':>10}")
            print("-" * 68)
            for w, rec in sorted(per_window.items(), key=lambda kv: kv[1]['best'], reverse=True):
                marker = " 🏆" if w == int(effective_window) else ""
                print(f"{w:>8} {w / 252.0:>8.2f} {rec['n']:>7} {rec['best']:>12.6f} {rec['acc'] * 100:>9.2f}%{marker}")
            print("=" * 68 + "\n")

    # Helper to run forecast and print results
    def run_and_report(df_subset, label, optimize_target, plot_results=False, params=None):
        assert params is not None

        # 🔎 Use the effective (possibly optimized) window for this report
        eff_window = params.get('atr_normalize_window', effective_window)

        # Use cached/precomputed labels if the subset is the training set
        labels_to_use = None
        if df_subset is df_train:
            if use_atr_threshold:
                labels_to_use = get_train_labels(eff_window)
            elif precomputed_labels is not None:
                labels_to_use = precomputed_labels

        df_results, metrics = run_forecast(
            df=df_subset, price_col=price_col, ticker=args.ticker,
            rsi_period=params.get('rsi_period', args.rsi_period),
            rsi_oversold=params.get('rsi_oversold', args.rsi_oversold),
            rsi_overbought=params.get('rsi_overbought', args.rsi_overbought),
            rsi_mode=params.get('rsi_mode', args.rsi_mode),
            macd_fast=params.get('macd_fast', args.macd_fast),
            macd_slow=params.get('macd_slow', args.macd_slow),
            macd_signal=params.get('macd_signal', args.macd_signal),
            one_euro_min=params.get('one_euro_min', args.one_euro_min),
            one_euro_factor=params.get('one_euro_factor', args.one_euro_factor),
            one_euro_normalize=oe_mode,
            one_euro_log_scale=oe_log_scale,
            one_euro_norm_window=oe_norm_window,
            one_euro_ref_level=oe_ref_level,
            lookahead_bars=args.lookahead_bars,
            threshold_pct=args.threshold_pct,
            threshold_atr_14_pct=args.threshold_atr_14_pct,
            atr_normalize_window=eff_window,
            atr_baseline_pct=atr_baseline_pct,
            target_type=args.target_type,
            use_jit_signals=args.use_jit_signals,
            cooldown_bars=params.get('cooldown_bars', 0),
            ignore_overnight=args.ignore_overnight,
            compute_threshold_columns=True,  # diagnostics needed for reporting
            precomputed_labels=labels_to_use
        )
        if not args.disable_print:
            print(f"\n📊 {label} Evaluation")
            print(f"   Ticker: {args.ticker} | Data range: {df_subset.index[0].strftime('%Y-%m-%d_%H%M')} to {df_subset.index[-1].strftime('%Y-%m-%d_%H%M')} ({len(df_subset)} bars)")
            if args.optimize_target in ["both"]:
                print(f"   Total Signals: {metrics.get('total_signals', 0)}")
                print(f"   Density: {metrics.get('total_signals', 0) / len(df_subset):.2%}")
                print(f"   Overall Accuracy: {metrics.get('accuracy', 0) * 100:.2f}%")
            if args.optimize_target in ["put_credit"]:
                print(f"   Density: {metrics.get('long_signals', 0) / len(df_subset):.2%}")
                print(f"   Long Signals: {metrics.get('long_signals', 0)} | Accuracy: {metrics.get('long_accuracy', 0) * 100:.2f}%")
            if args.optimize_target in ["call_credit"]:
                print(f"   Density: {metrics.get('short_signals', 0) / len(df_subset):.2%}")
                print(f"   Short Signals: {metrics.get('short_signals', 0)} | Accuracy: {metrics.get('short_accuracy', 0) * 100:.2f}%")
            print(f"   Look-ahead Horizon: {args.lookahead_bars} bars")
            print(f"   Target Mode: '{args.target_type}' ({_describe_target_mode(args.target_type, args.lookahead_bars)})")
            print(f"   One-Euro input: {_describe_one_euro_mode(oe_mode, oe_log_scale, oe_norm_window, oe_ref_level)} "
                  f"| min={params.get('one_euro_min', args.one_euro_min):.4f} | beta={params.get('one_euro_factor', args.one_euro_factor):.4f}")
            # ⚖️ Threshold reporting (dynamic ATR vs static %)
            if use_atr_threshold and 'ThresholdPct' in df_results.columns:
                eff = df_results['ThresholdPct'].dropna()
                atr_pct_col = df_results['ATRPct'].dropna()
                mean_pct = eff.mean() if len(eff) else float('nan')
                med_atr_pct = atr_pct_col.median() if len(atr_pct_col) else float('nan')
                if eff_window:
                    rel = df_results['ATRRelVol'].dropna()
                    rel_mean = rel.mean() if len(rel) else float('nan')
                    print(f"   Threshold For Creating Target: {args.threshold_atr_14_pct:g} × {atr_baseline_pct:.4%} × relvol "
                          f"[regime-normalized W={int(eff_window)} ≈ {int(eff_window) / 252.0:.2f}y] | mean effective: {mean_pct * 100:.4f}% "
                          f"| mean relvol: {rel_mean:.3f} | median ATR%: {med_atr_pct:.4%}")
                else:
                    print(f"   Threshold For Creating Target: ATR({ATR_PERIOD}) × {args.threshold_atr_14_pct:g} "
                          f"[dynamic, scale-invariant] | mean effective: {mean_pct * 100:.4f}% of close "
                          f"| median ATR%: {med_atr_pct:.4%}")
                if isinstance(df_results.index, pd.DatetimeIndex) and len(eff) > 0:
                    by_decade = eff.groupby((eff.index.year // 10) * 10).mean()
                    if len(by_decade) > 1:
                        decades = " | ".join(f"{int(d)}s:{v:.3%}" for d, v in by_decade.items())
                        print(f"   📅 Mean threshold by decade: {decades}")
                print("")
            else:
                print(f"   Threshold For Creating Target: {args.threshold_pct * 100:.2f}%\n")
        if plot_results and not args.disable_plot_sample:
            # Determine test win rate based on optimization target
            if args.optimize_target == "put_credit":
                wr = metrics.get('long_accuracy', 0.0)
            elif args.optimize_target == "call_credit":
                wr = metrics.get('short_accuracy', 0.0)
            else:
                wr = metrics.get('accuracy', 0.0)

            plot_forecast_results(df=df_results, price_col=price_col, sample=args.plot_sample, optimize_target=optimize_target, test_win_rate=wr, target_type=args.target_type)
        return df_results, metrics

    # Run on training set (backtest)
    _, metrics_train = run_and_report(df_subset=df_train, label="🔧 TRAINING SET (Backtest)", optimize_target=args.optimize_target, plot_results=False, params=best_params)

    # Run on test set (final evaluation) a.k.a. test set :)
    df_results_val, metrics_val = run_and_report(df_subset=df_test, label="✅ TEST SET (Final Evaluation)", optimize_target=args.optimize_target, plot_results=True, params=best_params)

    # Print comparison summary
    if not args.disable_print and metrics_train and metrics_val:
        print("\n" + "=" * 60)
        print("📈 TRAIN vs TEST COMPARISON")
        print("=" * 60)
        print(f"{'Metric':<24} {'Train':>10} {'Test':>12} {'Δ':>10}")
        print("-" * 60)
        for key in ['accuracy', 'long_accuracy', 'short_accuracy']:
            if key == 'accuracy' and args.optimize_target in ["put_credit", "call_credit"]:
                continue
            if key == 'long_accuracy' and args.optimize_target in ["both", "call_credit"]:
                continue
            if key == 'short_accuracy' and args.optimize_target in ["both", "put_credit"]:
                continue
            train_val = metrics_train.get(key, 0) * 100
            val_val = metrics_val.get(key, 0) * 100
            delta = val_val - train_val
            print(f"{key:<25} {train_val:>11.2f}% {val_val:>11.2f}% {delta:>+9.2f}%")
        print("=" * 60 + "\n")

    # 💾 Save best model at the end of optimization
    total_bars_val = metrics_val.get('total_bars', len(df_test))
    signal_density = metrics_val.get('total_signals', 0) / total_bars_val if total_bars_val > 0 else 0.0
    if args.optimize_target == "put_credit":
        signal_density = metrics_val.get('long_signals', 0) / total_bars_val if total_bars_val > 0 else 0.0
    elif args.optimize_target == "call_credit":
        signal_density = metrics_val.get('short_signals', 0) / total_bars_val if total_bars_val > 0 else 0.0
    # Persist the effective settings (window may come from the search)
    args.atr_normalize_window = effective_window
    args.atr_baseline_pct = atr_baseline_pct
    args.optimize_atr_window = optimize_atr_window
    args.one_euro_normalize = oe_mode
    args.one_euro_log_scale = oe_log_scale
    args.one_euro_norm_window = oe_norm_window
    args.one_euro_ref_level = oe_ref_level
    save_best_model(
        output_dir=args.output_dir,
        best_params=best_params,
        metrics_train=metrics_train,
        metrics_val=metrics_val,
        args=args,
        signal_density=signal_density,
        command_line=command_line,
    )

    return metrics_val, metrics_train


if __name__ == "__main__":
    parser = setup_argparse()
    args = parser.parse_args()
    entry(args)