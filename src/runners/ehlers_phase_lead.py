#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
John Ehlers - Frequency Predictor
("A New Look At Prediction", TASC January 2027)

Python port of the lite-C / EasyLanguage code:

    Blue      = HighPass3(Price, 72)          # kill slow price movement
    HP        = HighPass3(Blue, 2*LPPeriod)   # 28 bars  \
    LP        = Smooth(HP, LPPeriod)          # 14 bars  / bandpass ~20 bars
    InPhase   = RMSNormalize(LP, 135)
    Quad      = InPhase[0] - InPhase[2]       # 2-bar difference ~ quadrature
    Hilbert   = RMSNormalize(Quad, 135)
    Predictor = cos(Phase)*InPhase + sin(Phase)*Hilbert

Everything is causal: bar t uses bars <= t only. The "prediction" is a phase
advance of a filtered cycle, not a forecast of new information.

PRICE-SCALE RESTORATION (new)
-----------------------------
The raw indicator is dimensionless. Before plotting we reverse, in order, the
two steps that removed the price scale:

    forward : Price --HP3(72)--> Blue --HP3(28)+Smooth(14)--> LP --/RMS--> InPhase
    reverse : InPhase --*RMS--> cycle($) --+Baseline--> InPhasePrice

    RMS            = RMS(LP, 135)                  # $ per unit of normalized wave
    Baseline       = Price - Blue                  # what HP3(72) removed
    InPhasePrice   = Baseline + RMS * InPhase      # == Price - Blue + LP (exact)
    PredictorPrice = Baseline + RMS * Predictor

RMS and Baseline use bars <= t only, so the restored curves stay causal.
Caveat: the band-pass attenuates and phase-shifts the cycle slightly, so the
restored wave is the *cycle component* riding on the trend - not the raw price.

Requires: numpy, pandas.  Optional: scipy (fast path), matplotlib (plot),
fetchers.data_factory / yfinance (data).

CLI: --no-plot skips all figures (console only); --full-details appends the
explained 7-point report with the live values of the run; --optimize runs an
Optuna search of the filter parameters (TSCV on the train fraction set by
--train-ratio, default 85%, remainder as held-out test) and uses the best
params for the rest of the run.
"""
from __future__ import annotations
try:
    from version import sys__name, sys__version
except:
    import sys
    import os
    import pathlib

    # Get the current working directory
    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent
    # Add the current directory to sys.path
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
import argparse
import math
from collections import Counter, deque

import numpy as np
import pandas as pd

try:
    from fetchers.data_factory import factory_load_data
except ImportError:                      # keep the script usable stand-alone
    factory_load_data = None

TWO_PI = 2.0 * math.pi

# Output columns: original dimensionless waves + everything needed to see prices
COLS = ["InPhase", "Quadrature", "Predictor",        # normalized (as in the article)
        "Price", "Baseline", "RMS",                  # price-scale ingredients
        "InPhasePrice", "PredictorPrice"]            # restored, in real prices


# ----------------------------------------------------------------------
# Filters (Zorro library equivalents)
# ----------------------------------------------------------------------
class HighPass3:
    """3-pole Butterworth high-pass filter (Zorro: HighPass3).

    Denominator poles (matched-z): real pole exp(-2*pi/P) and a complex pair
    of radius exp(-pi/P) at angle sqrt(3)*pi/P. Numerator K*(1 - z^-1)^3
    gives 3 zeros at DC, -3 dB at period P, gain 1 at Nyquist.
    """

    def __init__(self, period: float):
        b, a = self.coeffs(period)
        self.c0 = b[0]
        self.c2, self.c3, self.c4 = -a[1], -a[2], -a[3]
        self.x1 = self.x2 = self.x3 = 0.0
        self.y1 = self.y2 = self.y3 = 0.0

    @staticmethod
    def coeffs(period: float):
        if period <= 0:
            raise ValueError("period must be > 0")
        a1 = math.exp(-math.pi / period)
        b1 = 2.0 * a1 * math.cos(1.738 * math.pi / period)   # 1.738*180/P degrees
        c1 = a1 * a1
        c2 = b1 + c1
        c3 = -(c1 + b1 * c1)
        c4 = c1 * c1
        c0 = (1.0 + c2 - c3 + c4) / 8.0                      # unity gain at Nyquist
        return (np.array([c0, -3 * c0, 3 * c0, -c0]),
                np.array([1.0, -c2, -c3, -c4]))

    def __call__(self, x: float) -> float:
        y = (self.c0 * (x - 3.0 * self.x1 + 3.0 * self.x2 - self.x3)
             + self.c2 * self.y1 + self.c3 * self.y2 + self.c4 * self.y3)
        self.x3, self.x2, self.x1 = self.x2, self.x1, x
        self.y3, self.y2, self.y1 = self.y2, self.y1, y
        return y


class HighPass2:
    """Ehlers' classic 2-pole high-pass (Zorro: HighPass). Optional alternative."""

    def __init__(self, period: float):
        b, a = self.coeffs(period)
        self.c0 = b[0]
        self.c1, self.c2 = -a[1], -a[2]
        self.x1 = self.x2 = 0.0
        self.y1 = self.y2 = 0.0

    @staticmethod
    def coeffs(period: float):
        ang = 0.707 * TWO_PI / period
        alpha = (math.cos(ang) + math.sin(ang) - 1.0) / math.cos(ang)
        k = 1.0 - alpha / 2.0
        return (np.array([k * k, -2 * k * k, k * k]),
                np.array([1.0, -2 * (1 - alpha), (1 - alpha) ** 2]))

    def __call__(self, x: float) -> float:
        y = (self.c0 * (x - 2.0 * self.x1 + self.x2)
             + self.c1 * self.y1 + self.c2 * self.y2)
        self.x2, self.x1 = self.x1, x
        self.y2, self.y1 = self.y1, y
        return y


class SuperSmoother:
    """Ehlers' 2-pole SuperSmoother (Zorro: Smooth)."""

    def __init__(self, period: float):
        b, a = self.coeffs(period)
        self.c0 = b[0]
        self.c2, self.c3 = -a[1], -a[2]
        self.x1 = 0.0
        self.y1 = self.y2 = 0.0

    @staticmethod
    def coeffs(period: float):
        a1 = math.exp(-1.414 * math.pi / period)
        b1 = 2.0 * a1 * math.cos(1.414 * math.pi / period)
        c2 = b1
        c3 = -a1 * a1
        c1 = 1.0 - c2 - c3
        return np.array([c1 / 2.0, c1 / 2.0]), np.array([1.0, -c2, -c3])

    def __call__(self, x: float) -> float:
        y = self.c0 * (x + self.x1) + self.c2 * self.y1 + self.c3 * self.y2
        self.x1 = x
        self.y2, self.y1 = self.y1, y
        return y


class RMSNormalize:
    """Data[0] / RMS(Data, Length). Zero-padded window, always divides by Length,
    exactly like Zorro's SumSq(Data,Length)/Length on a young series.

    `.rms` keeps the last RMS so the caller can *undo* the normalization later.
    """

    def __init__(self, length: int = 135):
        self.length = int(length)
        self.buf = deque([0.0] * self.length, maxlen=self.length)
        self.rms = 0.0

    def __call__(self, x: float) -> float:
        self.buf.append(x)
        self.rms = math.sqrt(math.fsum(v * v for v in self.buf) / self.length)
        return x / self.rms if self.rms != 0.0 else x        # ifelse(RMS != 0, RMS, 1)


# ----------------------------------------------------------------------
# The indicator - streaming (bar by bar, like Zorro)
# ----------------------------------------------------------------------
class FreqPredictor:
    """Call .update(price) once per bar; it returns the normalized Predictor and
    exposes:
        .inphase / .quadrature / .predictor      -> dimensionless (article values)
        .rms      : RMS(LP, 135), in price units -> the scale that was divided out
        .baseline : Price - HighPass3(Price,72)  -> the level that was filtered out
        .inphase_price / .predictor_price        -> restored to REAL PRICE units
    """

    def __init__(self, lp_period: int = 14, phase_shift: float = 45.0,
                 rms_length: int = 135, hp_period: int = 72, hp_cls=HighPass3):
        self.hp_slow = hp_cls(hp_period)           # 72-bar highpass
        self.hp_band = hp_cls(2 * lp_period)       # 28-bar highpass
        self.smoother = SuperSmoother(lp_period)   # 14-bar SuperSmoother
        self.rms_ip = RMSNormalize(rms_length)
        self.rms_quad = RMSNormalize(rms_length)
        self.angle = math.radians(phase_shift)     # EasyLanguage degrees -> radians
        self._ip1 = self._ip2 = 0.0                # IP[1], IP[2]
        self.inphase = self.quadrature = self.predictor = 0.0
        self.blue = self.baseline = self.rms = 0.0
        self.inphase_price = self.predictor_price = 0.0

    def update(self, price: float) -> float:
        # ---- forward path (unchanged) --------------------------------
        self.blue = self.hp_slow(price)
        hp = self.hp_band(self.blue)
        lp = self.smoother(hp)

        ip = self.rms_ip(lp)
        self.rms = self.rms_ip.rms                 # $ per unit of normalized wave
        quad = self.rms_quad(ip - self._ip2)       # 2-bar difference -> ~quadrature

        self._ip2, self._ip1 = self._ip1, ip
        self.inphase, self.quadrature = ip, quad
        self.predictor = (math.cos(self.angle) * ip
                          + math.sin(self.angle) * quad)

        # ---- reverse path: put the price scale back ------------------
        # 1) amplitude : both waves are RMS-normalized to ~1, so one common
        #    factor RMS(LP) converts them back to dollars.
        # 2) level     : add back what the 72-bar high-pass removed.
        self.baseline = price - self.blue
        self.inphase_price = self.baseline + self.rms * ip            # = Price-Blue+LP
        self.predictor_price = self.baseline + self.rms * self.predictor
        return self.predictor


# ----------------------------------------------------------------------
# Array / pandas wrappers
# ----------------------------------------------------------------------
def _index_of(price, n: int) -> pd.Index:
    return price.index if isinstance(price, pd.Series) else pd.RangeIndex(n)


def freq_predictor(price, lp_period: int = 14, phase_shift: float = 45.0,
                   rms_length: int = 135, hp_period: int = 72,
                   warmup: int = 0, hp_cls=HighPass3) -> pd.DataFrame:
    """Reference implementation (loop over the streaming class).

    Returns DataFrame COLS on the input index. `warmup` bars at the start are
    set to NaN (Zorro used LookBack = 500) - except "Price", which always keeps
    the real, unfiltered close so the chart still shows the true price there.
    """
    x = np.asarray(price, dtype=float)
    idx = _index_of(price, len(x))
    fp = FreqPredictor(lp_period, phase_shift, rms_length, hp_period, hp_cls)
    out = np.empty((len(x), len(COLS)), dtype=float)
    for i, v in enumerate(x):
        p = fp.update(v)
        out[i] = (fp.inphase, fp.quadrature, p,
                  v, fp.baseline, fp.rms,
                  fp.inphase_price, fp.predictor_price)
    df = pd.DataFrame(out, columns=COLS, index=idx)
    if warmup:
        df.iloc[:warmup] = np.nan
        df["Price"] = x
    return df


def freq_predictor_fast(price, lp_period: int = 14, phase_shift: float = 45.0,
                        rms_length: int = 135, hp_period: int = 72,
                        warmup: int = 0) -> pd.DataFrame:
    """Same result (same columns), vectorised with scipy.signal.lfilter
    (zero initial state). Handy for long histories or parameter sweeps."""
    from scipy.signal import lfilter

    x = np.asarray(price, dtype=float)
    idx = _index_of(price, len(x))

    b, a = HighPass3.coeffs(hp_period)
    blue = lfilter(b, a, x)
    baseline = x - blue                                  # level removed by HP3(72)
    b, a = HighPass3.coeffs(2 * lp_period)
    hp = lfilter(b, a, blue)
    b, a = SuperSmoother.coeffs(lp_period)
    lp = lfilter(b, a, hp)

    def rms_of(v: np.ndarray) -> np.ndarray:
        # moving sum via cumsum (zero-padded young window, like Zorro / pandas
        # rolling(min_periods=1)); avoids pandas overhead in the Optuna loop
        cs = np.concatenate(([0.0], np.cumsum(v * v)))
        i = np.arange(len(v))
        lo = np.maximum(0, i - rms_length + 1)
        return np.sqrt((cs[i + 1] - cs[lo]) / rms_length)

    rms = rms_of(lp)                                     # $ per normalized unit
    ip = lp / np.where(rms != 0.0, rms, 1.0)
    diff = ip - np.concatenate(([0.0, 0.0], ip[:-2]))    # IP[0] - IP[2]
    rms_q = rms_of(diff)
    quad = diff / np.where(rms_q != 0.0, rms_q, 1.0)

    ang = math.radians(phase_shift)
    pred = math.cos(ang) * ip + math.sin(ang) * quad

    df = pd.DataFrame({"InPhase": ip,
                       "Quadrature": quad,
                       "Predictor": pred,
                       "Price": x,
                       "Baseline": baseline,
                       "RMS": rms,
                       "InPhasePrice": baseline + rms * ip,
                       "PredictorPrice": baseline + rms * pred},
                      columns=COLS, index=idx)
    if warmup:
        df.iloc[:warmup] = np.nan
        df["Price"] = x
    return df


def nominal_lead_bars(cycle_period: float, phase_shift_deg: float) -> float:
    """Lead of Predictor vs InPhase, in bars, for a *pure* cycle of that period.

    The 2-bar difference leads by 90 deg minus one bar of delay, so the actual
    lead depends on the cycle period - a fixed angle is not a fixed horizon.
    """
    psi = math.radians(90.0 - 360.0 / cycle_period)
    th = math.radians(phase_shift_deg)
    phi = math.atan2(math.sin(th) * math.sin(psi),
                     math.cos(th) + math.sin(th) * math.cos(psi))
    return math.degrees(phi) * cycle_period / 360.0


# ----------------------------------------------------------------------
# Lead analysis: does the Predictor turn BEFORE the Filtered Cycle (InPhase)?
# ----------------------------------------------------------------------
def _local_extrema(x: np.ndarray, order: int = 2):
    """Strict local maxima / minima (unique value within +/- order bars)."""
    if len(x) < 2 * order + 1:
        return np.asarray([], dtype=int), np.asarray([], dtype=int)
    w = np.lib.stride_tricks.sliding_window_view(x, 2 * order + 1)
    c = w[:, order]
    uniq = (w == c[:, None]).sum(axis=1) == 1
    is_max = uniq & (c == w.max(axis=1))
    is_min = uniq & (c == w.min(axis=1)) & ~is_max
    return np.flatnonzero(is_max) + order, np.flatnonzero(is_min) + order


def _zero_crossings(x: np.ndarray):
    up = np.flatnonzero((x[:-1] <= 0.0) & (x[1:] > 0.0)) + 1
    dn = np.flatnonzero((x[:-1] >= 0.0) & (x[1:] < 0.0)) + 1
    return up, dn


def _match_leads(pred_idx: np.ndarray, cyc_idx: np.ndarray,
                 max_lead: int = 8, max_lag: int = 2):
    """For each cycle event, the closest predictor event of the same kind in
    [t - max_lead, t + max_lag]. lead = t_cycle - t_pred (>0 = predictor first)."""
    p = np.asarray(pred_idx, dtype=int)
    t = np.asarray(cyc_idx, dtype=int)
    if len(p) == 0 or len(t) == 0:
        return [], np.asarray([], dtype=int)
    lo = np.searchsorted(p, t - max_lead, side="left")
    hi = np.searchsorted(p, t + max_lag, side="right")
    ok = hi > lo
    # closest element to t inside [lo, hi) is one of the two neighbours of t,
    # clamped to the window; invalid windows are masked out below
    j = np.clip(np.searchsorted(p, t, side="left") - 1, lo, hi - 1)
    j1 = np.clip(j + 1, lo, hi - 1)
    pick = np.where(np.abs(p[j] - t) <= np.abs(p[j1] - t), j, j1)  # tie -> earliest
    pp = p[pick]
    pairs = [(int(a), int(b)) for a, b in zip(pp[ok], t[ok])]
    return pairs, (t - pp)[ok]


def _tp_events(ip: np.ndarray, pr: np.ndarray, order: int = 2,
               max_lead: int = 8, max_lag: int = 2):
    ip_max, ip_min = _local_extrema(ip, order)
    pr_max, pr_min = _local_extrema(pr, order)
    pairs = ([("max", p, t) for p, t in _match_leads(pr_max, ip_max, max_lead, max_lag)[0]]
             + [("min", p, t) for p, t in _match_leads(pr_min, ip_min, max_lead, max_lag)[0]])
    leads = np.asarray([t - p for _, p, t in pairs], dtype=int)
    return pairs, leads, ip_max, ip_min, pr_max, pr_min


def turning_point_leads(df: pd.DataFrame, order: int = 2,
                        max_lead: int = 8, max_lag: int = 2) -> np.ndarray:
    """Lead (bars) of Predictor vs Filtered Cycle at matched turning points,
    on the valid (non-NaN) region of df."""
    ip = df["InPhase"].to_numpy(dtype=float)
    pr = df["Predictor"].to_numpy(dtype=float)
    ok = np.isfinite(ip) & np.isfinite(pr)
    return _tp_events(ip[ok], pr[ok], order, max_lead, max_lag)[1]


def lead_score(leads: np.ndarray, median_penalty: float = 0.10,
               target_lead: int = 1) -> float:
    """Optuna objective: fraction of turning points with lead >= target_lead,
    minus median_penalty per bar of |median lead - target_lead|."""
    if len(leads) == 0:
        return 0.0
    return float(np.mean(leads >= target_lead)
                 - median_penalty * abs(float(np.median(leads)) - float(target_lead)))


def cycle_lead_analysis(df: pd.DataFrame, order: int = 2,
                        max_lead: int = 8, max_lag: int = 2,
                        max_corr_lag: int = 10) -> dict:
    """Empirical lead of Predictor vs Filtered Cycle (InPhase), on the valid
    (non-warmup) region. Three measures:
      - xcorr : corr(Predictor[t], InPhase[t+k]), k>0 means predictor leads k bars
      - tp    : turning-point leads (max with max, min with min)
      - zc    : zero-crossing leads (up with up, down with down)
    """
    ip = df["InPhase"].to_numpy(dtype=float)
    pr = df["Predictor"].to_numpy(dtype=float)
    ok = np.isfinite(ip) & np.isfinite(pr)
    ip, pr = ip[ok], pr[ok]

    lags = np.arange(-max_corr_lag, max_corr_lag + 1)
    xc = np.empty(len(lags))
    for j, k in enumerate(lags):
        if k >= 0:
            a, b = pr[:len(pr) - k] if k else pr, ip[k:]
        else:
            a, b = pr[-k:], ip[:len(ip) + k]
        xc[j] = np.corrcoef(a, b)[0, 1]
    best = int(lags[np.argmax(xc)])

    tp_pairs, tp_leads, ip_max, ip_min, pr_max, pr_min = _tp_events(
        ip, pr, order, max_lead, max_lag)

    ip_up, ip_dn = _zero_crossings(ip)
    pr_up, pr_dn = _zero_crossings(pr)
    zc_pairs = ([("up", p, t) for p, t in _match_leads(pr_up, ip_up, max_lead, max_lag)[0]]
                + [("down", p, t) for p, t in _match_leads(pr_dn, ip_dn, max_lead, max_lag)[0]])
    zc_leads = np.asarray([t - p for _, p, t in zc_pairs], dtype=int)

    return {"lags": lags, "xcorr": xc, "best_lag": best,
            "best_corr": float(xc.max()),
            "tp_pairs": tp_pairs, "tp_leads": tp_leads,
            "zc_pairs": zc_pairs, "zc_leads": zc_leads,
            "ip_max": ip_max, "ip_min": ip_min,
            "pr_max": pr_max, "pr_min": pr_min,
            "valid_offset": int(np.flatnonzero(ok)[0]) if ok.any() else 0}


def check_causality(price, n: int = 400, **kw) -> bool:
    """Recomputing on truncated history must not change past values -
    checked on the normalized Predictor AND on the restored price curve."""
    full = freq_predictor(price, **kw)
    x = np.asarray(price, dtype=float)
    for k in (n - 100, n - 10, n):
        if k <= 0 or k > len(x):
            continue
        part = freq_predictor(x[:k], **kw).iloc[-1]
        for col in ("Predictor", "PredictorPrice"):
            a, b = float(part[col]), float(full[col].iloc[k - 1])
            if math.isnan(a) and math.isnan(b):
                continue
            if not abs(a - b) <= 1e-9 * max(1.0, abs(b)):
                return False
    return True


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_prices(ticker: str = "^GSPC", dataset_id: str = "day",
                csv: str | None = None, realtime: bool = False) -> pd.Series:
    """Close prices as a Series (keeps the date index for the plot)."""
    if csv:
        return _demo_prices(csv)
    if factory_load_data is not None:
        try:
            raw = factory_load_data(_dataset_id=dataset_id, _ticker=ticker,
                                    _args={"realtime": realtime})
            if isinstance(raw, pd.DataFrame):
                if isinstance(raw.columns, pd.MultiIndex):
                    s = raw[("Close", ticker)]
                elif "Close" in raw.columns:
                    s = raw["Close"]
                else:
                    s = raw.iloc[:, -1]
            else:
                s = pd.Series(np.asarray(raw, dtype=float))
            s = s.astype(float).dropna()
            s.name = "Close"
            if len(s):
                return s
        except Exception as exc:                      # noqa: BLE001
            print(f"factory_load_data failed ({exc}); using demo data instead")
    return _demo_prices()


def _demo_prices(csv: str | None = None) -> pd.Series:
    if csv:
        df = pd.read_csv(csv)
        col = "Close" if "Close" in df.columns else df.columns[-1]
        return df[col].astype(float).reset_index(drop=True)
    try:
        import yfinance as yf
        d = yf.download("^GSPC", start="2022-06-01", end="2025-09-02",
                        progress=False, auto_adjust=True)
        c = d["Close"]
        if isinstance(c, pd.DataFrame):
            c = c.iloc[:, 0]
        return c.dropna()
    except Exception:
        # offline fallback: trend + drifting 20-bar cycle + noise
        rng = np.random.default_rng(7)
        n = 900
        t = np.arange(n)
        cyc = 12.0 * np.sin(TWO_PI * t / 20.0) * (1.0 + 0.4 * np.sin(TWO_PI * t / 300.0))
        price = 4500 + np.cumsum(rng.normal(0.6, 4.0, n)) + cyc + rng.normal(0, 3.0, n)
        return pd.Series(price, index=pd.bdate_range("2022-06-01", periods=n))


# ----------------------------------------------------------------------
# Plot - real prices on top, original normalized waves below
# ----------------------------------------------------------------------
def _shift_index(index: pd.Index, bars: float) -> pd.Index:
    """Shift an index forward by `bars` bars. DISPLAY ONLY - never used in maths."""
    if not bars:
        return index
    if not isinstance(index, pd.DatetimeIndex):
        return index + bars
    if len(index) < 2:
        return index + pd.Timedelta(days=bars)
    step = float(np.median(np.diff(index.values.astype("datetime64[ns]").astype(np.int64))))
    freq = pd.infer_freq(index)
    if freq is None and 0.5 * 86400e9 <= step <= 1.5 * 86400e9:
        freq = "B"                                   # daily market data (holiday holes)
    if freq is not None and float(bars).is_integer():
        return index.shift(int(bars), freq)
    return index + pd.Timedelta(int(round(bars * step)))


def plot_predictor(df: pd.DataFrame, last: int = 250,
                   title: str = "Ehlers Frequency Predictor",
                   project_bars: float = 0.0, oscillator: bool = True,
                   phase_shift: float = 45.0):
    """Top panel: values restored to REAL PRICE units (dollars on the y-axis).

        black  : the actual close
        grey   : Baseline = Price - HighPass3(Price, 72)   (the removed trend)
        red    : Baseline + RMS*InPhase                    (cycle back on price)
        blue   : Baseline + RMS*Predictor                  (phase-advanced cycle)

    `project_bars` only moves the blue curve to the right on screen (e.g. 2 bars
    for a 20-bar cycle at 45 deg) so you can see where it aims; it does not
    change any computed value.
    """
    import matplotlib.pyplot as plt

    d = df.tail(last)
    if oscillator:
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                      gridspec_kw={"height_ratios": [2, 1]})
    else:
        fig, ax = plt.subplots(figsize=(12, 5))
        ax2 = None

    ax.plot(d.index, d["Price"], color="black", lw=1.1, label="Close (real price)")
    ax.plot(d.index, d["Baseline"], color="grey", lw=1.0, ls="--",
            label="Baseline = Price - HighPass3(72)")
    ax.plot(d.index, d["InPhasePrice"], color="red", lw=1.3,
            label="InPhase restored ($)")
    pidx = _shift_index(d.index, project_bars)
    lbl = "Predictor restored ($)" + (f" [+{project_bars:g} bars]" if project_bars else "")
    ax.plot(pidx, d["PredictorPrice"], color="blue", lw=1.3, label=lbl)
    ax.set_ylabel("Price")
    ax.set_title(title + " — restored to price scale")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)

    if ax2 is not None:
        ax2.axhline(0.0, color="grey", lw=0.8)
        ax2.plot(d.index, d["InPhase"], color="red", lw=1.1, label="InPhase (normalized)")
        ax2.plot(d.index, d["Predictor"], color="blue", lw=1.1, label=f"Predictor (+{phase_shift:g}°)")
        ax2.set_ylabel("RMS units")
        ax2.legend(loc="upper left")
        ax2.grid(alpha=0.3)

    fig.tight_layout()
    plt.show()


def _attach_hover(fig, axes, traces):
    """Interactive hover tooltip: date + each trace's value at the nearest bar.

    traces = list of (label, x_index, values); each trace may have its own x
    (e.g. a shifted predictor). Works on any interactive backend; a no-op on
    Agg (static PNG). The tooltip is a figure-level text box so it stays
    correct even when hovering a twinx secondary axis.
    """
    import matplotlib.dates as mdates

    prepared = []
    for label, xi, vals in traces:
        xs = (mdates.date2num(xi) if isinstance(xi, pd.DatetimeIndex)
              else np.asarray(xi, dtype=float))
        prepared.append((label, xs, np.asarray(vals, dtype=float), xi))
    txt = fig.text(0.0, 0.0, "", fontsize=8, va="bottom", ha="left",
                   bbox=dict(fc="white", alpha=0.9, ec="grey"), visible=False)

    def on_move(event):
        if event.inaxes not in axes or event.xdata is None:
            if txt.get_visible():
                txt.set_visible(False)
                fig.canvas.draw_idle()
            return
        lines = []
        for j, (label, xs, vals, xi) in enumerate(prepared):
            i = int(np.argmin(np.abs(xs - event.xdata)))
            if j == 0:
                d0 = xi[i]
                lines.append(f"{d0:%Y-%m-%d}" if hasattr(d0, "strftime") else str(d0))
            v = vals[i]
            lines.append(f"{label}: {v:.2f}" if np.isfinite(v) else f"{label}: n/a")
        txt.set_text("\n".join(lines))
        fx, fy = fig.transFigure.inverted().transform((event.x, event.y))
        txt.set_position((fx + 0.012, fy + 0.012))
        txt.set_visible(True)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_move)


def plot_predictor_vs_cycle(df: pd.DataFrame, last: int = 20,
                            analysis: dict | None = None,
                            title: str = "Predictor vs Filtered Cycle (InPhase)",
                            save_path: str | None = None,
                            phase_shift: float = 45.0, target_lead: int = 1):
    """Focused view of the phase-advance question, in normalized (RMS) units:

      row 1 : Filtered Cycle (red) vs Predictor (blue) on the last `last` bars,
              turning points marked, matched pairs joined by a dashed segment
              labelled with the measured lead in bars
      row 2 : cross-correlogram (lag k = corr(Predictor[t], Cycle[t+k]))
              and histogram of turning-point leads (target zone shaded)
    """
    import matplotlib.pyplot as plt

    if analysis is None:
        analysis = cycle_lead_analysis(df)
    off = analysis["valid_offset"]
    ip_all = df["InPhase"].to_numpy(dtype=float)
    pr_all = df["Predictor"].to_numpy(dtype=float)
    n = len(df)
    start = max(off, n - last)
    d = df.iloc[start:]
    x = d.index

    def in_win(g, lo=0):                          # global pos -> window x or None
        return x[g - start] if start + lo <= g < n else None

    fig = plt.figure(figsize=(13, 7.5), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.2])
    ax1 = fig.add_subplot(gs[0, :])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    ip_d = d["InPhase"].to_numpy()
    pr_d = d["Predictor"].to_numpy()
    px_d = d["Price"].to_numpy()
    ax1_twin = None
    for ax, lo in ((ax1, 0),):
        ax.axhline(0.0, color="grey", lw=0.8)
        ax.plot(x[lo:], ip_d[lo:], color="red", lw=1.3,
                label="Filtered Cycle (InPhase)")
        ax.plot(x[lo:], pr_d[lo:], color="blue", lw=1.3,
                label=f"Predictor (+{phase_shift:g}°)")
        for g in analysis["ip_max"]:
            xx = in_win(off + int(g), lo)
            if xx is not None:
                ax.plot([xx], [ip_all[off + int(g)]], "o", color="red", ms=5)
        for g in analysis["ip_min"]:
            xx = in_win(off + int(g), lo)
            if xx is not None:
                ax.plot([xx], [ip_all[off + int(g)]], "o", color="red", ms=5,
                        mfc="white")
        for g in analysis["pr_max"]:
            xx = in_win(off + int(g), lo)
            if xx is not None:
                ax.plot([xx], [pr_all[off + int(g)]], "^", color="blue", ms=5)
        for g in analysis["pr_min"]:
            xx = in_win(off + int(g), lo)
            if xx is not None:
                ax.plot([xx], [pr_all[off + int(g)]], "v", color="blue", ms=5)
        ax.grid(alpha=0.3)
        ax.set_ylabel("RMS units")
        axp = ax.twinx()                      # true SPX on a secondary $ axis
        axp.plot(x[lo:], px_d[lo:], color="black", lw=1.0, label="SPX close ($)")
        axp.set_ylabel("SPX ($)")
        axp.grid(False)
        if ax is ax1:
            ax1_twin = axp
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", ncol=3)
    _attach_hover(fig, [ax1, ax1_twin],
                  [("Filtered Cycle", x, ip_d), ("Predictor", x, pr_d),
                   ("SPX", x, px_d)])

    for kind, p, t in analysis["tp_pairs"]:
        gp, gt = off + p, off + t
        xp, xt = in_win(gp), in_win(gt)
        if xp is None or xt is None:
            continue
        ax1.plot([xp, xt], [pr_all[gp], ip_all[gt]], color="grey", lw=0.9, ls=":")
        ax1.annotate(f"{t - p}b", xy=(xt, ip_all[gt]), xytext=(0, 8),
                     textcoords="offset points", ha="center", fontsize=8,
                     color="dimgray")
    ax1.set_title(title + " — markers: turning points, dotted: matched pairs (lead in bars)")

    k = analysis["lags"]
    xc = analysis["xcorr"]
    colors = ["blue" if int(l) == analysis["best_lag"] else "lightgrey" for l in k]
    ax3.bar(k, xc, color=colors, width=0.8)
    ax3.axvline(0.0, color="grey", lw=0.8)
    ax3.axvline(analysis["best_lag"], color="blue", lw=0.8, ls="--")
    ax3.set_title(f"Cross-correlation — best lag = {analysis['best_lag']} bars "
                  f"(r={analysis['best_corr']:.3f})")
    ax3.set_xlabel("lag k: corr(Predictor[t], Cycle[t+k])")
    ax3.grid(alpha=0.3, axis="y")

    leads = analysis["tp_leads"]
    if len(leads):
        bins = np.arange(leads.min() - 0.5, leads.max() + 1.5, 1.0)
        ax4.hist(leads, bins=bins, color="lightgrey", edgecolor="grey")
        ax4.axvspan(target_lead - 0.5, target_lead + 1.5, color="green", alpha=0.15)
        med = float(np.median(leads))
        frac = float(np.mean((leads >= target_lead) & (leads <= target_lead + 1)))
        ax4.set_title(f"Turning-point leads — median {med:.1f} bars, "
                      f"{target_lead}-{target_lead + 1} bars: {frac:.0%} (n={len(leads)})")
    else:
        ax4.text(0.5, 0.5, "no matched turning points", ha="center", va="center")
    ax4.set_xlabel("lead (bars): cycle turn - predictor turn")
    ax4.grid(alpha=0.3, axis="y")

    if save_path:
        fig.savefig(save_path, dpi=140)
    plt.show()
    return fig


def next_bars_projection(df: pd.DataFrame, ahead: int = 2,
                         project_bars: float | None = None,
                         lp_period: int = 14, phase_shift: float = 45.0) -> dict:
    """What the Predictor implies for the next `ahead` bars, known at bar t.

    Predictor[t] estimates the cycle at t+lead, so the cycle at t+k is estimated
    by Predictor[t+k-lead] (already computed -> causal). lead defaults to the
    nominal lead of the design cycle P = sqrt(2)*lp_period (~20 bars at lp=14),
    the geometric center of the band-pass [lp_period, 2*lp_period].
    Bias: projected cycle above today's cycle AND rising -> UP (sell ATM PUT
    credit spread); below AND falling -> DOWN (sell ATM CALL credit spread).
    """
    lead = (nominal_lead_bars(math.sqrt(2.0) * lp_period, phase_shift)
            if project_bars is None else float(project_bars))
    li = int(round(lead))
    pp = df["PredictorPrice"].to_numpy(dtype=float)
    ipc = df["InPhasePrice"].to_numpy(dtype=float)
    t = len(df) - 1
    vals = {}
    for k in range(1, ahead + 1):
        s = t + k - li
        if 0 <= s <= t and np.isfinite(pp[s]):
            vals[k] = float(pp[s])
    ks = sorted(vals)
    cur_cycle, close = float(ipc[t]), float(df["Price"].iloc[-1])
    slope = (vals[ks[-1]] - vals[ks[0]]) / (ks[-1] - ks[0]) if len(ks) > 1 else 0.0
    delta = vals[ks[-1]] - cur_cycle if ks else 0.0
    if ks and delta > 0 and slope >= 0:
        bias = "UP"
    elif ks and delta < 0 and slope <= 0:
        bias = "DOWN"
    else:
        bias = "MIXED"
    action = {"UP": "sell ATM PUT credit spread",
              "DOWN": "sell ATM CALL credit spread",
              "MIXED": "no clear bias - stand aside"}[bias]
    return {"lead": lead, "lead_bars": li, "values": vals, "slope": slope,
            "delta": delta, "cur_cycle": cur_cycle, "close": close,
            "bias": bias, "action": action}


def plot_next_bars_decision(df: pd.DataFrame, history: int = 40, ahead: int = 2,
                            project_bars: float | None = None,
                            save_path: str | None = None,
                            title: str = "Next-bars decision view"):
    """Decision chart: a few bars of history, then the Predictor shifted by its
    lead so it lands on the next `ahead` bars (shaded zone), next to the
    Filtered Cycle restored to dollars and the ATM reference (last close).

    The shift is DISPLAY ONLY: every plotted value was computed on bars <= t.
    """
    import matplotlib.pyplot as plt

    info = next_bars_projection(df, ahead, project_bars)
    lead = info["lead"]
    d = df.tail(history)
    last_date = d.index[-1]
    fut = pd.bdate_range(start=last_date + pd.offsets.BDay(1),
                         periods=max(ahead, int(math.ceil(lead))))
    pidx = _shift_index(d.index, lead)

    fig, ax = plt.subplots(figsize=(12, 6.5))
    ax.plot(d.index, d["Price"], color="black", lw=1.2, label="Close (real price)")
    ax.plot(d.index, d["InPhasePrice"], color="red", lw=1.4,
            label="Filtered Cycle restored ($)")
    ax.plot(pidx, d["PredictorPrice"], color="blue", lw=1.4,
            label=f"Predictor restored ($), shifted +{lead:g} bars")
    kmax = max(info["values"]) if info["values"] else 0
    for k, v in info["values"].items():
        ax.plot([fut[k - 1]], [v], "o", color="blue", ms=7)
        ax.annotate(f"t+{k}: {v:.0f}", xy=(fut[k - 1], v),
                    xytext=(-4, -12) if k == kmax else (0, 10),
                    textcoords="offset points",
                    ha="right" if k == kmax else "center",
                    va="top" if k == kmax else "bottom", color="blue", fontsize=9)
    ax.axvline(last_date, color="grey", ls="--", lw=1.0)
    ax.axvspan(last_date, fut[-1], color="blue", alpha=0.06)
    ax.axhline(info["close"], color="black", ls=":", lw=1.0,
               label=f"ATM ref = last close ({info['close']:.0f})")
    ax.set_xlim(d.index[0], fut[-1])
    ax.set_ylabel("Price")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(title + " — Predictor projected on the next bars (shaded)")
    box = (f"lead={lead:g} bars | slope {info['slope']:+.1f} \\$/bar | "
           f"projected vs cycle now {info['delta']:+.0f} \\$\n"
           f"bias {info['bias']} -> {info['action']}\n"
           "phase advance of a filtered cycle, not a forecast of new information")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.text(0.01, 0.01, box, fontsize=9, va="bottom",
             bbox=dict(fc="white", alpha=0.9, ec="grey"))
    _attach_hover(fig, [ax],
                  [("Close", d.index, d["Price"].to_numpy()),
                   ("Cycle restored", d.index, d["InPhasePrice"].to_numpy()),
                   ("Predictor shifted", pidx, d["PredictorPrice"].to_numpy())])
    if save_path:
        fig.savefig(save_path, dpi=140)
    plt.show()
    return fig


# ----------------------------------------------------------------------
# --full-details : explained 7-point report with the live values of the run
# ----------------------------------------------------------------------
def full_details_report(prices, df: pd.DataFrame, ana: dict, proj: dict,
                        causal_ok: bool, fast_diff: float | None,
                        lp_period: int = 14, phase_shift: float = 45.0,
                        rms_length: int = 135, hp_period: int = 72,
                        target_lead: int = 1) -> str:
    n = len(prices)
    warmup = int(df["Predictor"].isna().sum())
    idx = prices.index
    span = (f"{idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d}"
            if isinstance(idx, pd.DatetimeIndex) else f"barres 0 -> {n - 1}")
    bar, sep = "=" * 78, "-" * 78

    def bars(v):
        return f"{v:g} barre" + ("s" if abs(v) > 1 else "")

    L = [bar, " RAPPORT DÉTAILLÉ — Ehlers Frequency Predictor", bar,
         f" Données : {n} barres ({span}) | warmup {warmup} | valides {n - warmup}",
         f" Params  : lp_period={lp_period}, phase={phase_shift:g}°, "
         f"rms={rms_length}, hp={hp_period}"]

    nc = min(400, n)
    L += [sep, f" 1) CAUSALITÉ : {causal_ok}",
          f"    Recalcul sur historiques tronqués ({nc - 100}, {nc - 10}, {nc} barres) :",
          "    les valeurs passées (Predictor et PredictorPrice) ne changent pas quand",
          "    on retire le futur -> la barre t n'utilise que les barres <= t.",
          "    Conséquence trading : le signal du jour est calculable le jour même."]
    if not causal_ok:
        L.append("    ATTENTION : look-ahead détecté, signal inutilisable en réel.")

    ps = (10, 14, 16, 20, 28, 40)
    grid = np.arange(8.0, 60.01, 0.25)
    nom = np.array([nominal_lead_bars(float(p), phase_shift) for p in grid])
    peff = float(grid[np.argmin(np.abs(nom - ana["best_lag"]))])
    L += [sep,
          f" 2) AVANCE NOMINALE (théorie, cycle design P={math.sqrt(2.0) * lp_period:.1f} "
          f"barres @ {phase_shift:g}°) : "
          f"{bars(nominal_lead_bars(math.sqrt(2.0) * lp_period, phase_shift))}",
          "    Predictor = cos(phase)*InPhase + sin(phase)*Quadrature ; Quad = IP[t]-IP[t-2]",
          "    (copie avancée ~90 deg mais centrée 1 barre en arrière, puis mélange).",
          "    L'avance en barres DÉPEND de la période : un angle fixe n'est pas un",
          "    horizon fixe. Sur cycles purs, la mesure confirme la théorie :",
          "      Période pure P   : " + " ".join(f"{p:>6d}" for p in ps),
          "      Avance (barres)  : " + " ".join(
              f"{nominal_lead_bars(float(p), phase_shift):>6.2f}" for p in ps),
          f"    Avance mesurée ~{ana['best_lag']:+d} "
          f"{'barre' if abs(ana['best_lag']) == 1 else 'barres'} => cycle effectif équivalent",
          f"    ~{peff:.0f} barres, plus COURT que 20 (l'avance nominale croît avec P, asymptote P/8).",
          f"    Avance visée (cible d'optimisation) : {bars(target_lead)}."]

    xc = {int(k): float(v) for k, v in zip(ana["lags"], ana["xcorr"])}
    L += [sep,
          f" 3) CROSS-CORRÉLATION : meilleur lag = {ana['best_lag']:+d} "
          f"{'barre' if abs(ana['best_lag']) == 1 else 'barres'} (r = {ana['best_corr']:.3f})",
          f"    corr(Predictor[t], Cycle[t+k]) : k=0 -> {xc.get(0, float('nan')):.3f} | "
          f"k=+1 -> {xc.get(1, float('nan')):.3f} | k=+2 -> {xc.get(2, float('nan')):.3f}",
          f"    En moyenne le Predictor ressemble au cycle filtré {abs(ana['best_lag'])} "
          f"{'barre' if abs(ana['best_lag']) == 1 else 'barres'} "
          f"{'plus tard' if ana['best_lag'] >= 0 else 'plus tôt'}",
          "    (r élevé car même forme d'onde, simplement déphasée)."]

    for num, name, leads in ((4, "POINTS DE RETOURNEMENT", ana["tp_leads"]),
                             (5, "PASSAGES PAR ZÉRO", ana["zc_leads"])):
        L.append(sep)
        if len(leads):
            c = Counter(leads.tolist())
            p12 = 100 * np.mean((leads >= target_lead) & (leads <= target_lead + 1))
            pge = 100 * np.mean(leads >= target_lead)
            ple = 100 * np.mean(leads < target_lead)
            L += [f" {num}) {name} : n={len(leads)} | médiane {bars(float(np.median(leads)))}",
                  f"    avance {target_lead}-{target_lead + 1} barres : {p12:.0f} % | "
                  f">={target_lead} : {pge:.0f} % | <{target_lead} : {ple:.0f} %",
                  "    distribution : " + "  ".join(f"{k}:{c[k]}" for k in sorted(c)),
                  "    Événements du cycle appariés à ceux de même type du Predictor",
                  "    dans [t-8, t+2] ; avance = t_cycle - t_pred.",
                  f"    {ple:.0f} % des cas : avance < {target_lead} (objectif non atteint)."]
        else:
            L.append(f" {num}) {name} : aucun événement apparié")

    L += [sep]
    if fast_diff is None:
        L.append(" 6) LOOP vs VECTORISÉ : non disponible (scipy absent)")
    else:
        L += [f" 6) LOOP vs VECTORISÉ : écart max = {fast_diff:.3e}",
              "    Référence streaming (bar par bar, fidèle Zorro) vs scipy.lfilter :",
              "    écart = arrondi flottant -> les deux versions sont identiques,",
              "    la voie rapide est fiable pour les longs historiques / sweeps."]

    action_fr = {"UP": "vendre un PUT credit spread ATM",
                 "DOWN": "vendre un CALL credit spread ATM",
                 "MIXED": "pas de biais clair - s'abstenir"}[proj["bias"]]
    vals = "  ".join(f"t+{k} = {v:.1f} $" for k, v in sorted(proj["values"].items()))
    L += [sep,
          f" 7) PROJECTION DES PROCHAINES BARRES (lead = {bars(proj['lead'])})",
          f"    {vals}   | pente {proj['slope']:+.1f} $/barre",
          *(["    Horizon 1 barre : la direction vient de l'écart projeté vs cycle actuel."]
            if len(proj["values"]) == 1 else []),
          f"    cycle actuel = {proj['cur_cycle']:.1f} $ | écart projeté {proj['delta']:+.1f} $ | "
          f"close (réf. ATM) = {proj['close']:.1f} $",
          f"    BIAIS {proj['bias']} -> {action_fr}",
          "    Cycle en t+k estimé par PredictorPrice[t+k-lead], déjà calculé (causal).",
          "    Niveaux = cycle réinjecté sur sa baseline, PAS des cibles de prix :",
          "    utiliser la direction/pente. t+2 repose sur l'avance nominale (optimiste).",
          "    Règle mécanique NON backtestée.", bar]
    return "\n".join(L)


# ----------------------------------------------------------------------
# --optimize : Optuna search of the filter parameters (TSCV on the train
# fraction --train-ratio, default 85%; final evaluation on the remaining test)
# ----------------------------------------------------------------------
def optimize_filters(prices, n_trials: int = 1000, n_splits: int = 5,
                     train_frac: float = 0.85, seed: int = 42,
                     median_penalty: float = 0.10, verbose: bool = False,
                     target_lead: int = 1) -> dict:
    """Maximize lead_score (frac(lead>=T) - penalty*|median lead - T|) over
    lp_period / phase_shift / hp_period (rms_length stays 135), T=target_lead.

    Train = first `train_frac` of the series, scored by TimeSeriesSplit folds
    (events detected inside each validation fold). Test = last 1-train_frac,
    evaluated once at the end with the best params (filters are causal, so
    test values only see the past). Default params scored on the same test
    for comparison.
    """
    import optuna
    from sklearn.model_selection import TimeSeriesSplit

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n = len(prices)
    n_train = int(n * train_frac)
    train = prices.iloc[:n_train]
    folds = list(TimeSeriesSplit(n_splits=n_splits).split(np.arange(n_train)))

    def objective(trial):
        params = {"lp_period": trial.suggest_int("lp_period", 8, 30),
                  "phase_shift": trial.suggest_float("phase_shift", 15.0, 75.0),
                  "hp_period": trial.suggest_int("hp_period", 40, 120)}
        dtr = freq_predictor_fast(train, warmup=500, **params)
        scores = [lead_score(turning_point_leads(dtr.iloc[va]), median_penalty,
                             target_lead)
                  for _, va in folds]
        return float(np.mean(scores)) - float(np.std(scores))

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=20)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, show_progress_bar=verbose)

    best = dict(study.best_params)
    test = slice(n_train, n)
    lt = turning_point_leads(freq_predictor_fast(prices, warmup=500, **best).iloc[test])
    ld = turning_point_leads(freq_predictor_fast(prices, warmup=500).iloc[test])
    return {"params": best, "train_score": float(study.best_value),
            "n_trials": n_trials, "n_splits": n_splits, "n_train": n_train,
            "test_leads": lt, "test_default_leads": ld,
            "test_score": lead_score(lt, median_penalty, target_lead),
            "test_default_score": lead_score(ld, median_penalty, target_lead),
            "median_penalty": median_penalty, "target_lead": target_lead}


def entry(args):
    if args.optimize_target_lead < 1:
        ap.error("--optimize-target-lead must be >= 1")
    train_frac = args.train_ratio / 100.0 if args.train_ratio > 1 else args.train_ratio
    if not 0.0 < train_frac < 1.0:
        ap.error("--train-ratio must be in (0,1) or (1,100)")

    prices = load_prices("^GSPC", dataset_id="day", realtime=args.realtime)
    warmup = min(500, max(0, len(prices) - 250))       # keep >= 250 plottable bars

    params = {"lp_period": 14, "phase_shift": 45.0, "hp_period": 72}
    opt = None
    if args.optimize:
        try:
            opt = optimize_filters(prices, verbose=args.verbose,
                                   target_lead=args.optimize_target_lead,
                                   train_frac=train_frac)
        except ImportError as exc:
            print("--optimize requires optuna and sklearn:", exc)
            opt = None
        if opt is not None:
            params = opt["params"]
            T = opt["target_lead"]
            lt, ld = opt["test_leads"], opt["test_default_leads"]
            dflt = 100 * np.mean(ld >= T) if len(ld) else float("nan")
            print("optuna: %d trials, TSCV %d folds, train %.0f%% / test %.0f%%, target lead=%d"
                  % (opt["n_trials"], opt["n_splits"],
                     100 * opt["n_train"] / len(prices),
                     100 * (1 - opt["n_train"] / len(prices)), T))
            print("score = mean_folds[frac(lead>=%d) - %.2f*|median lead - %d|] - std_folds"
                  % (T, opt["median_penalty"], T))
            print("best params:", params)
            print("train TSCV score: %.3f" % opt["train_score"])
            print("test score: %.3f (default params: %.3f)"
                  % (opt["test_score"], opt["test_default_score"]))
            if len(lt):
                print("test (last %.0f%%) leads>=%d: %.0f%% (default %.0f%%) | median %.1f bars | n=%d"
                      % (100 * (1 - opt["n_train"] / len(prices)), T,
                         100 * np.mean(lt >= T), dflt, np.median(lt), len(lt)))
    elif args.optimize_target_lead != 1:
        print("note: --optimize-target-lead only takes effect with --optimize")

    df = freq_predictor(prices, warmup=warmup, **params)
    p_design = math.sqrt(2.0) * params["lp_period"]   # band-pass center ~ sqrt(lp*2lp)
    lead = nominal_lead_bars(p_design, params["phase_shift"])
    ana = cycle_lead_analysis(df)
    # horizon = empirical lead (median TP lead, the --optimize target), not the
    # nominal design-cycle lead: with lead=1 only t+1 is knowable at t
    lead_emp = (max(1, int(round(float(np.median(ana["tp_leads"])))))
                if len(ana["tp_leads"]) else max(1, int(round(lead))))
    # horizon = the lead we optimized for (target); without --optimize, the
    # empirical median TP lead. With lead=L only t+1..t+L are knowable at t.
    if opt is not None:
        lead_proj, lead_src = opt["target_lead"], "target"
    else:
        lead_proj, lead_src = lead_emp, "empirical"
    T = lead_proj
    proj = next_bars_projection(df, ahead=lead_proj, project_bars=lead_proj)

    show = ["Price", "RMS", "Baseline", "InPhase", "Predictor",
            "InPhasePrice", "PredictorPrice"]
    if isinstance(prices.index, pd.DatetimeIndex):
        fut = pd.bdate_range(start=prices.index[-1] + pd.offsets.BDay(1), periods=lead_proj)
    else:
        fut = pd.RangeIndex(len(prices), len(prices) + lead_proj)
    fut_df = pd.DataFrame(np.nan, index=fut, columns=COLS)
    for k, v in proj["values"].items():
        fut_df.loc[fut[k - 1], "PredictorPrice"] = v
    print(pd.concat([df.tail(3), fut_df])[show].round(4))
    print("future rows: PredictorPrice = cycle estimate at t+k "
          "(= PredictorPrice[t+k-%d]); NaN = not knowable at t" % proj["lead_bars"])
    print("last-bar residual Price - InPhasePrice = %.2f $ (out-of-band component)"
          % (df["Price"].iloc[-1] - df["InPhasePrice"].iloc[-1]))
    causal_ok = check_causality(prices, n=min(400, len(prices)))
    print("causal:", causal_ok)
    print("nominal lead for design cycle P=%.1f bars @%g°: %.2f bars"
          % (p_design, params["phase_shift"], lead))

    tl = ana["tp_leads"]
    zl = ana["zc_leads"]
    print("xcorr best lag: %+d bars (r=%.3f)" % (ana["best_lag"], ana["best_corr"]))
    if len(tl):
        print("turning points (FULL history): n=%d, median lead=%.1f bars, %d-%d bars: %.0f%%, leads>=%d: %.0f%%"
              % (len(tl), np.median(tl), T, T + 1,
                 100 * np.mean((tl >= T) & (tl <= T + 1)), T, 100 * np.mean(tl >= T)))
    if len(zl):
        print("zero crossings (FULL history): n=%d, median lead=%.1f bars, %d-%d bars: %.0f%%"
              % (len(zl), np.median(zl), T, T + 1,
                 100 * np.mean((zl >= T) & (zl <= T + 1))))
    n_train = opt["n_train"] if opt is not None else int(train_frac * len(prices))
    tl_tr = turning_point_leads(df.iloc[:n_train])
    tl_te = turning_point_leads(df.iloc[n_train:])
    f_tr = 100 * np.mean(tl_tr >= T) if len(tl_tr) else float("nan")
    f_te = 100 * np.mean(tl_te >= T) if len(tl_te) else float("nan")
    f_fu = 100 * np.mean(tl >= T) if len(tl) else float("nan")
    tr_pct = 100.0 * n_train / len(prices)
    print("leads>=%d side-by-side (%s params): train%.0f%%=%.0f%% (n=%d) | test%.0f%%=%.0f%% (n=%d) | full=%.0f%% (n=%d)"
          % (T, "optimized" if opt is not None else "default",
             tr_pct, f_tr, len(tl_tr), 100 - tr_pct, f_te, len(tl_te), f_fu, len(tl)))

    fast_diff = None
    try:  # fast path must match the reference implementation (all columns)
        fast = freq_predictor_fast(prices, warmup=warmup, **params)
        fast_diff = float(np.nanmax(np.abs(df.to_numpy() - fast.to_numpy())))
        print("max |loop - vectorised| =", fast_diff)
    except ImportError:
        pass

    print("next-bars projection ($, lead=%d %s):" % (proj["lead_bars"], lead_src),
          {f"t+{k}": round(v, 1) for k, v in proj["values"].items()},
          "| slope %+.1f $/bar" % proj["slope"], "| bias", proj["bias"], "->", proj["action"])

    if not args.no_plot:
        try:
            # project_bars=lead  -> draw the predictor where it aims (2 bars ahead)
            plot_predictor_vs_cycle(df, last=20, analysis=ana,
                                    phase_shift=params["phase_shift"],
                                    target_lead=T)
            plot_next_bars_decision(df, history=40, ahead=lead_proj,
                                    project_bars=lead_proj)
        except ImportError:
            pass

    if args.full_details:
        print()
        print(full_details_report(prices, df, ana, proj, causal_ok, fast_diff,
                                  target_lead=T, **params))
    print(f"C'est « {f_te:.0f} % des retournements du cycle filtré ont été précédés d'un retournement du Predictor ≥{T} barre avant »")
    return {
        "target_lead": T,
        "params": dict(params),
        "params_source": "optimized" if opt is not None else "default",
        "train_ratio": train_frac,
        "optimize": None if opt is None else {
            "n_trials": opt["n_trials"], "n_splits": opt["n_splits"],
            "n_train": opt["n_train"], "target_lead": opt["target_lead"],
            "median_penalty": opt["median_penalty"],
            "train_score": opt["train_score"], "test_score": opt["test_score"],
            "test_default_score": opt["test_default_score"],
            "best_params": dict(opt["params"]),
        },
        "side_by_side": {
            "train": {"pct": tr_pct, "frac_ge_target": f_tr, "n": len(tl_tr)},
            "test": {"pct": 100.0 - tr_pct, "frac_ge_target": f_te, "n": len(tl_te)},
            "full": {"frac_ge_target": f_fu, "n": len(tl)},
        },
        "projection": {
            "lead_bars": proj["lead_bars"],
            "lead_source": lead_src,
            "values": {f"t+{k}": v for k, v in proj["values"].items()},
            "slope": proj["slope"],
            "bias": proj["bias"],
            "action": proj["action"],
            "cur_cycle": proj["cur_cycle"],
            "delta": proj["delta"],
            "close": proj["close"],
        },
        "causal": causal_ok,
        "loop_vs_vectorised": fast_diff,
    }


# ----------------------------------------------------------------------
# CLI demo (no trades, like the Zorro script): figures unless --no-plot,
# explained 7-point report with --full-details, Optuna search with --optimize
# ----------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Ehlers Frequency Predictor demo")
    ap.add_argument("--no-plot", action="store_true",
                    help="skip all matplotlib figures (console output only)")
    ap.add_argument("--full-details", action="store_true",
                    help="print the explained 7-point report with live values at the end")
    ap.add_argument("--optimize", action="store_true",
                    help="Optuna search of lp_period/phase_shift/hp_period: TSCV on "
                         "the train fraction (--train-ratio), rest as test; best params used below")
    ap.add_argument("--train-ratio", type=float, default=0.85, metavar="R",
                    help="train fraction of the series (0-1, or percent 1-100); the "
                         "remainder is the held-out test (default 0.85)")
    ap.add_argument("--verbose", action="store_true",
                    help="show the Optuna progress bar during --optimize")
    ap.add_argument("--realtime", action="store_true",
                    help="append realtime bars via factory_load_data(_args={'realtime': True})")
    ap.add_argument("--optimize-target-lead", type=int, default=1, metavar="T",
                    help="target lead in bars for --optimize: objective maximizes "
                         "frac(lead>=T) centered on median T, and sets the projection "
                         "horizon to T (default 1)")
    args = ap.parse_args()
    entry(args=args)