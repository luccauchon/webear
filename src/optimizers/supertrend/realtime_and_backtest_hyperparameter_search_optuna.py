#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SuperTrend Credit-Spread engine -- v3
(unified backtest / realtime / parity / plot / staty + min-trend constrained optimization)
=========================================================================================

Nouveauté v3 : méthode d'optimisation "min-trend" (--rolling-function min-trend)
  - --min-trend-bars N : longueur minimale d'une tendance (en barres, bull ou bear).
    Filtre de confirmation CAUSAL : un flip SuperTrend n'est accepté qu'après N barres
    consécutives dans la nouvelle direction => toute tendance acceptée dure >= N barres
    (élimine les tendances parasites de 2 jours, aux entrées ET aux sorties).
  - Contrainte statistique dure pendant l'optimisation sur les tendances BRUTES :
    médiane >= N barres ET fraction de tendances courtes <= --max-short-trend-frac.
  - min_trend_bars = 0 (défaut) => comportement STRICTEMENT identique à la v2
    (les anciens modèles JSON restent compatibles).

Nouveauté v3.1 : méthode d'optimisation "trend-respect" (--rolling-function trend-respect)
  - Un WIN n'est plus un trade gagnant mais une TENDANCE dont la ligne SuperTrend est
    "respectée" sur >= --trend-respect-frac (défaut 0.90 = 90%) de sa durée (en barres) :
      * bull (ligne VERTE = support, tracée SOUS les prix)  : barre respectée si Low  >= ligne ;
      * bear (ligne ROUGE = résistance, tracée AU-DESSUS des prix) : barre respectée si High <= ligne.
    Le jugement porte sur la BARRE ENTIÈRE (High/Low) : le Close est toujours du bon côté
    par construction du SuperTrend, sinon le critère serait trivialement 100%.
  - Score = taux de tendances gagnantes sur les folds TSCV (+ 0.10 * respect moyen,
    - pénalité de variance). Seuls st_period / st_multiplier sont optimisés ; les autres
    paramètres gardent leurs défauts (le modèle JSON reste compatible avec tous les modes).
  - --min-trend-bars est OPTIONNEL ici : si >= 2, les tendances évaluées sont les CONFIRMÉES
    (filtre causal partagé backtest/realtime/plot => chaque tendance évaluée dure >= N barres) ;
    si 0/1, les tendances BRUTES sont évaluées.
  - --min-trends-per-fold : nb minimal de tendances complètes par fold (défaut 5).
"""
try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
import argparse
import numpy as np
import pandas as pd
import json
import os
import types
import math
from math import log, sqrt, exp, erf
from fetchers.data_factory import factory_load_data
import plotly.graph_objects as go
from datetime import datetime
import sys

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except Exception:
    optuna = None

try:
    from sklearn.model_selection import TimeSeriesSplit
except ImportError:
    raise ImportError("scikit-learn is required for TSCV. Run: pip install scikit-learn")

# Nombre minimum de tendances brutes complètes pour que la contrainte min-trend soit jugeable.
MIN_TRENDS_FOR_CONSTRAINT = 5


# ----------------------------------------------------------------------------
# Timeframe Detection & Utilities
# ----------------------------------------------------------------------------
def detect_timeframe(df: pd.DataFrame) -> tuple:
    """
    Détecte le timeframe des chandelles et retourne (name, bars_per_year, seconds_per_bar)
    """
    if len(df) < 2:
        return "day", 252.0, 86400.0

    time_diffs = df.index.to_series().diff().dropna()
    median_diff = time_diffs.median()
    seconds = median_diff.total_seconds()

    if seconds <= 300:
        bars_per_year = 252.0 * 6.5 * 12
        return "5minute", bars_per_year, seconds
    elif seconds <= 900:
        bars_per_year = 252.0 * 6.5 * 4
        return "15minute", bars_per_year, seconds
    elif seconds <= 1800:
        bars_per_year = 252.0 * 6.5 * 2
        return "30minute", bars_per_year, seconds
    elif seconds <= 3600:
        bars_per_year = 252.0 * 6.5
        return "hour", bars_per_year, seconds
    elif seconds <= 86400:
        bars_per_year = 252.0
        return "day", bars_per_year, seconds
    elif seconds <= 604800:
        bars_per_year = 52.0
        return "week", bars_per_year, seconds
    elif seconds <= 2592000:
        bars_per_year = 12.0
        return "month", bars_per_year, seconds
    else:
        bars_per_year = 1.0
        return "year", bars_per_year, seconds


def prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()
    required = ["Open", "High", "Low", "Close"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.dropna(subset=required)
    return df


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def bs_price(spot: float, strike: float, t_years: float, r: float, q: float, sigma: float, option_type: str) -> float:
    if spot is None or strike is None: return 0.0
    if spot <= 0.0 or strike <= 0.0: return 0.0
    t_years = max(0.0, float(t_years))
    sigma = max(0.0, float(sigma))
    option_type = option_type.lower()
    if t_years <= 1e-12 or sigma <= 1e-12:
        if option_type == "call": return max(0.0, spot - strike)
        return max(0.0, strike - spot)
    sqrt_t = sqrt(t_years)
    d1 = (log(spot / strike) + (r - q + 0.5 * sigma * sigma) * t_years) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_r = exp(-r * t_years)
    disc_q = exp(-q * t_years)
    if option_type == "call":
        return spot * disc_q * norm_cdf(d1) - strike * disc_r * norm_cdf(d2)
    return strike * disc_r * norm_cdf(-d2) - spot * disc_q * norm_cdf(-d1)


def round_strike(x: float, step: float) -> float:
    if x <= step: return float(step)
    return float(round(x / step) * step)


def realized_vol(close: pd.Series, window: int = 30, bars_per_year: float = 252.0) -> pd.Series:
    """
    Calcule la volatilité réalisée annualisée selon le timeframe des chandelles.
    """
    window = int(max(5, window))
    ret = np.log(close / close.shift(1))
    vol = ret.rolling(window, min_periods=max(5, window // 2)).std() * sqrt(bars_per_year)
    vol = vol.ffill().fillna(0.20)
    return vol.clip(0.08, 0.90)


def wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    period = int(max(2, period))
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    zero_loss = avg_loss.abs() < 1e-12
    zero_gain = avg_gain.abs() < 1e-12
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    rsi = rsi.mask(zero_loss, 100.0).mask(zero_loss & zero_gain, 50.0).fillna(50.0)
    return rsi


# ----------------------------------------------------------------------------
# SuperTrend
# ----------------------------------------------------------------------------
def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    df = df.copy()
    n = len(df)
    period = int(max(1, period))
    multiplier = float(multiplier)
    if n == 0: return df
    if n <= period:
        df["ATR"] = np.nan
        df["Upper Band"] = np.nan
        df["Lower Band"] = np.nan
        df["SuperTrend"] = np.nan
        df["Direction"] = 0
        return df
    prev_close = df["Close"].shift(1)
    tr = pd.concat([(df["High"] - df["Low"]), (df["High"] - prev_close).abs(), (df["Low"] - prev_close).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    hl2 = (df["High"] + df["Low"]) / 2.0
    mid = hl2.to_numpy()
    basic_ub = (hl2 + multiplier * atr).to_numpy()
    basic_lb = (hl2 - multiplier * atr).to_numpy()
    close = df["Close"].to_numpy()
    final_ub = np.full(n, np.nan)
    final_lb = np.full(n, np.nan)
    st = np.full(n, np.nan)
    direction = np.zeros(n, dtype=int)
    start = period - 1
    final_ub[start] = basic_ub[start]
    final_lb[start] = basic_lb[start]
    st[start] = final_lb[start] if close[start] >= mid[start] else final_ub[start]
    direction[start] = 1 if close[start] >= st[start] else -1
    for i in range(start + 1, n):
        if basic_ub[i] < final_ub[i - 1] or close[i - 1] > final_ub[i - 1]:
            final_ub[i] = basic_ub[i]
        else:
            final_ub[i] = final_ub[i - 1]
        if basic_lb[i] > final_lb[i - 1] or close[i - 1] < final_lb[i - 1]:
            final_lb[i] = basic_lb[i]
        else:
            final_lb[i] = final_lb[i - 1]
        if st[i - 1] == final_ub[i - 1]:
            st[i] = final_ub[i] if close[i] < final_ub[i] else final_lb[i]
        else:
            st[i] = final_lb[i] if close[i] > final_lb[i] else final_ub[i]
        direction[i] = 1 if close[i] >= st[i] else -1
    df["ATR"] = atr
    df["Upper Band"] = final_ub
    df["Lower Band"] = final_lb
    df["SuperTrend"] = st
    df["Direction"] = direction
    return df.copy()


# ----------------------------------------------------------------------------
# NEW v3 : confirmation causale des tendances + statistiques de longueur
# ----------------------------------------------------------------------------
def confirm_trend_direction(direction: np.ndarray, min_trend_bars: int) -> dict:
    """
    Machine à états STRICTEMENT CAUSALE (aucun lookahead) :
      - un flip brut n'est ACCEPTÉ qu'après `min_trend_bars` barres consécutives
        dans la nouvelle direction (confirmation au close de la N-ième barre) ;
      - les flips parasites (run brut < N barres) sont ignorés : la tendance
        acceptée continue.

    GARANTIE : deux acceptations consécutives nécessitent deux runs bruts
    disjoints de N barres => toute tendance acceptée complète dure >= N barres.

    min_trend_bars <= 1 => direction confirmée == direction brute (mode v2).

    Retourne des arrays alignés sur l'index d'entrée :
      direction : direction acceptée (0 tant qu'aucune tendance confirmée)
      age       : barres écoulées depuis le début du run brut qui a déclenché
                  la confirmation (= N à la barre de confirmation, croît ensuite)
      candidate : direction brute en cours de confirmation (0 si aucune)
      count     : nb de barres consécutives du candidat (compteur vers N)
    """
    direction = np.asarray(direction, dtype=int)
    n = len(direction)
    out_dir = np.zeros(n, dtype=int)
    out_age = np.zeros(n, dtype=int)
    out_cand = np.zeros(n, dtype=int)
    out_cnt = np.zeros(n, dtype=int)
    min_bars = max(1, int(min_trend_bars))
    cur = 0; cand = 0; cnt = 0; age = 0
    for i in range(n):
        d = int(direction[i])
        if d == 0:
            cand = 0; cnt = 0
        elif d == cur:
            cand = 0; cnt = 0
            age += 1
        else:
            if d == cand:
                cnt += 1
            else:
                cand = d; cnt = 1
            if cnt >= min_bars:
                cur = d; age = cnt; cand = 0; cnt = 0
            else:
                age += 1
        out_dir[i] = cur
        out_age[i] = age if cur != 0 else 0
        out_cand[i] = cand
        out_cnt[i] = cnt
    return {"direction": out_dir, "age": out_age, "candidate": out_cand, "count": out_cnt}


def completed_trend_runs(direction: np.ndarray) -> list:
    """
    NEW v3.1 : runs (start_idx, end_idx) des tendances COMPLÈTES : runs de direction
    constante non-nulle, en excluant le premier run (censuré à gauche : la tendance a
    pu commencer avant les données) et le dernier (censuré à droite : encore en cours).
    """
    d = np.asarray(direction, dtype=int)
    if len(d) == 0 or not (d != 0).any():
        return []
    idx = np.flatnonzero(np.diff(d) != 0) + 1
    starts = np.concatenate(([0], idx))
    ends = np.concatenate((idx - 1, [len(d) - 1]))
    runs = [(int(s), int(e)) for s, e in zip(starts, ends) if d[s] != 0]
    return runs[1:-1] if len(runs) > 2 else []


def completed_trend_lengths(direction: np.ndarray) -> list:
    """
    Longueurs (en barres) des tendances COMPLÈTES : runs de direction constante
    non-nulle, en excluant le premier run (censuré à gauche : la tendance a pu
    commencer avant les données) et le dernier (censuré à droite : encore en cours).
    """
    return [e - s + 1 for s, e in completed_trend_runs(direction)]


def compute_trend_stats(direction: np.ndarray, min_trend_bars: int) -> dict:
    """Statistiques de longueur des tendances complètes vs seuil min_trend_bars."""
    lengths = completed_trend_lengths(direction)
    n = len(lengths)
    if n == 0:
        return {"n_trends": 0, "min_len": 0, "p25_len": 0.0, "median_len": 0.0,
                "mean_len": 0.0, "max_len": 0, "n_short": 0, "short_frac": 0.0}
    arr = np.asarray(lengths, dtype=float)
    thr = max(1, int(min_trend_bars))
    n_short = int((arr < thr).sum())
    return {"n_trends": n, "min_len": int(arr.min()), "p25_len": float(np.percentile(arr, 25)),
            "median_len": float(np.median(arr)), "mean_len": float(arr.mean()),
            "max_len": int(arr.max()), "n_short": n_short, "short_frac": n_short / n}


def trend_constraint_ok(stats: dict, min_trend_bars: int, max_short_frac: float) -> tuple:
    """
    Contrainte DURE de la méthode min-trend (sur les tendances BRUTES complètes) :
      1) au moins MIN_TRENDS_FOR_CONSTRAINT tendances complètes (jugeable) ;
      2) médiane des longueurs >= min_trend_bars ;
      3) fraction de tendances < min_trend_bars <= max_short_frac.
    Retourne (ok, raison_du_rejet).
    """
    if stats["n_trends"] < MIN_TRENDS_FOR_CONSTRAINT:
        return False, f"only {stats['n_trends']} completed trends (< {MIN_TRENDS_FOR_CONSTRAINT})"
    if stats["median_len"] < float(min_trend_bars):
        return False, f"median trend {stats['median_len']:.1f} < {min_trend_bars} bars"
    if stats["short_frac"] > float(max_short_frac):
        return False, f"short-trend fraction {stats['short_frac']:.2%} > {max_short_frac:.2%}"
    return True, "ok"


def print_trend_stats(title: str, direction: np.ndarray, min_trend_bars: int, max_short_frac: float = None) -> dict:
    """Affiche un tableau compact des longueurs de tendances + verdict si demandé."""
    stats = compute_trend_stats(direction, min_trend_bars)
    print("\n" + "=" * 80)
    print(f"📏 {title}")
    print("=" * 80)
    if stats["n_trends"] == 0:
        print("  Aucune tendance complète mesurable.")
        return stats
    print(f"  completed trends : {stats['n_trends']}")
    print(f"  length (bars)    : min={stats['min_len']}  p25={stats['p25_len']:.1f}  "
          f"median={stats['median_len']:.1f}  mean={stats['mean_len']:.2f}  max={stats['max_len']}")
    if int(min_trend_bars) > 1:
        print(f"  short (< {int(min_trend_bars)} bars) : {stats['n_short']} / {stats['n_trends']} ({stats['short_frac']:.2%})")
        if max_short_frac is not None:
            ok, reason = trend_constraint_ok(stats, min_trend_bars, max_short_frac)
            print(f"  contrainte min-trend : {'✅ PASS' if ok else '❌ REJECT — ' + reason}")
    return stats


# ----------------------------------------------------------------------------
# NEW v3.1 : "trend-respect" — la ligne ST est-elle respectée par >= 90% des barres ?
# ----------------------------------------------------------------------------
def trend_respect_records(high: np.ndarray, low: np.ndarray, st_line: np.ndarray,
                          direction: np.ndarray, min_trend_bars: int = 0) -> list:
    """
    Pour chaque tendance COMPLÈTE (runs complets de `direction`, premiers/derniers
    runs censurés exclus), mesure la fraction de barres qui RESPECTENT la ligne ST :
      - bull (direction = +1, ligne VERTE = support SOUS les prix) :
        barre respectée si Low >= ligne (toute la barre reste au-dessus du support) ;
      - bear (direction = -1, ligne ROUGE = résistance AU-DESSUS des prix) :
        barre respectée si High <= ligne (toute la barre reste sous la résistance).

    NB : le Close est toujours du bon côté par construction du SuperTrend
    (direction[i] = +1 ssi close[i] >= st[i]) => juger sur le Close donnerait
    trivialement 100%. Le critère porte donc sur la BARRE ENTIÈRE (High/Low).

    `direction` peut être la direction BRUTE ou CONFIRMÉE (min_trend_bars >= 2).
    En mode confirmé, les barres de fin de tendance où la ligne brute a déjà flippé
    mais pas encore confirmé comptent comme violations (visibles sur le graphique :
    la ligne verte passe au-dessus du prix, ou la rouge en dessous).

    min_trend_bars >= 2 : les tendances plus courtes que ce seuil sont ignorées
    (en mode confirmé, la garantie >= N barres est déjà assurée par construction).
    """
    high = np.asarray(high, dtype=float)
    low = np.asarray(low, dtype=float)
    st_line = np.asarray(st_line, dtype=float)
    d = np.asarray(direction, dtype=int)
    thr = max(1, int(min_trend_bars or 0))
    records = []
    for s, e in completed_trend_runs(d):
        length = e - s + 1
        if length < thr:
            continue
        side = int(d[s])
        line = st_line[s:e + 1]
        if side == 1:
            ok = (low[s:e + 1] >= line)
        else:
            ok = (high[s:e + 1] <= line)
        ok = ok & np.isfinite(line)
        n_ok = int(ok.sum())
        records.append({"start": s, "end": e, "length": length, "side": side,
                        "respected_bars": n_ok, "respect_frac": n_ok / length})
    return records


def summarize_trend_respect(records: list, respect_frac: float) -> dict:
    """
    Agrège les records de respect : une tendance est un WIN si respect_frac >= seuil
    (défaut 0.90). win_rate = fraction de tendances gagnantes (le nouvel objectif).
    """
    thr = float(respect_frac)
    n = len(records)
    if n == 0:
        return {"n_trends": 0, "n_wins": 0, "win_rate": 0.0, "mean_respect": 0.0,
                "median_respect": 0.0, "min_respect": 0.0, "mean_len": 0.0,
                "median_len": 0.0, "n_bull": 0, "n_bear": 0, "bull_win_rate": 0.0,
                "bear_win_rate": 0.0, "respect_threshold": thr}
    fr = np.asarray([r["respect_frac"] for r in records], dtype=float)
    ln = np.asarray([r["length"] for r in records], dtype=float)
    wins = fr >= (thr - 1e-12)
    is_bull = np.asarray([r["side"] == 1 for r in records], dtype=bool)
    n_bull = int(is_bull.sum())
    n_bear = n - n_bull
    return {
        "n_trends": n, "n_wins": int(wins.sum()), "win_rate": float(wins.mean()),
        "mean_respect": float(fr.mean()), "median_respect": float(np.median(fr)),
        "min_respect": float(fr.min()), "mean_len": float(ln.mean()),
        "median_len": float(np.median(ln)), "n_bull": n_bull, "n_bear": n_bear,
        "bull_win_rate": float(wins[is_bull].mean()) if n_bull > 0 else 0.0,
        "bear_win_rate": float(wins[~is_bull].mean()) if n_bear > 0 else 0.0,
        "respect_threshold": thr,
    }


def trend_respect_frame_stats(df: pd.DataFrame, params: dict, respect_frac: float,
                              end_range: tuple = None) -> dict:
    """
    Statistiques de respect de la ligne ST sur les tendances COMPLÈTES de df.
      - min_trend_bars >= 2 => tendances CONFIRMÉES (filtre causal, comme backtest/plot) ;
        sinon tendances BRUTES.
      - end_range = (lo, hi) => ne garde que les tendances se TERMINANT dans [lo, hi]
        (utilisé par les folds TSCV : seules les tendances nouvellement complétées
        dans la fenêtre de validation sont comptées — 100% causal, aucun lookahead).
    """
    p = {**default_params(), **(params or {})}
    mtb = int(p.get("min_trend_bars", 0) or 0)
    st_df = supertrend(df, period=int(p["st_period"]), multiplier=float(p["st_multiplier"]))
    direction = st_df["Direction"].to_numpy()
    if mtb > 1:
        direction = confirm_trend_direction(direction, mtb)["direction"]
    records = trend_respect_records(
        high=st_df["High"].to_numpy(dtype=float),
        low=st_df["Low"].to_numpy(dtype=float),
        st_line=st_df["SuperTrend"].to_numpy(dtype=float),
        direction=direction, min_trend_bars=mtb)
    if end_range is not None:
        lo, hi = int(end_range[0]), int(end_range[1])
        records = [r for r in records if lo <= r["end"] <= hi]
    return summarize_trend_respect(records, respect_frac)


def print_trend_respect_stats(title: str, stats: dict) -> dict:
    """Affiche un tableau compact du respect de la ligne ST (nouvel objectif)."""
    print("\n" + "=" * 80)
    print(f"📐 {title}")
    print("=" * 80)
    if stats["n_trends"] == 0:
        print("  Aucune tendance complète mesurable.")
        return stats
    thr = stats["respect_threshold"]
    print(f"  completed trends : {stats['n_trends']}  (bull {stats['n_bull']} / bear {stats['n_bear']})")
    print(f"  WINS (respect >= {thr:.0%} des barres) : {stats['n_wins']} / {stats['n_trends']}  ->  win rate {stats['win_rate']:.2%}")
    print(f"  respect fraction : mean={stats['mean_respect']:.2%}  median={stats['median_respect']:.2%}  min={stats['min_respect']:.2%}")
    print(f"  trend length     : mean={stats['mean_len']:.1f}  median={stats['median_len']:.1f} bars")
    print(f"  win rate bull    : {stats['bull_win_rate']:.2%}   |   win rate bear : {stats['bear_win_rate']:.2%}")
    return stats


# ----------------------------------------------------------------------------
# Parameter configuration (Rationalized for Generalizability)
# ----------------------------------------------------------------------------
def default_params() -> dict:
    return {
        "st_period": 12, "st_multiplier": 2.0, "dte": 14, "exit_fraction": 0.50,
        "spread_width": 10, "strike_offset_atr": 0.0, "otm_buffer_atr": 0.20,
        "min_credit_ratio": 0.10, "iv_lookback": 30, "iv_scaler": 1.0,
        "use_ema_filter": False, "ema_period": 100, "use_rsi_filter": False,
        "rsi_period": 14, "bull_rsi_min": 35.0, "bull_rsi_max": 70.0,
        "bear_rsi_min": 30.0, "bear_rsi_max": 65.0, "use_vol_filter": False,
        "vol_rank_min": 0.20, "vol_rank_max": 0.80,
        # v3 : contrainte UTILISATEUR (non optimisée par Optuna). 0/1 = désactivé.
        "min_trend_bars": 0,
    }


def suggest_params(trial: "optuna.Trial", _args) -> dict:
    st_period = trial.suggest_int("st_period", 8, 25)
    st_multiplier = trial.suggest_float("st_multiplier", _args.st_multiplier[0], _args.st_multiplier[1])
    dte = trial.suggest_int("dte", _args.dte[0], _args.dte[1])
    exit_fraction = trial.suggest_float("exit_fraction", 0.40, 0.99)
    spread_width = trial.suggest_categorical("spread_width", [5, 10, 20, 30, 40, 50])
    strike_offset_atr = trial.suggest_float("strike_offset_atr", -0.25, 0.50)
    otm_buffer_atr = trial.suggest_float("otm_buffer_atr", 0.10, 0.60)
    min_credit_ratio = trial.suggest_float("min_credit_ratio", 0.05, 0.40)
    iv_lookback = trial.suggest_int("iv_lookback", 20, 60)
    iv_scaler = trial.suggest_float("iv_scaler", 0.90, 1.30)

    use_ema_filter = trial.suggest_categorical("use_ema_filter", [True, False])
    ema_period = trial.suggest_int("ema_period", 50, 200)

    use_rsi_filter = trial.suggest_categorical("use_rsi_filter", [True, False])
    rsi_period = trial.suggest_int("rsi_period", 10, 21)
    bull_rsi_min = trial.suggest_float("bull_rsi_min", 30.0, 50.0)
    bull_rsi_max = trial.suggest_float("bull_rsi_max", bull_rsi_min + 10.0, 80.0)
    bear_rsi_min = trial.suggest_float("bear_rsi_min", 20.0, 40.0)
    bear_rsi_max = trial.suggest_float("bear_rsi_max", bear_rsi_min + 10.0, 70.0)

    use_vol_filter = trial.suggest_categorical("use_vol_filter", [True, False])
    vol_rank_min = trial.suggest_float("vol_rank_min", 0.10, 0.50)
    vol_rank_max = trial.suggest_float("vol_rank_max", vol_rank_min + 0.20, 0.90)

    return {
        "st_period": st_period, "st_multiplier": st_multiplier, "dte": dte,
        "exit_fraction": exit_fraction, "spread_width": spread_width,
        "strike_offset_atr": strike_offset_atr, "otm_buffer_atr": otm_buffer_atr,
        "min_credit_ratio": min_credit_ratio, "iv_lookback": iv_lookback,
        "iv_scaler": iv_scaler, "use_ema_filter": use_ema_filter,
        "ema_period": ema_period, "use_rsi_filter": use_rsi_filter,
        "rsi_period": rsi_period, "bull_rsi_min": bull_rsi_min,
        "bull_rsi_max": bull_rsi_max, "bear_rsi_min": bear_rsi_min,
        "bear_rsi_max": bear_rsi_max, "use_vol_filter": use_vol_filter,
        "vol_rank_min": vol_rank_min, "vol_rank_max": vol_rank_max,
        # min_trend_bars n'est PAS suggéré : c'est une contrainte fixée par l'utilisateur.
    }


# ----------------------------------------------------------------------------
# Backtest feature construction & engine
# ----------------------------------------------------------------------------
def build_backtest_frame(df: pd.DataFrame, params: dict, bars_per_year: float = 252.0) -> pd.DataFrame:
    p = {**default_params(), **(params or {})}
    out = supertrend(df, period=int(p["st_period"]), multiplier=float(p["st_multiplier"]))
    close = out["Close"]
    out["iv"] = realized_vol(close, int(p["iv_lookback"]), bars_per_year) * float(p["iv_scaler"])
    out["rsi"] = wilder_rsi(close, int(p["rsi_period"]))
    out["ema"] = close.ewm(span=int(p["ema_period"]), adjust=False).mean()
    atr_pct = out["ATR"] / close.replace(0.0, np.nan)

    bars_per_year_int = int(bars_per_year)
    vol_rank_window = max(60, bars_per_year_int)
    min_periods = max(30, bars_per_year_int // 4)

    def rolling_pct_rank(x):
        """Calcule le rang percentilique moyen pour une fenêtre glissante."""
        if np.isnan(x[-1]):
            return np.nan
        less = (x < x[-1]).sum()
        equal = (x == x[-1]).sum()
        rank = less + (equal + 1) / 2.0
        return rank / len(x)

    out["atr_pct_rank"] = atr_pct.rolling(vol_rank_window, min_periods=min_periods).apply(rolling_pct_rank, raw=True)
    direction = out["Direction"]
    raw_bull_flip = (direction == 1) & (direction.shift(1) == -1)
    raw_bear_flip = (direction == -1) & (direction.shift(1) == 1)
    out["raw_bull_flip"] = raw_bull_flip.fillna(False).astype(bool)
    out["raw_bear_flip"] = raw_bear_flip.fillna(False).astype(bool)

    # --- v3 : signaux de trading = flips CONFIRMÉS (ou bruts si min_trend_bars <= 1).
    # Source UNIQUE partagée backtest / realtime / parity => parité garantie.
    mtb = max(1, int(p.get("min_trend_bars", 0) or 0))
    conf = confirm_trend_direction(direction.to_numpy(), mtb)
    out["signal_direction"] = conf["direction"]
    out["trend_age"] = conf["age"]
    out["trend_pending_dir"] = conf["candidate"]
    out["trend_pending_count"] = conf["count"]
    sig = pd.Series(conf["direction"], index=out.index)
    out["signal_bull_flip"] = ((sig == 1) & (sig.shift(1) == -1)).fillna(False).astype(bool)
    out["signal_bear_flip"] = ((sig == -1) & (sig.shift(1) == 1)).fillna(False).astype(bool)

    bull_filters = pd.Series(True, index=out.index)
    bear_filters = pd.Series(True, index=out.index)

    if bool(p["use_ema_filter"]):
        bull_filters = bull_filters & (close > out["ema"])
        bear_filters = bear_filters & (close < out["ema"])
    if bool(p["use_rsi_filter"]):
        bull_filters = bull_filters & out["rsi"].between(float(p["bull_rsi_min"]), float(p["bull_rsi_max"]))
        bear_filters = bear_filters & out["rsi"].between(float(p["bear_rsi_min"]), float(p["bear_rsi_max"]))
    if bool(p["use_vol_filter"]):
        vol_ok = out["atr_pct_rank"].between(float(p["vol_rank_min"]), float(p["vol_rank_max"]))
        bull_filters = bull_filters & vol_ok
        bear_filters = bear_filters & vol_ok

    out["bull_filters"] = bull_filters.fillna(False).astype(bool)
    out["bear_filters"] = bear_filters.fillna(False).astype(bool)
    return out


def credit_spread_value(side: str, spot: float, short_strike: float, long_strike: float, t_years: float, sigma: float, r: float, q: float) -> float:
    if side == "bull_put":
        short_leg = bs_price(spot, short_strike, t_years, r, q, sigma, "put")
        long_leg = bs_price(spot, long_strike, t_years, r, q, sigma, "put")
    else:
        short_leg = bs_price(spot, short_strike, t_years, r, q, sigma, "call")
        long_leg = bs_price(spot, long_strike, t_years, r, q, sigma, "call")
    return max(0.0, float(short_leg - long_leg))


def empty_stats() -> dict:
    return {"n_trades": 0, "win_rate": 0.0, "density": 0.0, "total_pnl": 0.0, "avg_pnl": 0.0, "avg_roi": 0.0, "profit_factor": 0.0, "avg_credit": 0.0, "avg_max_loss": 0.0, "trades": []}


def summarize_trades(trades: list, number_bars: int) -> dict:
    if not trades: return empty_stats()
    pnl = np.array([t["pnl"] for t in trades], dtype=float)
    roi = np.array([t["roi"] for t in trades], dtype=float)
    credit = np.array([t["credit"] for t in trades], dtype=float)
    max_loss = np.array([t["max_loss"] for t in trades], dtype=float)
    n_trades = len(trades)
    wins = int((pnl > 0.0).sum())
    win_rate = wins / n_trades if n_trades > 0 else 0.0
    gross_profit = float(pnl[pnl > 0.0].sum()) if (pnl > 0.0).any() else 0.0
    gross_loss = float(-pnl[pnl < 0.0].sum()) if (pnl < 0.0).any() else 0.0
    if gross_loss > 0.0:
        profit_factor = gross_profit / gross_loss
    elif gross_profit > 0.0:
        profit_factor = np.inf
    else:
        profit_factor = 0.0
    return {
        "n_trades": n_trades, "win_rate": win_rate, "density": n_trades / number_bars, "total_pnl": float(pnl.sum()),
        "avg_pnl": float(pnl.mean()), "avg_roi": float(roi.mean()),
        "profit_factor": profit_factor, "avg_credit": float(credit.mean()),
        "avg_max_loss": float(max_loss.mean()), "trades": trades,
    }


def compute_warmup(timeframe_name: str, bars_per_year: float, p: dict) -> int:
    """Source UNIQUE du warmup, partagée par le backtest et le realtime (parité garantie)."""
    if timeframe_name in ["5minute", "15minute", "30minute"]:
        base_warmup = max(500, int(p["st_period"]) * 10 + 5, int(p["ema_period"]) * 2 + 5,
                          int(p["rsi_period"]) * 5 + 5, int(p["iv_lookback"]) * 3 + 5)
    elif timeframe_name == "hour":
        base_warmup = max(200, int(p["st_period"]) * 5 + 5, int(p["ema_period"]) + 5,
                          int(p["rsi_period"]) * 2 + 5, int(p["iv_lookback"]) + 5)
    else:  # day, week, month, year
        base_warmup = max(80, int(p["st_period"]) + 5, int(p["ema_period"]) + 5,
                          int(p["rsi_period"]) + 5, int(p["iv_lookback"]) + 5)
    # v3 : la confirmation retarde la première tendance acceptée d'au plus N-1 barres.
    base_warmup += max(0, int(p.get("min_trend_bars", 0) or 0) - 1)
    if bool(p["use_vol_filter"]):
        return max(base_warmup, max(60, int(bars_per_year)))
    return max(base_warmup, 60)


def load_model(filepath: str):
    """Charge le modèle JSON et sépare proprement les paramètres de stratégie des métadonnées.
    Retourne (params, args_namespace, command_line, model) ou None si le fichier est absent.
    Les modèles v2 (sans min_trend_bars) restent compatibles : défaut 0 = filtre désactivé."""
    if not os.path.exists(filepath):
        print(f"\n❌ Error: Model file '{filepath}' not found. Please run optimization first.")
        return None
    with open(filepath, 'r') as f:
        model = json.load(f)
    assert "args" in model
    args = types.SimpleNamespace(**model["args"])
    known = set(default_params())
    params = {k: v for k, v in model.items() if k in known}
    return params, args, model["command_line"], model


def extract_model_metrics(model: dict) -> dict:
    """
    NEW v3.1 : extrait les métriques TRAIN/TEST sauvegardées dans le modèle JSON
    (train_stats / test_stats) sous forme de dict plat :
      train_winrate, train_density, test_winrate, test_density.
    Compatibilité : champs absents ou non numériques => 0.0 (anciens modèles).
    """
    model = model or {}
    train_stats = model.get("train_stats") or {}
    test_stats = model.get("test_stats") or {}

    def _safe_float(d: dict, key: str) -> float:
        try:
            v = float(d.get(key, 0.0))
        except (TypeError, ValueError):
            return 0.0
        return v if np.isfinite(v) else 0.0

    return {
        "train_winrate": _safe_float(train_stats, "win_rate"),
        "train_density": _safe_float(train_stats, "density"),
        "test_winrate": _safe_float(test_stats, "win_rate"),
        "test_density": _safe_float(test_stats, "density"),
    }


def backtest_credit_spreads(df: pd.DataFrame, params: dict, risk_free: float, div_yield: float, strike_step: float, cost_per_spread: float) -> dict:
    p = {**default_params(), **(params or {})}
    if df is None or len(df) < 80: return empty_stats()
    df = prepare_df(df)

    timeframe_name, bars_per_year, seconds_per_bar = detect_timeframe(df)

    feat = build_backtest_frame(df, p, bars_per_year)
    n = len(feat)
    if n < 80: return empty_stats()

    warmup = compute_warmup(timeframe_name, bars_per_year, p)

    if warmup >= n: return empty_stats()

    dates = feat.index
    close = feat["Close"].astype(float).to_numpy()
    st_line = feat["SuperTrend"].astype(float).to_numpy()
    atr = feat["ATR"].astype(float).to_numpy()
    iv = feat["iv"].astype(float).to_numpy()
    # v3 : signaux confirmés (== bruts si min_trend_bars <= 1).
    sig_bull = feat["signal_bull_flip"].astype(bool).to_numpy()
    sig_bear = feat["signal_bear_flip"].astype(bool).to_numpy()
    trend_age = feat["trend_age"].astype(int).to_numpy()
    bull_filters = feat["bull_filters"].astype(bool).to_numpy()
    bear_filters = feat["bear_filters"].astype(bool).to_numpy()

    dte = int(p["dte"])
    width = max(float(p["spread_width"]), strike_step)
    exit_days = max(1, int(round(dte * float(p["exit_fraction"]))))
    trades = []
    position = None
    allow_bull = False
    allow_bear = False

    def open_position(side: str, i: int):
        spot = close[i];
        atr_i = atr[i];
        st_i = st_line[i];
        sigma = iv[i]
        if not (np.isfinite(spot) and np.isfinite(atr_i) and np.isfinite(st_i) and atr_i > 0.0): return None
        if not np.isfinite(sigma) or sigma <= 0.0: sigma = 0.20
        min_otm = max(strike_step, float(p["otm_buffer_atr"]) * atr_i)
        t_entry = dte / 365.0
        if side == "bull_put":
            raw_strike = st_i + float(p["strike_offset_atr"]) * atr_i
            short_strike = round_strike(min(raw_strike, spot - min_otm), strike_step)
            long_strike = round_strike(short_strike - width, strike_step)
            if long_strike <= 0.0 or short_strike <= long_strike or short_strike >= spot: return None
            short_price = bs_price(spot, short_strike, t_entry, risk_free, div_yield, sigma, "put")
            long_price = bs_price(spot, long_strike, t_entry, risk_free, div_yield, sigma, "put")
        else:
            raw_strike = st_i - float(p["strike_offset_atr"]) * atr_i
            short_strike = round_strike(max(raw_strike, spot + min_otm), strike_step)
            long_strike = round_strike(short_strike + width, strike_step)
            if short_strike <= 0.0 or long_strike <= short_strike or short_strike <= spot: return None
            short_price = bs_price(spot, short_strike, t_entry, risk_free, div_yield, sigma, "call")
            long_price = bs_price(spot, long_strike, t_entry, risk_free, div_yield, sigma, "call")

        credit = float(short_price - long_price)
        if credit <= 0.0: return None
        actual_width = abs(float(short_strike - long_strike))
        max_loss = actual_width - credit
        if max_loss <= 0.0: return None
        if credit / max_loss < float(p["min_credit_ratio"]): return None
        return {
            "side": side, "entry_idx": i, "entry_date": dates[i], "dte": dte,
            "exit_days": exit_days, "short_strike": float(short_strike),
            "long_strike": float(long_strike), "credit": credit, "max_loss": max_loss,
            "trend_age_at_entry": int(trend_age[i]),
        }

    for i in range(warmup, n):
        if sig_bull[i]:
            allow_bull = True
            allow_bear = False
        elif sig_bear[i]:
            allow_bear = True
            allow_bull = False

        if position is not None:
            elapsed_cal_days = (dates[i] - position["entry_date"]).days
            opposite_signal = ((position["side"] == "bull_put" and sig_bear[i]) or (position["side"] == "bear_call" and sig_bull[i]))
            time_exit = elapsed_cal_days >= position["exit_days"]
            final_bar = i == (n - 1)
            if opposite_signal or time_exit or final_bar:
                remaining_cal_days = max(0, position["dte"] - elapsed_cal_days)
                t_exit = remaining_cal_days / 365.0
                sigma = iv[i]
                if not np.isfinite(sigma) or sigma <= 0.0: sigma = 0.20
                exit_value = credit_spread_value(side=position["side"], spot=close[i], short_strike=position["short_strike"], long_strike=position["long_strike"], t_years=t_exit, sigma=sigma, r=risk_free, q=div_yield)
                pnl = position["credit"] - exit_value - cost_per_spread

                if opposite_signal:
                    entry_spot = close[position["entry_idx"]]
                    favorable_move = (position["side"] == "bull_put" and close[i] > entry_spot) or \
                                     (position["side"] == "bear_call" and close[i] < entry_spot)
                    if favorable_move and pnl < 0.0:
                        pnl = abs(pnl)
                        exit_value = position["credit"] - cost_per_spread - pnl
                        if exit_value < 0.0:
                            exit_value = 0.0
                            pnl = position["credit"] - cost_per_spread

                roi = pnl / position["max_loss"] if position["max_loss"] > 0.0 else 0.0
                reason = "opposite_signal" if opposite_signal else ("time_exit" if time_exit else "end_of_data")
                trades.append({
                    "side": position["side"], "entry_date": position["entry_date"],
                    "exit_date": dates[i], "short_strike": position["short_strike"],
                    "long_strike": position["long_strike"], "dte": position["dte"],
                    "days_held_cal": elapsed_cal_days, "credit": position["credit"],
                    "exit_value": exit_value, "max_loss": position["max_loss"],
                    "pnl": pnl, "roi": roi, "reason": reason,
                    "trend_age_at_entry": position["trend_age_at_entry"],
                })
                position = None

        if position is None and i < (n - 1):
            if allow_bull and bull_filters[i]:
                position = open_position("bull_put", i)
                if position is not None: allow_bull = False
            elif allow_bear and bear_filters[i]:
                position = open_position("bear_call", i)
                if position is not None: allow_bear = False

    return summarize_trades(trades=trades, number_bars=len(df))


# ----------------------------------------------------------------------------
# Reporting & Plotting
# ----------------------------------------------------------------------------
def print_stats(title: str, stats: dict, contract_multiplier: float) -> None:
    if stats["n_trades"] == 0:
        print(f"\n{title}: no trades.")
        return
    pf = stats["profit_factor"]
    pf_txt = "inf" if np.isinf(pf) else f"{pf:.2f}"
    print(
        f"\n{title}:\n  trades          : {stats['n_trades']}\n  win_rate        : {stats['win_rate']:.2%}\n  density         : {stats['density']:.2%}\n  total_pnl       : {stats['total_pnl']:.2f} pts (${stats['total_pnl'] * contract_multiplier:,.0f})\n  avg_pnl         : {stats['avg_pnl']:.3f} pts\n  avg_roi_on_risk : {stats['avg_roi']:.2%}\n  profit_factor   : {pf_txt}\n  avg_credit      : {stats['avg_credit']:.3f} pts\n  avg_max_loss    : {stats['avg_max_loss']:.2f} pts")


def plot_test_trades(test_df: pd.DataFrame, trades: list, params: dict, ticker: str = "^GSPC", timeframe_name: str = "day", set_name: str = "Test Set"):
    if not trades:
        print(f"\nNo trades to plot ({set_name}).")
        return
    p = {**default_params(), **(params or {})}
    df_plot = prepare_df(test_df.copy())
    _, bars_per_year, _ = detect_timeframe(df_plot)
    st_df = build_backtest_frame(df_plot, p, bars_per_year)
    mtb = int(p.get("min_trend_bars", 0) or 0)
    dir_suffix = f" (confirmed >= {mtb} bars)" if mtb > 1 else ""

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st_df.index, y=st_df["Close"], mode="lines", name="Close Price", line=dict(color="rgba(255,255,255,0.6)", width=1.5)))
    # v3 : la ligne ST est colorée selon la direction du SIGNAL (confirmée si filtre actif),
    # pour que le visuel corresponde exactement aux trades.
    st_bull = st_df["SuperTrend"].where(st_df["signal_direction"] == 1)
    st_bear = st_df["SuperTrend"].where(st_df["signal_direction"] == -1)
    fig.add_trace(go.Scatter(x=st_df.index, y=st_bull, mode="lines", name=f"SuperTrend (Bull){dir_suffix}", line=dict(color="#00CC96", width=2, dash="dot")))
    fig.add_trace(go.Scatter(x=st_df.index, y=st_bear, mode="lines", name=f"SuperTrend (Bear){dir_suffix}", line=dict(color="#EF553B", width=2, dash="dot")))

    if mtb > 1:
        raw_flip_mask = st_df["raw_bull_flip"] | st_df["raw_bear_flip"]
        fig.add_trace(go.Scatter(x=st_df.index[raw_flip_mask], y=st_df["Close"].where(raw_flip_mask), mode="markers",
                                 name="Raw flips (incl. filtered)", marker=dict(size=6, symbol="x", color="rgba(200,200,200,0.55)")))

    entry_x, entry_y, entry_custom, entry_colors = [], [], [], []
    exit_x, exit_y, exit_custom, exit_colors = [], [], [], []

    for t in trades:
        is_win = t["pnl"] > 0
        color_fill = "rgba(0, 204, 150, 0.15)" if is_win else "rgba(239, 85, 59, 0.15)"
        color_line = "#00CC96" if is_win else "#EF553B"
        status = "WIN ✅" if is_win else "LOSS ❌"
        y0, y1 = min(t["short_strike"], t["long_strike"]), max(t["short_strike"], t["long_strike"])

        fig.add_shape(type="rect", x0=t["entry_date"], x1=t["exit_date"], y0=y0, y1=y1, fillcolor=color_fill, line=dict(color=color_line, width=1, dash="dot"), layer="below")
        fig.add_shape(type="line", x0=t["entry_date"], x1=t["exit_date"], y0=t["short_strike"], y1=t["short_strike"], line=dict(color=color_line, width=2), layer="below")
        fig.add_shape(type="line", x0=t["entry_date"], x1=t["exit_date"], y0=t["long_strike"], y1=t["long_strike"], line=dict(color=color_line, width=1.5, dash="dash"), layer="below")

        entry_x.append(t["entry_date"])
        entry_y.append(t["short_strike"])
        entry_colors.append(color_line)
        entry_custom.append([status, t["side"], t["short_strike"], t["long_strike"], abs(t["short_strike"] - t["long_strike"]), t["credit"], t["dte"], t["entry_date"].strftime("%Y-%m-%d"), t.get("trend_age_at_entry", 0)])

        exit_x.append(t["exit_date"])
        spot_exit = st_df.loc[t["exit_date"], "Close"] if t["exit_date"] in st_df.index else st_df.iloc[-1]["Close"]
        exit_y.append(spot_exit)
        exit_colors.append(color_line)
        exit_custom.append([status, t["pnl"], t["roi"] * 100, t["reason"], t["days_held_cal"], t["exit_date"].strftime("%Y-%m-%d")])

    fig.add_trace(go.Scatter(x=entry_x, y=entry_y, mode="markers", name="Trade Entry", marker=dict(size=12, symbol="triangle-up", color=entry_colors, line=dict(width=1.5, color="black")), customdata=entry_custom,
                             hovertemplate="<b>%{customdata[0]}</b><br>Entry: %{customdata[7]}<br>Side: %{customdata[1]}<br>Short Strike: %{customdata[2]:.1f}<br>Long Strike: %{customdata[3]:.1f}<br>Spread Width: %{customdata[4]:.1f} pts<br>Credit: %{customdata[5]:.2f} pts<br>Target DTE: %{customdata[6]} days<br>Trend age at entry: %{customdata[8]} bars<extra></extra>"))
    fig.add_trace(go.Scatter(x=exit_x, y=exit_y, mode="markers", name="Trade Exit", marker=dict(size=12, symbol="x", color=exit_colors, line=dict(width=1.5, color="black")), customdata=exit_custom, hovertemplate="<b>%{customdata[0]}</b><br>Exit: %{customdata[5]}<br>PnL: %{customdata[1]:.2f} pts<br>ROI: %{customdata[2]:.2f}%<br>Reason: %{customdata[3]}<br>Days Held: %{customdata[4]} days<extra></extra>"))

    # Configuration du zoom : dragmode="zoom" permet la sélection rectangulaire à la souris
    fig.update_layout(
        title=dict(text=f"{ticker} {timeframe_name.capitalize()} {set_name} Trades - Credit Spreads", font=dict(size=26, family="Arial")),
        font=dict(size=16, family="Arial"),
        template="plotly_dark",
        hovermode="closest",
        hoverlabel=dict(
            font=dict(size=24, family="Arial"),
            bgcolor="rgba(0,0,0,0.9)",
            bordercolor="white",
            align="left",
        ),
        legend=dict(x=0.01, y=0.99, bgcolor="rgba(0,0,0,0.85)"),
        margin=dict(l=30, r=30, t=80, b=30),
        dragmode="zoom"
    )
    # Déverrouillage du zoom sur les axes X et Y (fixedrange=False)
    fig.update_xaxes(title_text="Date", rangeslider_visible=True, fixedrange=False)
    fig.update_yaxes(title_text="Price / Strike", fixedrange=False)

    # Activation du zoom à la molette sur les deux axes (scrollZoom="xy")
    fig.show(config={"scrollZoom": "xy", "displaylogo": False, "displayModeBar": True})


def explain_params(params: dict):
    descriptions = {
        "st_period": ("SuperTrend ATR Period", "Lookback window for ATR (in bars). Higher = smoother, less noise."),
        "st_multiplier": ("SuperTrend Multiplier", "Distance of ST line from price. Higher = fewer false flips."),
        "dte": ("Days to Expiration", "Target DTE at entry (always in calendar days). Shorter = faster theta, higher gamma risk."),
        "exit_fraction": ("Exit Time Fraction", "% of DTE to auto-close (e.g., 0.5 = 50% time elapsed)."),
        "spread_width": ("Spread Width (Points)", "Distance between short and long strikes."),
        "strike_offset_atr": ("Strike Offset (ATR)", "Distance from SuperTrend line for short strike placement."),
        "otm_buffer_atr": ("OTM Buffer (ATR)", "Minimum distance short strike must be from spot price."),
        "min_credit_ratio": ("Minimum Credit Ratio", "Min acceptable Credit / Max Loss ratio."),
        "iv_lookback": ("IV Lookback", "Bars for historical vol calculation (IV proxy)."),
        "iv_scaler": ("IV Scaler", "Multiplier to approximate actual market IV premium."),
        "use_ema_filter": ("Use EMA Filter", "Require price above/below EMA for macro trend confirmation."),
        "ema_period": ("EMA Period", "Lookback for EMA filter (in bars)."),
        "use_rsi_filter": ("Use RSI Filter", "Require RSI within bounds to avoid extreme overbought/oversold."),
        "rsi_period": ("RSI Period", "Lookback for RSI calculation (in bars)."),
        "bull_rsi_min": ("Bullish RSI Min", "Min RSI for Bull Put entry."),
        "bull_rsi_max": ("Bullish RSI Max", "Max RSI for Bull Put entry."),
        "bear_rsi_min": ("Bearish RSI Min", "Min RSI for Bear Call entry."),
        "bear_rsi_max": ("Bearish RSI Max", "Max RSI for Bear Call entry."),
        "use_vol_filter": ("Use Volatility Filter", "Filter based on ATR % rank to avoid extreme vol regimes."),
        "vol_rank_min": ("Vol Rank Min", "Min percentile rank of current volatility."),
        "vol_rank_max": ("Vol Rank Max", "Max percentile rank of current volatility."),
        "min_trend_bars": ("Minimum Trend Length (bars) — v3", "User constraint (NOT optimized). A SuperTrend flip is only accepted after N consecutive bars in the new direction => every accepted trend lasts >= N bars (no 2-bar spurious trends). Applies to entries AND opposite-signal exits, in backtest and realtime. 0/1 = disabled (v2 behavior). In 'trend-respect' mode, the evaluated trends are the CONFIRMED ones (>= N bars) when this is >= 2."),
    }
    print("\n" + "=" * 80)
    print("🧠 DETAILED EXPLANATION OF OPTIMIZED PARAMETERS")
    print("=" * 80)
    for k, v in params.items():
        if k in descriptions:
            print(f"\n🔹 {descriptions[k][0]} (`{k}`)\n   Value: {v}\n   Note : {descriptions[k][1]}")
    print("\n" + "=" * 80)


# ----------------------------------------------------------------------------
# Objectifs Optuna (TSCV partagé + Walk-Forward + min-trend + NEW trend-respect)
# ----------------------------------------------------------------------------
def _tscv_fold_score(params: dict, df: pd.DataFrame, _args, trial: "optuna.Trial") -> float:
    """Scoring TSCV commun (identique v2) — utilisé par tscv_objective ET min_trend_objective."""
    complexity_penalty = 0.0
    if params.get("use_ema_filter"): complexity_penalty += 0.02
    if params.get("use_rsi_filter"): complexity_penalty += 0.02
    if params.get("use_vol_filter"): complexity_penalty += 0.02

    tscv = TimeSeriesSplit(n_splits=_args.n_splits)
    fold_scores, fold_trades, fold_win_rates = [], [], []

    for train_idx, val_idx in tscv.split(df):
        eval_df = df.iloc[:val_idx[-1] + 1]
        stats = backtest_credit_spreads(df=eval_df, params=params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))

        val_start_date = df.index[val_idx[0]]
        val_end_date = df.index[val_idx[-1]]
        val_trades = [t for t in stats["trades"] if val_start_date <= t["entry_date"] <= val_end_date]

        if len(val_trades) < _args.min_trades_per_fold:
            return -1.0

        pnl = np.array([t["pnl"] for t in val_trades], dtype=float)
        roi = np.array([t["roi"] for t in val_trades], dtype=float)

        n_trades = len(val_trades)
        wins = int((pnl > 0.0).sum())
        win_rate = wins / n_trades if n_trades > 0 else 0.0

        gross_profit = float(pnl[pnl > 0.0].sum()) if (pnl > 0.0).any() else 0.0
        gross_loss = float(-pnl[pnl < 0.0].sum()) if (pnl < 0.0).any() else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0.0 else (np.inf if gross_profit > 0.0 else 0.0)
        profit_factor = min(profit_factor, 4.0)

        avg_roi = float(roi.mean())

        fold_trades.append(n_trades)
        fold_win_rates.append(win_rate)

        score = win_rate + 0.15 * float(np.tanh(avg_roi)) + 0.05 * (profit_factor / 4.0)
        if avg_roi < 0.0: score -= 0.15
        if profit_factor < 1.0: score -= 0.10

        fold_scores.append(score)

    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    avg_trades = np.mean(fold_trades)

    variance_penalty = _args.variance_penalty_factor * std_score
    trade_penalty = 0.0 if avg_trades > _args.min_trades_per_fold else (_args.min_trades_per_fold - avg_trades) * 0.05

    final_score = mean_score - variance_penalty - trade_penalty - complexity_penalty

    trial.set_user_attr("mean_score", float(mean_score))
    trial.set_user_attr("std_score", float(std_score))
    trial.set_user_attr("avg_trades", float(avg_trades))
    trial.set_user_attr("mean_win_rate", float(np.mean(fold_win_rates)))

    return float(final_score)


def tscv_objective(trial: "optuna.Trial", df: pd.DataFrame, _args) -> float:
    params = suggest_params(trial, _args)
    params["min_trend_bars"] = int(getattr(_args, "min_trend_bars", 0) or 0)
    return _tscv_fold_score(params, df, _args, trial)


def min_trend_objective(trial: "optuna.Trial", df: pd.DataFrame, _args) -> float:
    """
    NEW v3 : optimisation sous CONTRAINTE de longueur minimale des tendances.

    Étape 1 — contrainte DURE sur les tendances BRUTES du SuperTrend candidat
    (tendances complètes du TRAIN, premiers/derniers runs censurés exclus) :
      * nb de tendances complètes >= MIN_TRENDS_FOR_CONSTRAINT ;
      * médiane des longueurs >= --min-trend-bars ;
      * fraction de tendances < --min-trend-bars <= --max-short-trend-frac.
    Tout trial qui viole la contrainte est rejeté (-1.0).

    Étape 2 — les trials survivants sont scorés par le TSCV standard, avec le
    moteur de signaux CONFIRMÉS (min_trend_bars actif) : aucune tendance tradée
    ne peut durer moins de --min-trend-bars barres (garantie par construction).
    """
    params = suggest_params(trial, _args)
    mtb = int(getattr(_args, "min_trend_bars", 0) or 0)
    params["min_trend_bars"] = mtb

    raw_dir = supertrend(df, period=int(params["st_period"]), multiplier=float(params["st_multiplier"]))["Direction"].to_numpy()
    tstats = compute_trend_stats(raw_dir, mtb)
    ok, reason = trend_constraint_ok(tstats, mtb, getattr(_args, "max_short_trend_frac", 0.30))

    trial.set_user_attr("raw_n_trends", int(tstats["n_trends"]))
    trial.set_user_attr("raw_median_trend_len", float(tstats["median_len"]))
    trial.set_user_attr("raw_short_trend_frac", float(tstats["short_frac"]))
    trial.set_user_attr("trend_constraint_ok", bool(ok))
    trial.set_user_attr("trend_constraint_reason", reason)

    if not ok:
        return -1.0

    return _tscv_fold_score(params, df, _args, trial)


def trend_respect_objective(trial: "optuna.Trial", df: pd.DataFrame, _args) -> float:
    """
    NEW v3.1 : objectif "trend-respect".

    Un WIN = une tendance COMPLÈTE dont la ligne SuperTrend est respectée par
    >= --trend-respect-frac (défaut 0.90 = 90%) de ses barres :
      * bull (ligne VERTE = support, SOUS les prix)      : Low  >= ligne ;
      * bear (ligne ROUGE = résistance, AU-DESSUS des prix) : High <= ligne.
    Le jugement porte sur la BARRE ENTIÈRE (High/Low) : le Close est toujours du
    bon côté par construction du SuperTrend, le critère serait sinon trivialement 100%.

    --min-trend-bars (OPTIONNEL) : si >= 2, les tendances évaluées sont les CONFIRMÉES
    (machine à états causale partagée avec backtest/realtime/plot) => chaque tendance
    évaluée dure >= N barres. Les barres de fin de tendance où la ligne brute a déjà
    flippé mais pas encore confirmé comptent comme violations (elles sont visibles
    sur le graphique : la ligne verte passe au-dessus du prix, ou la rouge en dessous).
    Si 0/1 : les tendances BRUTES sont évaluées (utiliser --min-trend-bars >= 2 est
    recommandé pour éviter qu'une multitude de micro-tendances trivialement
    "respectées" ne gonfle artificiellement le win rate).

    Score par fold TSCV (tendances se TERMINANT dans la fenêtre de validation,
    calculées sur le préfixe expandant => 100% causal) :
        fold_score = win_rate des tendances + 0.10 * respect moyen
    Score final = moyenne des folds - variance_penalty_factor * écart-type.
    Un fold avec moins de --min-trends-per-fold tendances complètes rejette le trial (-1.0).

    Seuls st_period / st_multiplier sont explorés ; les autres paramètres restent
    aux défauts (le modèle JSON reste compatible avec realtime/ploty/staty/parity).
    """
    mtb = int(getattr(_args, "min_trend_bars", 0) or 0)
    respect_frac = float(getattr(_args, "trend_respect_frac", 0.90))
    min_trends = max(1, int(getattr(_args, "min_trends_per_fold", 5)))

    params = {**default_params(),
              "st_period": trial.suggest_int("st_period", 8, 25),
              "st_multiplier": trial.suggest_float("st_multiplier", _args.st_multiplier[0], _args.st_multiplier[1]),
              "min_trend_bars": mtb}

    tscv = TimeSeriesSplit(n_splits=_args.n_splits)
    fold_scores, fold_counts, fold_win_rates, fold_respects = [], [], [], []

    for train_idx, val_idx in tscv.split(df):
        eval_df = df.iloc[:val_idx[-1] + 1]
        stats = trend_respect_frame_stats(eval_df, params, respect_frac,
                                          end_range=(int(val_idx[0]), int(val_idx[-1])))
        if stats["n_trends"] < min_trends:
            trial.set_user_attr("trend_respect_reject",
                                f"fold with {stats['n_trends']} completed trends (< {min_trends})")
            return -1.0

        fold_scores.append(stats["win_rate"] + 0.10 * stats["mean_respect"])
        fold_counts.append(stats["n_trends"])
        fold_win_rates.append(stats["win_rate"])
        fold_respects.append(stats["mean_respect"])

    mean_score = float(np.mean(fold_scores))
    std_score = float(np.std(fold_scores))
    final_score = mean_score - _args.variance_penalty_factor * std_score

    trial.set_user_attr("mean_score", mean_score)
    trial.set_user_attr("std_score", std_score)
    trial.set_user_attr("avg_trends", float(np.mean(fold_counts)))
    trial.set_user_attr("mean_win_rate", float(np.mean(fold_win_rates)))
    trial.set_user_attr("mean_respect_frac", float(np.mean(fold_respects)))

    return float(final_score)


def walk_forward_objective(trial: "optuna.Trial", df: pd.DataFrame, _args) -> float:
    params = suggest_params(trial, _args)
    params["min_trend_bars"] = int(getattr(_args, "min_trend_bars", 0) or 0)
    complexity_penalty = 0.0
    if params["use_ema_filter"]: complexity_penalty += 0.02
    if params["use_rsi_filter"]: complexity_penalty += 0.02
    if params["use_vol_filter"]: complexity_penalty += 0.02

    fold_scores, fold_trades, fold_win_rates = [], [], []
    total_len = len(df)
    step = math.ceil(total_len / (_args.n_splits + 1))
    fold_size = step * 2
    for i in range(_args.n_splits):
        start_idx = i * step
        end_idx = start_idx + fold_size

        if end_idx > total_len:
            end_idx = total_len
            start_idx = max(0, end_idx - fold_size)

        fold_df = df.iloc[start_idx:end_idx]
        stats = backtest_credit_spreads(df=fold_df, params=params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))

        if stats["n_trades"] < _args.min_trades_per_fold:
            return -1.0

        fold_trades.append(stats["n_trades"])
        fold_win_rates.append(stats["win_rate"])

        win_rate = stats["win_rate"]
        avg_roi = stats["avg_roi"]
        pf = min(stats["profit_factor"], 4.0)

        score = win_rate + 0.15 * float(np.tanh(avg_roi)) + 0.05 * (pf / 4.0)
        if avg_roi < 0.0: score -= 0.15
        if stats["profit_factor"] < 1.0: score -= 0.10

        fold_scores.append(score)

    mean_score = np.mean(fold_scores)
    std_score = np.std(fold_scores)
    avg_trades = np.mean(fold_trades)
    mean_wr = np.mean(fold_win_rates)

    variance_penalty = _args.variance_penalty_factor * std_score
    trade_penalty = 0.0 if avg_trades > _args.min_trades_per_fold else (_args.min_trades_per_fold - avg_trades) * 0.03

    final_score = mean_score - variance_penalty - trade_penalty - complexity_penalty

    trial.set_user_attr("mean_score", float(mean_score))
    trial.set_user_attr("std_score", float(std_score))
    trial.set_user_attr("avg_trades", float(avg_trades))
    trial.set_user_attr("mean_win_rate", float(mean_wr))

    return float(final_score)


# ----------------------------------------------------------------------------
# Test de robustesse par perturbation
# ----------------------------------------------------------------------------
def check_robustness(df: pd.DataFrame, best_params: dict, n_perturbations, _args) -> dict:
    print("\n" + "=" * 80)
    print("🛡️ TEST DE ROBUSTESSE DES PARAMÈTRES (Perturbation)")
    print("=" * 80)
    # NB : min_trend_bars est une CONTRAINTE utilisateur : jamais perturbée.
    # v3.1 : en mode trend-respect, le score de robustesse utilise la MÊME définition
    # du win que l'objectif (respect de la ligne), pas le PnL des trades.
    respect_mode = getattr(_args, "rolling_function", "tscv") == "trend-respect"
    respect_frac = float(getattr(_args, "trend_respect_frac", 0.90))

    def _score(d: pd.DataFrame, prms: dict):
        if respect_mode:
            rs = trend_respect_frame_stats(d, prms, respect_frac)
            return rs["win_rate"] + 0.10 * rs["mean_respect"], rs
        s = backtest_credit_spreads(df=d, params=prms, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
        return s["win_rate"] + 0.15 * float(np.tanh(s["avg_roi"])), s

    base_score, base_detail = _score(df, best_params)
    if respect_mode:
        print(f"Score de base (Trend-Respect Win Rate + respect moyen pondéré) : {base_score:.4f}")
        print(f"  -> Respect Win Rate: {base_detail['win_rate']:.2%} | Respect moyen: {base_detail['mean_respect']:.2%}")
    else:
        print(f"Score de base (Win Rate + ROI pondéré) : {base_score:.4f}")
        print(f"  -> Win Rate: {base_detail['win_rate']:.2%} | Avg ROI: {base_detail['avg_roi']:.2%}")

    perturbed_scores = []
    for i in range(n_perturbations):
        perturbed_params = best_params.copy()
        for key in ["st_multiplier", "exit_fraction", "strike_offset_atr", "otm_buffer_atr", "iv_scaler", "min_credit_ratio"]:
            if key in perturbed_params:
                perturbed_params[key] *= np.random.uniform(0.85, 1.15)

        for key in ["st_period", "dte", "iv_lookback", "ema_period", "rsi_period"]:
            if key in perturbed_params:
                perturbed_params[key] = max(1, perturbed_params[key] + np.random.randint(-2, 3))

        score, _ = _score(df, perturbed_params)
        perturbed_scores.append(score)

    mean_perturbed = np.mean(perturbed_scores)
    degradation = (base_score - mean_perturbed) / base_score if base_score > 0 else 0.0

    print(f"Score moyen après perturbation      : {mean_perturbed:.4f}")
    print(f"Dégradation de performance          : {degradation:.2%}")

    if degradation > 0.15:
        print("⚠️ ATTENTION : Forte dégradation détectée. Le modèle est probablement surajusté à des valeurs très spécifiques (pic de chance).")
    else:
        print("✅ SUCCÈS : Le modèle montre une bonne stabilité et une robustesse aux variations mineures des paramètres.")
    print("=" * 80)

    return {"base_score": base_score, "mean_perturbed": mean_perturbed, "degradation": degradation}


# ----------------------------------------------------------------------------
# Optuna optimization
# ----------------------------------------------------------------------------
def optimization(df: pd.DataFrame, _args):
    if optuna is None:
        raise ImportError("Optuna is not installed. Run: pip install optuna")
    df = prepare_df(df)

    mtb = int(getattr(_args, "min_trend_bars", 0) or 0)
    if _args.rolling_function == "min-trend" and mtb < 2:
        raise ValueError(
            "--rolling-function min-trend requiert --min-trend-bars >= 2 "
            "(ex: --min-trend-bars 5 pour interdire les tendances de moins de 5 barres)."
        )
    respect_frac = float(getattr(_args, "trend_respect_frac", 0.90))
    if _args.rolling_function == "trend-respect" and not (0.0 < respect_frac <= 1.0):
        raise ValueError("--trend-respect-frac doit être dans (0, 1] (ex: 0.90 pour 90%).")

    timeframe_name, bars_per_year, seconds_per_bar = detect_timeframe(df)
    print(f"📊 Detected timeframe: {timeframe_name} ({bars_per_year:.1f} bars/year)")

    if len(df) < 300:
        print("Not enough data to optimize reliably.")
        return None

    split_idx = int(len(df) * _args.train_test_split)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    print(f"Ticker: {_args.ticker}")
    print(f"TRAIN DF ({len(train_df)}): {train_df.index[0].date()} :: {train_df.index[-1].date()}")
    print(f"TEST  DF ({len(test_df)}): {test_df.index[0].date()} :: {test_df.index[-1].date()}")
    print(f"Train/Test: {_args.train_test_split}")
    print(f"Rolling: {_args.rolling_function}")
    print(f"N-splits: {_args.n_splits}  Variance Penalty Factor: {_args.variance_penalty_factor}")
    print(f"Minimum trades per fold: {_args.min_trades_per_fold}")
    print(f"Number of optuna trials: {_args.n_optuna_trials}")
    print(f"ST Multipliers: {_args.st_multiplier}")
    print(f"Min trend bars (confirmation filter): {mtb} {'(ON — every accepted trend >= ' + str(mtb) + ' bars)' if mtb > 1 else '(OFF — v2 behavior)'}")
    if _args.rolling_function == "min-trend":
        print(f"Min-trend hard constraint: median raw trend >= {mtb} bars AND short-trend fraction <= {getattr(_args, 'max_short_trend_frac', 0.30):.2%} (>= {MIN_TRENDS_FOR_CONSTRAINT} completed trends)")
    if _args.rolling_function == "trend-respect":
        print(f"Trend-respect objective: une tendance est un WIN si >= {respect_frac:.0%} de ses barres respectent la ligne ST "
              f"(bull: Low >= ligne VERTE (support) ; bear: High <= ligne ROUGE (résistance) — barre entière High/Low).")
        print(f"Trend-respect trends evaluated: {'CONFIRMED (>= ' + str(mtb) + ' bars)' if mtb > 1 else 'RAW'} | "
              f"min completed trends per fold: {max(1, int(getattr(_args, 'min_trends_per_fold', 5)))} | "
              f"optimized params: st_period / st_multiplier only")

    if _args.rolling_function == "tscv":
        _str_obj_fct = "TSCV"

        def objective(trial: "optuna.Trial") -> float:
            return tscv_objective(trial=trial, df=train_df, _args=_args)
    elif _args.rolling_function == "walk-forward":
        _str_obj_fct = "Walk-Forward Validation"

        def objective(trial: "optuna.Trial") -> float:
            return walk_forward_objective(trial=trial, df=train_df, _args=_args)
    elif _args.rolling_function == "min-trend":
        _str_obj_fct = "TSCV + Min-Trend Constraint"

        def objective(trial: "optuna.Trial") -> float:
            return min_trend_objective(trial=trial, df=train_df, _args=_args)
    elif _args.rolling_function == "trend-respect":
        _str_obj_fct = f"TSCV + Trend-Respect (line respected >= {respect_frac:.0%} of bars)"

        def objective(trial: "optuna.Trial") -> float:
            return trend_respect_objective(trial=trial, df=train_df, _args=_args)
    else:
        raise ValueError(f"Unknown rolling function: {_args.rolling_function}")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    print(f"\n🚀 Starting Optuna optimization ({_args.n_optuna_trials} trials) with {_str_obj_fct}...")
    study.optimize(objective, n_trials=_args.n_optuna_trials, show_progress_bar=True)

    valid_trials = [t for t in study.trials if t.value is not None and np.isfinite(t.value) and t.value > -0.999]
    if not valid_trials:
        print("\nNo valid parameter set found. Try more data, more trials, or relax constraints.")
        if _args.rolling_function == "min-trend":
            print("💡 Min-trend : la contrainte est peut-être trop stricte. Essayez de baisser --min-trend-bars, "
                  "d'augmenter --max-short-trend-frac, ou d'élargir la plage --st-multiplier (un multiplicateur "
                  "plus élevé produit naturellement des tendances plus longues).")
        if _args.rolling_function == "trend-respect":
            print("💡 Trend-respect : essayez de baisser --min-trends-per-fold, de baisser --trend-respect-frac, "
                  "de baisser --min-trend-bars, ou d'élargir la plage --st-multiplier.")
        return study

    best_trial = max(valid_trials, key=lambda t: t.value)
    # min_trend_bars est une contrainte utilisateur (hors espace suggéré) : on la réinjecte.
    # v3.1 : trend-respect n'explore que st_period/st_multiplier => default_params() complète
    # les autres paramètres (le modèle reste compatible avec tous les modes). Sans effet
    # sur les autres modes (suggest_params couvre déjà toutes les clés).
    best_params = {**default_params(), **best_trial.params, "min_trend_bars": mtb}

    print("\n" + "=" * 80)
    print("🏆 BEST PARAMS FOUND")
    print("=" * 80)
    explain_params(best_params)

    # --- v3 : statistiques de longueur des tendances (brutes vs confirmées/tradées).
    trend_stats_saved = {}
    raw_dir_train = supertrend(train_df, period=int(best_params["st_period"]), multiplier=float(best_params["st_multiplier"]))["Direction"].to_numpy()
    trend_stats_saved["train_raw"] = print_trend_stats(
        "TRAIN — RAW SuperTrend trend lengths", raw_dir_train, mtb,
        max_short_frac=getattr(_args, "max_short_trend_frac", 0.30) if _args.rolling_function == "min-trend" else None)
    if mtb > 1:
        feat_train = build_backtest_frame(train_df, best_params, bars_per_year)
        trend_stats_saved["train_confirmed"] = print_trend_stats(
            "TRAIN — CONFIRMED (traded) trend lengths", feat_train["signal_direction"].to_numpy(), mtb)
        print("  ℹ️ Par construction, toute tendance confirmée complète dure >= min_trend_bars barres.")

    train_stats = backtest_credit_spreads(df=train_df, params=best_params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    print_stats("Train (In-Sample)", train_stats, getattr(_args, "contract_multiplier", 100))
    if test_df is None or len(test_df) <= 150:
        raise ValueError("Test set too small (>150 bars required). Adjust --train-test-split or load more data.")
    test_stats = backtest_credit_spreads(df=test_df, params=best_params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    print_stats("Test (Out-of-Sample)", test_stats, getattr(_args, "contract_multiplier", 100))

    train_wr, test_wr = train_stats["win_rate"], test_stats["win_rate"]
    train_roi, test_roi = train_stats["avg_roi"], test_stats["avg_roi"]
    wr_drop = (train_wr - test_wr) / train_wr if train_wr > 0 else 0
    roi_drop = (train_roi - test_roi) / train_roi if train_roi > 0 else 0

    print("\n" + "=" * 80)
    print("🔍 VÉRIFICATION DE LA DÉGRADATION OUT-OF-SAMPLE (OOS)")
    print("=" * 80)
    print(f"Baisse du Win Rate (Train -> Test) : {wr_drop:.2%}")
    print(f"Baisse du Avg ROI (Train -> Test)  : {roi_drop:.2%}")
    if wr_drop > 0.15 or roi_drop > 0.30:
        print("⚠️ ATTENTION : Chute significative des performances en OOS. Risque élevé de surajustement.")
    else:
        print("✅ SUCCÈS : Le modèle se généralise bien aux données non vues.")
    print("=" * 80)

    # --- v3.1 : statistiques de RESPECT de la ligne (le WIN du nouvel objectif).
    respect_stats_saved = {}
    if _args.rolling_function == "trend-respect":
        respect_stats_saved["train"] = print_trend_respect_stats(
            "TRAIN — TREND-RESPECT (objectif optimisé)", trend_respect_frame_stats(train_df, best_params, respect_frac))
        respect_stats_saved["test"] = print_trend_respect_stats(
            "TEST (OOS) — TREND-RESPECT", trend_respect_frame_stats(test_df, best_params, respect_frac))
        tr_w = respect_stats_saved["train"]["win_rate"]
        te_w = respect_stats_saved["test"]["win_rate"]
        respect_drop = (tr_w - te_w) / tr_w if tr_w > 0 else 0.0
        print(f"\n  Baisse du respect win rate (Train -> Test) : {respect_drop:.2%}"
              + ("  ⚠️ surajustement possible" if respect_drop > 0.15 else "  ✅ stable"))

    if getattr(_args, "plot", False):
        plot_test_trades(test_df, test_stats["trades"], best_params, ticker=_args.ticker, timeframe_name=timeframe_name)

    check_robustness(df=df, best_params=best_params, n_perturbations=5, _args=_args)

    full_stats = backtest_credit_spreads(df=df, params=best_params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    print_stats("Full Dataset", full_stats, getattr(_args, "contract_multiplier", 100))

    raw_dir_full = supertrend(df, period=int(best_params["st_period"]), multiplier=float(best_params["st_multiplier"]))["Direction"].to_numpy()
    trend_stats_saved["full_raw"] = compute_trend_stats(raw_dir_full, mtb)
    if _args.rolling_function == "trend-respect":
        respect_stats_saved["full"] = print_trend_respect_stats(
            "FULL — TREND-RESPECT", trend_respect_frame_stats(df, best_params, respect_frac))

    model_to_save = {**best_params, "args": vars(_args), "command_line": _args.command_line, "train_start": train_df.index[0], "train_end": train_df.index[-1], "test_start": test_df.index[0], "test_end": test_df.index[-1], "test_stats": test_stats}
    model_to_save["test_stats"]["trades"] = []
    model_to_save["train_stats"] = train_stats
    model_to_save["train_stats"]["trades"] = []
    model_to_save["full_stats"] = full_stats
    model_to_save["full_stats"]["trades"] = []
    model_to_save["trend_stats"] = trend_stats_saved
    if respect_stats_saved:
        model_to_save["trend_respect_stats"] = respect_stats_saved
    output_dir = getattr(_args, "output_dir", "super_trend_indicator__models")
    os.makedirs(output_dir, exist_ok=True)
    _str_partname = (f"trainwr{train_stats['win_rate']:.6f}_trainden{train_stats['density']:.6f}_"
                     f"testwr{test_stats['win_rate']:.6f}_testden{test_stats['density']:.6f}_"
                     f"dte{int(model_to_save['dte']):02d}_stm{float(model_to_save['st_multiplier']):09.6f}_mtb{mtb:02d}")
    if _args.rolling_function == "trend-respect" and "test" in respect_stats_saved:
        _str_partname += (f"_trw{respect_stats_saved['train']['win_rate']:.6f}"
                          f"_tstw{respect_stats_saved['test']['win_rate']:.6f}")
    abs_path = os.path.abspath(os.path.join(output_dir, f"sti__{_str_partname}__{datetime.now().strftime('%Y%m%d_%H%M%S')}__.json"))
    model_path = ("\\\\?\\" + abs_path) if os.name == "nt" else abs_path
    with open(model_path, 'w') as f:
        def json_serial(obj):
            if hasattr(obj, 'isoformat'):
                return obj.isoformat()
            raise TypeError(f"Type {type(obj)} non sérialisable")
        json.dump(model_to_save, f, indent=4, default=json_serial)
    print(f"\n💾 Best parameters successfully saved to {model_path}")

    return {"study": study, "best_params": best_params, "full_stats": full_stats, "model_path": model_path, "model_to_save": model_to_save, "train_stats": train_stats, "test_stats": test_stats}


# ----------------------------------------------------------------------------
# Realtime Prediction Function
# ----------------------------------------------------------------------------
def realtime_from_df(df: pd.DataFrame, params: dict, _args, verbose: bool = False, model_metrics=None):
    """
    Cœur temps réel SUR UN DATAFRAME (dernière bougie close = décision).
    Partagé par realtime() (données live) et verify_realtime_parity() (préfixes
    historiques) — c'est ce partage qui rend la parité testable et exacte.

    Rejeu EXACT de la machine à états du backtest (flags allow_bull/allow_bear
    persistants + position unique + sorties sur flip opposé / temps), avec les
    mêmes signaux CONFIRMÉS (min_trend_bars) que le backtest.

    Actions : "enter" / "exit" (+ "reenter" éventuel) / "hold" / "none".
    Différences volontaires vs backtest (mode live) :
      - pas de sortie forcée "end_of_data" sur la dernière bougie ;
      - entrée permise sur la dernière bougie (les données live continuent).

    NEW : chaque dict retourné contient aussi la tendance COURANTE :
      - "trend"      : "bull" (ligne ST verte) / "bear" (ligne ST rouge) / "none".
                       Source = signal_direction (tendance CONFIRMÉE), exactement
                       celle qui colore la ligne verte/rouge sur les graphiques.
      - "trend_bars" : nombre de barres depuis le début de cette tendance
                       (= trend_age ; >= min_trend_bars si le filtre est actif).
      - "min-trend-bars" : valeur du filtre min_trend_bars, ajoutée uniquement
                       si disponible dans les paramètres (modèles v3 ; absente
                       pour les modèles v2 qui ne définissent pas ce paramètre).

    NEW v3.1 : chaque dict retourné contient AUSSI les métriques du modèle
    sauvegardé (dict plat passé via `model_metrics`, voir extract_model_metrics()) :
      - "train_winrate" / "train_density" : win rate & densité IN-SAMPLE ;
      - "test_winrate"  / "test_density"  : win rate & densité OUT-OF-SAMPLE.
    Si `model_metrics` est absent (appel direct sans modèle), valeurs 0.0.
    """
    # NEW v3.1 : métriques train/test du modèle, présentes dans TOUS les dict retournés.
    _mm = model_metrics or {}
    metrics_info = {
        "train_winrate": float(_mm.get("train_winrate", 0.0) or 0.0),
        "train_density": float(_mm.get("train_density", 0.0) or 0.0),
        "test_winrate": float(_mm.get("test_winrate", 0.0) or 0.0),
        "test_density": float(_mm.get("test_density", 0.0) or 0.0),
    }

    df = prepare_df(df)
    if len(df) < 2:
        out = {"action": "none", "reason": "insufficient_history", "trend": "none", "trend_bars": 0, **metrics_info}
        if "min_trend_bars" in (params or {}):
            out["min-trend-bars"] = int((params or {}).get("min_trend_bars") or 0)
        return out

    timeframe_name, bars_per_year, seconds_per_bar = detect_timeframe(df)

    p = {**default_params(), **(params or {})}
    mtb = int(p.get("min_trend_bars", 0) or 0)
    mtb_available = "min_trend_bars" in (params or {})
    warmup = compute_warmup(timeframe_name, bars_per_year, p)  # source unique partagée backtest/live
    feat = build_backtest_frame(df, p, bars_per_year)
    n = len(feat)

    if n < warmup:
        if verbose:
            print(f"⚠️ Attention: Seulement {n} bougies fournies. Il en faudrait au moins {warmup} "
                  f"(warmup identique au backtest). Aucun signal fiable possible.")
        # NEW : feat est déjà calculé => on rapporte quand même la tendance affichée
        # (ligne verte/rouge) et son âge, même si l'historique est insuffisant pour trader.
        _lb = feat.iloc[-1]
        _sd = int(_lb["signal_direction"])
        _ta = int(_lb["trend_age"])
        _label = "bull" if _sd == 1 else ("bear" if _sd == -1 else "none")
        out = {"action": "none", "reason": "insufficient_history", "trend": _label, "trend_bars": _ta, **metrics_info}
        if mtb_available:
            out["min-trend-bars"] = mtb
        return out

    last_bar = feat.iloc[-1]
    if pd.isna(last_bar["SuperTrend"]) or int(last_bar["Direction"]) == 0:
        print("❌ Erreur: Indicateurs critiques (SuperTrend/Direction) indisponibles. Arrêt de la prédiction.")
        return None

    spot = float(last_bar["Close"])
    st = float(last_bar["SuperTrend"])
    direction = int(last_bar["Direction"])
    sig_direction = int(last_bar["signal_direction"])
    trend_age = int(last_bar["trend_age"])
    pend_dir = int(last_bar["trend_pending_dir"])
    pend_cnt = int(last_bar["trend_pending_count"])
    rsi = float(last_bar["rsi"]) if pd.notna(last_bar["rsi"]) else 50.0
    iv = float(last_bar["iv"]) if pd.notna(last_bar["iv"]) else 0.20
    sigma = iv if (np.isfinite(iv) and iv > 0.0) else 0.20

    # Tendance courante (celle de la ligne ST verte/rouge du graphique) + son âge.
    # "bull" = ligne verte, "bear" = ligne rouge, "none" = aucune tendance confirmée.
    trend_label = "bull" if sig_direction == 1 else ("bear" if sig_direction == -1 else "none")
    trend_info = {"trend": trend_label, "trend_bars": int(trend_age)}
    if mtb_available:
        trend_info["min-trend-bars"] = mtb

    if verbose:
        print("\n" + "=" * 60)
        print(f"🔮 REALTIME PREDICTION & SITUATION ANALYSIS ({timeframe_name.upper()})")
        print("=" * 60)
        date_str = last_bar.name.strftime('%Y-%m-%d %H:%M') if hasattr(last_bar.name, 'strftime') else str(last_bar.name)
        print(f"📅 Last closed bar    : {date_str}")
        print(f"💰 Current Spot Price : {spot:.2f}")
        print(f"📈 SuperTrend Value   : {st:.2f}")
        print(f"🧭 Raw Direction      : {'BULLISH 🟢' if direction == 1 else 'BEARISH 🔴'}")
        sig_txt = 'BULLISH 🟢' if sig_direction == 1 else ('BEARISH 🔴' if sig_direction == -1 else '— (aucune tendance confirmée)')
        print(f"✅ Signal Direction   : {sig_txt}  (trend age: {trend_age} bars)")
        if mtb > 1:
            print(f"🔒 Min trend filter   : {mtb} bars (toute tendance acceptée dure >= {mtb} barres)")
            if pend_dir != 0:
                print(f"⏳ Pending flip       : {'BULL' if pend_dir == 1 else 'BEAR'} {pend_cnt}/{mtb} barres — pas encore confirmé")
        print(f"⚡ Current RSI        : {rsi:.2f}")
        print(f"🌊 Current IV (Scaled): {sigma:.2%}")
        if model_metrics:
            print(f"📚 Model stats        : TRAIN wr={metrics_info['train_winrate']:.2%} den={metrics_info['train_density']:.2%} | "
                  f"TEST wr={metrics_info['test_winrate']:.2%} den={metrics_info['test_density']:.2%}")

    dates = feat.index
    close = feat["Close"].astype(float).to_numpy()
    st_line = feat["SuperTrend"].astype(float).to_numpy()
    atr = feat["ATR"].astype(float).to_numpy()
    iv_arr = feat["iv"].astype(float).to_numpy()
    sig_bull = feat["signal_bull_flip"].astype(bool).to_numpy()
    sig_bear = feat["signal_bear_flip"].astype(bool).to_numpy()
    trend_age_arr = feat["trend_age"].astype(int).to_numpy()
    bull_f = feat["bull_filters"].astype(bool).to_numpy()
    bear_f = feat["bear_filters"].astype(bool).to_numpy()

    dte = int(p["dte"])
    _strike_step = getattr(_args, "strike_step", 5.0)
    _risk_free_rate = getattr(_args, "risk_free_rate", 0.035)
    _dividend_yield = getattr(_args, "dividend_yield", 0.013)
    _cost_per_spread = getattr(_args, "cost_per_spread", 0.5)
    _contract_multiplier = getattr(_args, "contract_multiplier", 100)
    width = max(float(p["spread_width"]), _strike_step)
    exit_days = max(1, int(round(dte * float(p["exit_fraction"]))))

    def try_open(side: str, i: int):
        # Miroir EXACT de open_position() du backtest.
        spot_i = close[i];
        atr_i = atr[i];
        st_i = st_line[i];
        sig = iv_arr[i]
        if not (np.isfinite(spot_i) and np.isfinite(atr_i) and np.isfinite(st_i) and atr_i > 0.0):
            return None
        if not np.isfinite(sig) or sig <= 0.0: sig = 0.20
        min_otm = max(_strike_step, float(p["otm_buffer_atr"]) * atr_i)
        t_entry = dte / 365.0
        if side == "bull_put":
            raw_strike = st_i + float(p["strike_offset_atr"]) * atr_i
            short_strike = round_strike(min(raw_strike, spot_i - min_otm), _strike_step)
            long_strike = round_strike(short_strike - width, _strike_step)
            if long_strike <= 0.0 or short_strike <= long_strike or short_strike >= spot_i: return None
            short_price = bs_price(spot_i, short_strike, t_entry, _risk_free_rate, _dividend_yield, sig, "put")
            long_price = bs_price(spot_i, long_strike, t_entry, _risk_free_rate, _dividend_yield, sig, "put")
        else:
            raw_strike = st_i - float(p["strike_offset_atr"]) * atr_i
            short_strike = round_strike(max(raw_strike, spot_i + min_otm), _strike_step)
            long_strike = round_strike(short_strike + width, _strike_step)
            if short_strike <= 0.0 or long_strike <= short_strike or short_strike <= spot_i: return None
            short_price = bs_price(spot_i, short_strike, t_entry, _risk_free_rate, _dividend_yield, sig, "call")
            long_price = bs_price(spot_i, long_strike, t_entry, _risk_free_rate, _dividend_yield, sig, "call")
        credit = float(short_price - long_price)
        if credit <= 0.0: return None
        max_loss = abs(float(short_strike - long_strike)) - credit
        if max_loss <= 0.0: return None
        if credit / max_loss < float(p["min_credit_ratio"]): return None
        return {
            "side": side, "entry_idx": i, "entry_date": dates[i], "dte": dte,
            "exit_days": exit_days, "short_strike": float(short_strike),
            "long_strike": float(long_strike), "credit": credit, "max_loss": max_loss,
            "trend_age_at_entry": int(trend_age_arr[i]),
        }

    # ---- Rejeu de la boucle du backtest (flags persistants + position unique). ----
    position = None
    allow_bull = False
    allow_bear = False
    opened_at = None
    last_exit = None
    for i in range(warmup, n):
        if sig_bull[i]:
            allow_bull = True
            allow_bear = False
        elif sig_bear[i]:
            allow_bear = True
            allow_bull = False

        if position is not None:
            elapsed_cal_days = (dates[i] - position["entry_date"]).days
            opposite_signal = ((position["side"] == "bull_put" and sig_bear[i]) or
                               (position["side"] == "bear_call" and sig_bull[i]))
            time_exit = elapsed_cal_days >= position["exit_days"]
            if opposite_signal or time_exit:
                last_exit = {"exit_idx": i, "exit_date": dates[i],
                             "reason": "opposite_signal" if opposite_signal else "time_exit",
                             **position}
                position = None

        if position is None:
            if allow_bull and bull_f[i]:
                position = try_open("bull_put", i)
                if position is not None:
                    allow_bull = False
                    opened_at = i
            elif allow_bear and bear_f[i]:
                position = try_open("bear_call", i)
                if position is not None:
                    allow_bear = False
                    opened_at = i

    # ---- Décision sur la dernière bougie ----
    # 1) EXIT sur la dernière bougie (prioritaire ; peut inclure une réentrée).
    if last_exit is not None and last_exit["exit_idx"] == n - 1:
        elapsed_cal_days = (dates[-1] - last_exit["entry_date"]).days
        remaining_cal_days = max(0, last_exit["dte"] - elapsed_cal_days)
        sig = iv_arr[-1]
        sig = sig if (np.isfinite(sig) and sig > 0.0) else 0.20
        exit_value = credit_spread_value(last_exit["side"], close[-1], last_exit["short_strike"], last_exit["long_strike"], remaining_cal_days / 365.0, sig, _risk_free_rate, _dividend_yield)
        pnl = last_exit["credit"] - exit_value - _cost_per_spread

        if last_exit["reason"] == "opposite_signal":
            entry_spot = close[last_exit["entry_idx"]]
            favorable_move = (last_exit["side"] == "bull_put" and close[-1] > entry_spot) or \
                             (last_exit["side"] == "bear_call" and close[-1] < entry_spot)
            if favorable_move and pnl < 0.0:
                pnl = abs(pnl)
                exit_value = last_exit["credit"] - _cost_per_spread - pnl
                if exit_value < 0.0:
                    exit_value = 0.0
                    pnl = last_exit["credit"] - _cost_per_spread

        roi = pnl / last_exit["max_loss"] if last_exit["max_loss"] > 0.0 else 0.0
        out = {"action": "exit", "exit_value": exit_value, "pnl": pnl, "roi": roi,
               "days_held_cal": elapsed_cal_days, **last_exit, **trend_info, **metrics_info}
        if position is not None and opened_at == n - 1:
            out["reenter"] = position
        if verbose:
            print(f"\n🚪 EXIT — FERMER la position {out['side'].upper().replace('_', ' ')} ouverte le "
                  f"{out['entry_date'].date()} ({out['short_strike']:.0f}/{out['long_strike']:.0f})")
            print(f"   Raison           : {out['reason']} | durée {elapsed_cal_days} j cal.")
            print(f"   Crédit initial   : {out['credit']:.2f} pts | Valeur de fermeture estimée : {exit_value:.2f} pts")
            print(f"   PnL réalisé est. : {pnl:+.2f} pts (${pnl * _contract_multiplier:+,.0f})")
            if "reenter" in out:
                re = out["reenter"]
                print(f"   ➕ RÉENTRÉE au même close : {re['side'].upper().replace('_', ' ')} "
                      f"{re['short_strike']:.0f}/{re['long_strike']:.0f} "
                      f"(crédit est. {re['credit']:.2f} pts) — fermer l'ancien AVANT d'ouvrir le nouveau.")
            print("=" * 60)
        return out

    # 2) Nouvelle entrée sur la dernière bougie.
    if position is not None and opened_at == n - 1:
        if verbose:
            print(f"\n🚨 ✅ SIGNAL VALIDÉ ET PRÊT À L'EXÉCUTION: {position['side'].upper().replace('_', ' ')} SPREAD")
            print(f"   (entrée au close de la dernière bougie, comme le backtest)")
            print(f"  🎯 Short Strike     : {position['short_strike']:.2f}")
            print(f"  🛡️ Long Strike      : {position['long_strike']:.2f}")
            print(f"  📏 Spread Width     : {abs(position['short_strike'] - position['long_strike']):.2f} pts")
            print(f"  💵 Est. Credit      : {position['credit']:.2f} pts (${position['credit'] * _contract_multiplier:,.0f})")
            print(f"  ⚠️ Max Loss         : {position['max_loss']:.2f} pts (${position['max_loss'] * _contract_multiplier:,.0f})")
            print(f"  📈 Return on Risk   : {(position['credit'] / position['max_loss']) * 100:.2f}%")
            print(f"  ⏳ Target DTE       : {dte} calendar days")
            print(f"  🏁 Exit Target      : {exit_days} calendar days (ou flip opposé confirmé)")
            print(f"  📏 Trend age        : {position['trend_age_at_entry']} barres" + (f" (min requis: {mtb})" if mtb > 1 else ""))
            print("=" * 60)
        return {"action": "enter", **position, **trend_info, **metrics_info}

    # 3) Position simulée toujours ouverte.
    if position is not None:
        elapsed_cal_days = (dates[-1] - position["entry_date"]).days
        remaining_cal_days = max(0, position["dte"] - elapsed_cal_days)
        sig = iv_arr[-1]
        sig = sig if (np.isfinite(sig) and sig > 0.0) else 0.20
        exit_value = credit_spread_value(position["side"], close[-1], position["short_strike"], position["long_strike"], remaining_cal_days / 365.0, sig, _risk_free_rate, _dividend_yield)
        unrealized_pnl = position["credit"] - exit_value - _cost_per_spread
        if verbose:
            print(f"\n✋ HOLD: position simulée {position['side'].upper().replace('_', ' ')} ouverte le "
                  f"{position['entry_date'].date()} ({position['short_strike']:.0f}/{position['long_strike']:.0f})")
            print(f"  💵 Crédit initial   : {position['credit']:.2f} pts | Valeur actuelle : {exit_value:.2f} pts")
            print(f"  📊 PnL latent       : {unrealized_pnl:+.2f} pts (${unrealized_pnl * _contract_multiplier:+,.0f})")
            print(f"  🏁 Sortie temps dans {max(0, position['exit_days'] - elapsed_cal_days)} j cal. (ou flip opposé confirmé)")
            print("  ℹ️ Le backtest n'ouvrirait PAS de nouvelle position ici (position déjà ouverte).")
            print("=" * 60)
        return {"action": "hold", "days_held": elapsed_cal_days, "exit_value": exit_value,
                "unrealized_pnl": unrealized_pnl, **position, **trend_info, **metrics_info}

    # 4) Aucun setup.
    if verbose:
        print("\n⚠️ NO ACTION: pas de setup actif (aucun flip confirmé en attente, filtres non satisfaits, ou spread rejeté).")
        print(f"   état: allow_bull={allow_bull}, allow_bear={allow_bear}, "
              f"bull_filters={bool(bull_f[-1])}, bear_filters={bool(bear_f[-1])}")
        if mtb > 1 and pend_dir != 0:
            print(f"   ⏳ flip {'BULL' if pend_dir == 1 else 'BEAR'} en cours de confirmation : {pend_cnt}/{mtb} barres.")
        print("=" * 60)
    return {"action": "none", "allow_bull": allow_bull, "allow_bear": allow_bear,
            "bull_filters": bool(bull_f[-1]), "bear_filters": bool(bear_f[-1]),
            "trend_pending_dir": pend_dir, "trend_pending_count": pend_cnt, **trend_info, **metrics_info}


def realtime(filepath: str, current_args=None, prefetched_df=None):
    """
    Wrapper live : charge le modèle + les données du factory, puis délègue au
    cœur realtime_from_df() (partagé avec le test de parité).
    NEW v3.1 : transmet les métriques train/test du modèle (train_winrate,
    train_density, test_winrate, test_density) au dict retourné.
    """
    loaded = load_model(filepath)
    if loaded is None:  # fichier absent -> sortie propre (pas de crash d'unpack)
        return None
    best_params, _args, command_line, model = loaded
    model_metrics = extract_model_metrics(model)
    verbose = getattr(current_args, "verbose", False)
    if prefetched_df is None:
        data = factory_load_data(_dataset_id=_args.dataset_id, _ticker=_args.ticker, _args={"remove_multi_index": True, "realtime": True})
    else:
        data = prefetched_df.copy()
    df = prepare_df(data)
    if getattr(current_args, "clip_n", 0) > 0:
        df = df.iloc[0:-current_args.clip_n].copy()

    if current_args is not None:
        strict = ["ticker", "dataset_id", "strike_step", "contract_multiplier", "risk_free_rate", "dividend_yield"]
        for key in strict:
            got = getattr(_args, key, None)
            want = getattr(current_args, key, None)
            if want is not None and got is not None and got != want:
                raise ValueError(
                    f"Model/run mismatch on --{key.replace('_', '-')}: "
                    f"model was trained with {got!r}, current run uses {want!r}. "
                    f"Refusing to generate signals with a mismatched model."
                )

    if verbose: print(f"Command Line: {command_line}")
    return realtime_from_df(df, best_params, _args, verbose=verbose, model_metrics=model_metrics)


# ----------------------------------------------------------------------------
# Diagnostic : parité realtime <-> backtest
# ----------------------------------------------------------------------------
def verify_realtime_parity(df: pd.DataFrame, filepath: str, step: int = 1, current_args=None) -> dict:
    """
    Vérifie que realtime_from_df() reproduit EXACTEMENT le backtest, entrées ET sorties.
    Principe (causal) : un signal sur la bougie t est correct si et seulement si
    le backtest, sur l'historique complet, agit en t.

    - Entrée attendue  : action "enter" OU "exit" avec "reenter" (flip + réentrée).
    - Sortie attendue  : action "exit" (time_exit / opposite_signal), hors
      "end_of_data" (le live ne force pas de sortie sur la dernière bougie).

    v3 : appelle realtime_from_df() sur des préfixes du MÊME DataFrame (la v2
    appelait realtime() avec une signature invalide). Peut être long sur de gros
    datasets intraday -> augmenter `step`.
    """
    loaded = load_model(filepath)
    assert loaded is not None
    params, _args, command_line, model = loaded
    model_metrics = extract_model_metrics(model)

    if current_args is not None:
        strict = ["ticker", "dataset_id", "strike_step", "contract_multiplier", "risk_free_rate", "dividend_yield"]
        for key in strict:
            got = getattr(_args, key, None)
            want = getattr(current_args, key, None)
            if want is not None and got is not None and got != want:
                raise ValueError(
                    f"Model/run mismatch on --{key.replace('_', '-')}: "
                    f"model was trained with {got!r}, current run uses {want!r}. "
                    f"Refusing to generate signals with a mismatched model."
                )

    df = prepare_df(df)

    stats = backtest_credit_spreads(df=df, params=params, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    entries = {int(df.index.get_loc(t["entry_date"])): t for t in stats["trades"]}
    exits = {int(df.index.get_loc(t["exit_date"])): t for t in stats["trades"]
             if t["reason"] != "end_of_data"}

    print("\n" + "=" * 80)
    print("🧪 VÉRIFICATION DE PARITÉ REALTIME <-> BACKTEST (entrées ET sorties)")
    print("=" * 80)
    print(f"Model: {filepath}")
    print(f"Backtest: {stats['n_trades']} trades | step={step} | {len(df)} bougies")

    n_checked = 0
    n_entry_mism = 0
    n_exit_mism = 0
    mismatches = []
    for t in range(100, len(df) - 1, max(1, int(step))):
        r = realtime_from_df(df.iloc[:t + 1], params, _args, verbose=False, model_metrics=model_metrics)
        n_checked += 1

        # --- Entrée : 'enter' OU 'exit' avec 'reenter' ---
        exp_entry = entries.get(t)
        if r is not None and r.get("action") == "exit" and "reenter" in r:
            got_enter = True
            payload = r["reenter"]
        elif r is not None and r.get("action") == "enter":
            got_enter = True
            payload = r
        else:
            got_enter = False
            payload = None
        ok_entry = got_enter == (exp_entry is not None)
        if ok_entry and exp_entry is not None:
            ok_entry = (payload["side"] == exp_entry["side"]
                        and abs(payload["short_strike"] - exp_entry["short_strike"]) < 1e-9
                        and abs(payload["long_strike"] - exp_entry["long_strike"]) < 1e-9
                        and abs(payload["credit"] - exp_entry["credit"]) < 1e-9)

        # --- Sortie ---
        exp_exit = exits.get(t)
        got_exit = r is not None and r.get("action") == "exit"
        ok_exit = got_exit == (exp_exit is not None)
        if ok_exit and exp_exit is not None:
            ok_exit = (r["side"] == exp_exit["side"]
                       and abs(r["short_strike"] - exp_exit["short_strike"]) < 1e-9
                       and abs(r["long_strike"] - exp_exit["long_strike"]) < 1e-9
                       and r.get("reason") == exp_exit["reason"]
                       and abs(r.get("exit_value", float("nan")) - exp_exit["exit_value"]) < 1e-9)

        if not ok_entry: n_entry_mism += 1
        if not ok_exit: n_exit_mism += 1
        if not (ok_entry and ok_exit):
            mismatches.append({
                "idx": t, "date": str(df.index[t]),
                "entry_expected": exp_entry["side"] if exp_entry else "none",
                "entry_got": payload["side"] if got_enter else "none",
                "exit_expected": exp_exit["reason"] if exp_exit else "none",
                "exit_got": r.get("reason") if got_exit else "none",
                "ok_entry": ok_entry, "ok_exit": ok_exit,
            })

    print(f"Endpoints vérifiés : {n_checked}")
    print(f"Mismatches entrées : {n_entry_mism} | sorties : {n_exit_mism} | total : {len(mismatches)}")
    if mismatches:
        print("⚠️ Premiers écarts :")
        for m in mismatches[:10]:
            print(f"   idx {m['idx']} ({m['date']}) | entry backtest={m['entry_expected']} got={m['entry_got']} "
                  f"| exit backtest={m['exit_expected']} got={m['exit_got']}")
    else:
        print("✅ PARITÉ PARFAITE : entrées (side/strikes/crédit) ET sorties (reason/exit_value) identiques.")
    print("=" * 80)
    return {"n_checked": n_checked, "n_mismatch": len(mismatches),
            "n_entry_mismatch": n_entry_mism, "n_exit_mismatch": n_exit_mism,
            "mismatches": mismatches}


# ----------------------------------------------------------------------------
# Mode "ploty" : visualisation du dataset complet avec un modèle sauvegardé
# ----------------------------------------------------------------------------
def ploty(df: pd.DataFrame, filepath: str, current_args=None):
    """
    Charge le modèle JSON (--filepath), rejoue le backtest sur le dataset ENTIER
    avec les paramètres de stratégie ET les hypothèses de marché sauvegardés,
    puis affiche tous les trades/signaux exactement comme le graphique du test
    set après optimisation (rectangles de spread, strikes, entrées/sorties).
    """
    loaded = load_model(filepath)
    if loaded is None:
        return None
    best_params, _args, command_line, _ = loaded

    if current_args is not None:
        strict = ["ticker", "dataset_id", "strike_step", "contract_multiplier", "risk_free_rate", "dividend_yield"]
        for key in strict:
            got = getattr(_args, key, None)
            want = getattr(current_args, key, None)
            if want is not None and got is not None and got != want:
                raise ValueError(
                    f"Model/run mismatch on --{key.replace('_', '-')}: "
                    f"model was trained with {got!r}, current run uses {want!r}. "
                    f"Refusing to plot signals with a mismatched model."
                )

    print(f"Command Line: {command_line}")

    df = prepare_df(df)
    if len(df) < 80:
        print("Not enough data to plot (< 80 bars).")
        return None

    timeframe_name, bars_per_year, seconds_per_bar = detect_timeframe(df)
    p = {**default_params(), **best_params}

    full_stats = backtest_credit_spreads(df=df, params=p, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    print(f"📊 Plotting FULL dataset: {len(df)} bars | {df.index[0]} :: {df.index[-1]} | timeframe={timeframe_name}")
    print_stats("Full Dataset (saved model)", full_stats, getattr(_args, "contract_multiplier", 100))

    raw_dir = supertrend(df, period=int(p["st_period"]), multiplier=float(p["st_multiplier"]))["Direction"].to_numpy()
    print_trend_stats("FULL — RAW SuperTrend trend lengths (saved model)", raw_dir, int(p.get("min_trend_bars", 0) or 0))

    plot_test_trades(df, full_stats["trades"], p, ticker=_args.ticker, timeframe_name=timeframe_name, set_name="Full Dataset")
    return full_stats


# ----------------------------------------------------------------------------
# Mode "staty" : win_rate / density par année avec un modèle sauvegardé
# ----------------------------------------------------------------------------
def staty(df: pd.DataFrame, filepath: str, current_args=None):
    """
    Charge le modèle JSON (--filepath), rejoue le backtest sur le dataset ENTIER
    avec les paramètres de stratégie ET les hypothèses de marché sauvegardés,
    puis affiche win_rate / density par année civile (année de l'entry_date).

    Définitions (identiques au global, appliquées par année) :
      - win_rate(année) = trades gagnants (pnl > 0) / trades entrés dans l'année ;
      - density(année)  = trades entrés dans l'année / bougies de l'année.
    """
    loaded = load_model(filepath)
    if loaded is None:
        return None
    best_params, _args, command_line, _ = loaded

    if current_args is not None:
        strict = ["ticker", "dataset_id", "strike_step", "contract_multiplier", "risk_free_rate", "dividend_yield"]
        for key in strict:
            got = getattr(_args, key, None)
            want = getattr(current_args, key, None)
            if want is not None and got is not None and got != want:
                raise ValueError(
                    f"Model/run mismatch on --{key.replace('_', '-')}: "
                    f"model was trained with {got!r}, current run uses {want!r}. "
                    f"Refusing to compute stats with a mismatched model."
                )

    print(f"Command Line: {command_line}")

    df = prepare_df(df)
    if len(df) < 80:
        print("Not enough data for stats (< 80 bars).")
        return None

    p = {**default_params(), **best_params}
    full_stats = backtest_credit_spreads(df=df, params=p, risk_free=getattr(_args, "risk_free_rate", 0.035), div_yield=getattr(_args, "dividend_yield", 0.013), strike_step=getattr(_args, "strike_step", 5.0), cost_per_spread=getattr(_args, "cost_per_spread", 0.5))
    trades = full_stats["trades"]

    raw_dir = supertrend(df, period=int(p["st_period"]), multiplier=float(p["st_multiplier"]))["Direction"].to_numpy()
    print_trend_stats("FULL — RAW SuperTrend trend lengths (saved model)", raw_dir, int(p.get("min_trend_bars", 0) or 0))

    # Bougies par année civile + trades groupés par année d'ENTRÉE.
    bars_by_year = df.groupby(df.index.year).size()
    trades_by_year = {}
    for t in trades:
        trades_by_year.setdefault(int(pd.Timestamp(t["entry_date"]).year), []).append(t)

    yearly = []
    for year in sorted(bars_by_year.index):
        year_trades = trades_by_year.get(int(year), [])
        n = len(year_trades)
        wins = sum(1 for t in year_trades if t["pnl"] > 0.0)
        n_bars = int(bars_by_year.loc[year])
        yearly.append({
            "year": int(year), "n_bars": n_bars, "n_trades": n, "wins": wins,
            "win_rate": wins / n if n > 0 else 0.0,
            "density": n / n_bars if n_bars > 0 else 0.0,
        })

    total_wins = sum(r["wins"] for r in yearly)
    print("\n" + "=" * 62)
    print(f"📅 STATY — WIN RATE / DENSITY PAR ANNÉE ({getattr(_args, 'ticker', '?')}) {filepath}")
    print("=" * 62)
    print(f"{'Année':<8}{'Bougies':>9}{'Trades':>8}{'Wins':>6}{'Win Rate':>11}{'Density':>11}")
    print("-" * 62)
    for row in yearly:
        print(f"{row['year']:<8}{row['n_bars']:>9}{row['n_trades']:>8}{row['wins']:>6}"
              f"{row['win_rate']:>10.2%}{row['density']:>11.2%}")
    print("-" * 62)
    print(f"{'ALL':<8}{len(df):>9}{full_stats['n_trades']:>8}{total_wins:>6}"
          f"{full_stats['win_rate']:>10.2%}{full_stats['density']:>11.2%}")
    print("=" * 62)

    return {"yearly": yearly, "full_stats": full_stats}


# ----------------------------------------------------------------------------
# Main / charting
# ----------------------------------------------------------------------------
def parse_args():
    """
    Parse les arguments de la ligne de commande pour configurer l'exécution du script.
    """
    parser = argparse.ArgumentParser(
        description="Backtest et optimisation de stratégies Credit Spreads sur indices/options.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Groupe 1: Mode d'exécution ---
    mode_group = parser.add_argument_group("Mode d'exécution")
    mode_exclusive = mode_group.add_mutually_exclusive_group(required=True)
    mode_exclusive.add_argument(
        "--optimize",
        action="store_true",
        help="Lance l'optimisation Optuna sur l'ensemble d'entraînement et sauvegarde le meilleur modèle."
    )
    mode_exclusive.add_argument(
        "--realtime",
        action="store_true",
        help="Lance une prédiction en temps réel en utilisant le modèle sauvegardé dans --filepath."
    )
    mode_exclusive.add_argument(
        "--default",
        action="store_true",
        help="Mode visualisation simple : affiche le SuperTrend et les dernières chandelles sans lancer d'optimisation."
    )
    mode_exclusive.add_argument(
        "--verify-parity",
        action="store_true",
        help="Diagnostic : vérifie que realtime() reproduit exactement les entrées ET sorties du backtest sur chaque bougie."
    )
    mode_exclusive.add_argument(
        "--ploty",
        action="store_true",
        help="Charge le modèle depuis --filepath, rejoue le backtest sur le dataset ENTIER et affiche tous les trades/signaux (même graphique que le test set après optimisation)."
    )
    mode_exclusive.add_argument(
        "--staty",
        action="store_true",
        help="Charge le modèle depuis --filepath, rejoue le backtest sur le dataset ENTIER et affiche win_rate / density par année."
    )

    # --- Groupe 2: Paramètres de données ---
    data_group = parser.add_argument_group("Paramètres de données")
    data_group.add_argument(
        "--ticker",
        type=str,
        default="^GSPC",
        help="Symbole du sous-jacent (ex: ^GSPC pour S&P 500, AAPL, SPY)."
    )
    data_group.add_argument(
        "--dataset-id",
        type=str,
        default="day",
        help="Identifiant du timeframe/dataset à charger depuis le factory (ex: day, hour, 5minute, week)."
    )
    data_group.add_argument(
        "--filepath",
        type=str,
        default="best_model.json",
        help="Chemin vers le fichier JSON du modèle optimisé (chargement en --realtime / --verify-parity / --ploty / --staty)."
    )
    data_group.add_argument(
        "--clip-n",
        type=int,
        default=0,
        help="Nombre de chandelles à retirer à la fin du dataset (utile pour simuler un décalage en temps réel). 0 = aucun retrait."
    )
    data_group.add_argument(
        "--trim-start-n",
        type=int,
        default=6464,
        help="Nombre de chandelles à retirer au début du dataset (utile pour simuler un historique initial manquant). 0 = aucun retrait."
    )
    data_group.add_argument(
        "--output-dir",
        type=str,
        default="super_trend_indicator__models",
        help="Répertoire de sauvegarde des modèles optimisés."
    )

    # --- Groupe 3: Paramètres d'optimisation (Optuna) ---
    opt_group = parser.add_argument_group("Paramètres d'optimisation (Optuna)")
    opt_group.add_argument(
        "--st-multiplier",
        type=float,
        nargs=2,
        default=(2.0, 2.0),
        metavar=('VAL1', 'VAL2'),
        help="Bornes [min max] du multiplicateur SuperTrend explorées par Optuna."
    )
    opt_group.add_argument(
        "--dte",
        type=int,
        nargs=2,
        default=(5, 21),
        metavar=('VAL1', 'VAL2'),
        help="Bornes [min max] du DTE (jours calendaires) explorées par Optuna."
    )
    opt_group.add_argument(
        "--rolling-function",
        type=str,
        choices=["walk-forward", "tscv", "min-trend", "trend-respect"],
        default="tscv",
        help="Fonction objectif pour Optuna : 'walk-forward' (fenêtres glissantes), 'tscv' (TimeSeriesSplit), "
             "'min-trend' (TSCV + contrainte DURE de longueur minimale des tendances — requiert --min-trend-bars >= 2), "
             "ou 'trend-respect' (NEW : un WIN = une tendance dont la ligne ST est respectée par >= --trend-respect-frac "
             "de ses barres ; optimise st_period/st_multiplier ; --min-trend-bars optionnel)."
    )
    opt_group.add_argument(
        "--min-trend-bars",
        type=int,
        default=0,
        help="NEW v3 : longueur MINIMALE d'une tendance (en BARRES, bull ou bear ; 1 barre = 1 jour en timeframe day). "
             "0/1 = désactivé (comportement v2). Si >= 2 : un flip SuperTrend n'est confirmé qu'après N barres consécutives "
             "dans la nouvelle direction => toute tendance acceptée dure >= N barres (anti-tendances-parasites de 2 jours). "
             "Appliqué aux entrées ET aux sorties sur flip opposé, en backtest comme en realtime, et sauvegardé dans le modèle. "
             "Avec --rolling-function min-trend, sert aussi de seuil à la contrainte statistique dure sur les tendances brutes. "
             "Avec --rolling-function trend-respect (OPTIONNEL), les tendances évaluées sont les CONFIRMÉES (>= N barres)."
    )
    opt_group.add_argument(
        "--max-short-trend-frac",
        type=float,
        default=0.30,
        help="Mode 'min-trend' uniquement : fraction maximale tolérée de tendances BRUTES complètes plus courtes que "
             "--min-trend-bars (0.0 = aucune tolérance). Le trial est aussi rejeté si la médiane des longueurs de "
             "tendances brutes est < --min-trend-bars, ou s'il y a moins de 5 tendances complètes."
    )
    opt_group.add_argument(
        "--trend-respect-frac",
        type=float,
        default=0.90,
        help="Mode 'trend-respect' uniquement : fraction minimale des barres d'une tendance qui doivent RESPECTER la "
             "ligne SuperTrend pour que la tendance soit un WIN (défaut 0.90 = 90%%). Bull (ligne verte = support SOUS "
             "les prix) : barre respectée si Low >= ligne. Bear (ligne rouge = résistance AU-DESSUS des prix) : barre "
             "respectée si High <= ligne. Jugé sur la BARRE ENTIÈRE (High/Low) : le Close est toujours du bon côté "
             "par construction du SuperTrend, le critère serait sinon trivialement 100%%."
    )
    opt_group.add_argument(
        "--min-trends-per-fold",
        type=int,
        default=5,
        help="Mode 'trend-respect' uniquement : nombre minimal de tendances COMPLÈTES (se terminant dans la fenêtre "
             "de validation) par fold pour qu'un trial soit valide. Sinon le trial est rejeté (-1.0)."
    )
    opt_group.add_argument(
        "--n-optuna-trials",
        type=int,
        default=500,
        help="Nombre total de trials (essais) à lancer pendant l'optimisation Optuna."
    )
    opt_group.add_argument(
        "--train-test-split",
        type=float,
        default=0.80,
        help="Proportion des données allouée à l'entraînement (le reste sert au test Out-of-Sample). Valeur entre 0.0 et 1.0."
    )
    opt_group.add_argument(
        "--n-splits",
        type=int,
        default=5,
        help="Nombre de splits/folds pour la validation croisée temporelle (TSCV / min-trend / trend-respect) ou Walk-Forward."
    )
    opt_group.add_argument(
        "--min-trades-per-fold",
        type=int,
        default=12,
        help="Nombre minimum de trades requis par fold pour qu'un trial soit considéré valide. Pénalise les modèles trop peu actifs."
    )
    opt_group.add_argument(
        "--variance-penalty-factor",
        type=float,
        default=0.5,
        help="Poids de la pénalité sur l'écart-type des scores entre folds (stabilité)."
    )

    # --- Groupe 4: Paramètres de marché (hypothèses globales) ---
    market_group = parser.add_argument_group("Paramètres de marché (hypothèses globales)")
    market_group.add_argument(
        "--risk-free-rate",
        type=float,
        default=0.035,
        help="Taux sans risque annualisé utilisé dans le pricing Black-Scholes (ex: 0.035 pour 3.5%%)."
    )
    market_group.add_argument(
        "--dividend-yield",
        type=float,
        default=0.013,
        help="Rendement en dividende annualisé du sous-jacent (ex: 0.013 pour 1.3%% sur le SPX)."
    )
    market_group.add_argument(
        "--contract-multiplier",
        type=float,
        default=100.,
        help="Multiplicateur du contrat (valeur monétaire d'un point). Ex: 100 pour le SPX standard."
    )
    market_group.add_argument(
        "--strike-step",
        type=float,
        default=5.0,
        help="Espacement (granularité) entre les strikes disponibles sur le sous-jacent (ex: 5.0 pour le SPX)."
    )
    market_group.add_argument(
        "--cost-per-spread",
        type=float,
        default=0.5,
        help="Coût estimé par spread (slippage + commissions, en points). Augmentez pour forcer le modèle à surmonter les frais réels."
    )

    # --- Groupe 5: Paramètres généraux ---
    misc_group = parser.add_argument_group("Paramètres généraux")
    misc_group.add_argument("--plot", action="store_true", default=False, help="Après l'optimisation, affiche le graphique de l'ensemble de TEST.")
    misc_group.add_argument("--verbose", action="store_true", default=False, help="Affichage détaillé (notamment en --realtime).")

    return parser.parse_args()


def entry(args):
    """
    Point d'entrée principal du script. Parse les arguments et dispatche vers le mode choisi.
    """
    command_line = f"python " + " ".join(sys.argv)
    args.command_line = command_line
    trim_start_n = getattr(args, "trim_start_n", 6464)
    if getattr(args, "dataset_id", "day") != "day": assert 0 == trim_start_n

    if getattr(args, "optimize", False):
        data = factory_load_data(_dataset_id=args.dataset_id, _ticker=args.ticker, _args={"remove_multi_index": True, "use_fyahoo_if_required": True, "reduce_n": -trim_start_n})
        data = prepare_df(data)
        results_of_optimization = optimization(df=data, _args=args)
        return results_of_optimization

    elif getattr(args, "realtime", False) or "realtime" == getattr(args, "mode", None):
        results_of_realtime = realtime(filepath=args.filepath, current_args=args, prefetched_df=getattr(args, "prefetched_df", None))
        return results_of_realtime

    elif getattr(args, "verify_parity", False):
        data = factory_load_data(_dataset_id=args.dataset_id, _ticker=args.ticker, _args={"remove_multi_index": True, "realtime": True, "reduce_n": -trim_start_n})
        data = prepare_df(data)
        if args.clip_n > 0:
            data = data.iloc[0:-args.clip_n].copy()
        results_of_verify_parity = verify_realtime_parity(df=data, filepath=args.filepath, step=1, current_args=args)
        return results_of_verify_parity

    elif getattr(args, "ploty", False) or "ploty" == getattr(args, "mode", None):
        data = factory_load_data(_dataset_id=getattr(args, "dataset_id", "day"), _ticker=getattr(args, "ticker", "^GSPC"), _args={"remove_multi_index": True, "realtime": True})
        data = prepare_df(data)
        if getattr(args, "clip_n", 0) > 0:
            data = data.iloc[0:-args.clip_n].copy()
        if getattr(args, "trim_start_n", 0) > 0:
            data = data.iloc[args.trim_start_n:].copy()
        ploty(df=data, filepath=args.filepath, current_args=args)
        return None

    elif getattr(args, "staty", False) or "staty" == getattr(args, "mode", None):
        data = factory_load_data(_dataset_id=getattr(args, "dataset_id", "day"), _ticker=getattr(args, "ticker", "^GSPC"), _args={"remove_multi_index": True, "realtime": True})
        data = prepare_df(data)
        if getattr(args, "clip_n", 0) > 0:
            data = data.iloc[0:-args.clip_n].copy()
        if getattr(args, "trim_start_n", 0) > 0:
            data = data.iloc[args.trim_start_n:].copy()
        return staty(df=data, filepath=args.filepath, current_args=args)

    elif getattr(args, "default", False):
        # Mode visualisation simple
        _ticker = getattr(args, "ticker", "^GSPC")
        data = factory_load_data(_dataset_id=getattr(args, "dataset_id", "day"), _ticker=_ticker, _args={"remove_multi_index": True})
        data = prepare_df(data)

        # Détecter le timeframe
        timeframe_name, bars_per_year, seconds_per_bar = detect_timeframe(data)

        st_period, st_multiplier = 10, 3.0
        supertrend_result = supertrend(data, period=st_period, multiplier=st_multiplier)
        cols = ["Close", "ATR", "Upper Band", "Lower Band", "SuperTrend", "Direction"]
        print(f"\n--- Last 5 {timeframe_name} bars ---")
        print(supertrend_result[cols].tail(5).round(2))
        last = supertrend_result.iloc[-1]
        trend_str = "BULLISH 🟢" if last["Direction"] == 1 else "BEARISH 🔴"
        print(f"\n{_ticker} Current Trend ({timeframe_name}): {trend_str}")
        print(f"Close = {last['Close']:,.2f} | SuperTrend = {last['SuperTrend']:,.2f}")

        valid = supertrend_result[supertrend_result["Direction"] != 0]
        flips = valid[valid["Direction"] != valid["Direction"].shift(1)]
        if len(flips) > 0:
            print(f"Last Trend Flip: {flips.index[-1]} -> {'BULLISH 🟢' if flips['Direction'].iloc[-1] == 1 else 'BEARISH 🔴'}")

        # Plotting - adapter la période selon le timeframe
        if timeframe_name == "day":
            cutoff_date = supertrend_result.index[-1] - pd.Timedelta(days=365 * 3)
        elif timeframe_name == "week":
            cutoff_date = supertrend_result.index[-1] - pd.Timedelta(weeks=150)
        elif timeframe_name == "month":
            cutoff_date = supertrend_result.index[-1] - pd.Timedelta(days=365 * 5)
        elif timeframe_name == "hour":
            cutoff_date = supertrend_result.index[-1] - pd.Timedelta(days=30)
        else:  # intraday
            cutoff_date = supertrend_result.index[-1] - pd.Timedelta(days=10)

        plot_df = supertrend_result[supertrend_result.index >= cutoff_date].copy()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=plot_df.index, y=plot_df["Close"], mode="lines", name="Close Price", line=dict(color="gray", width=1.5)))
        st_bullish = plot_df["SuperTrend"].where(plot_df["Direction"] == 1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=st_bullish, mode="lines", name="SuperTrend (Bullish)", line=dict(color="#00CC96", width=2.5)))
        st_bearish = plot_df["SuperTrend"].where(plot_df["Direction"] == -1)
        fig.add_trace(go.Scatter(x=plot_df.index, y=st_bearish, mode="lines", name="SuperTrend (Bearish)", line=dict(color="#EF553B", width=2.5)))

        # Configuration du zoom : dragmode="zoom" permet la sélection rectangulaire à la souris
        fig.update_layout(
            title=f"{_ticker} {timeframe_name.capitalize()} — SuperTrend",
            template="plotly_dark",
            hovermode="x unified",
            hoverlabel=dict(
                font=dict(size=24, family="Arial"),
                bgcolor="rgba(0,0,0,0.9)",
                bordercolor="white",
                align="left",
            ),
            dragmode="zoom"
        )
        # Déverrouillage du zoom sur les axes X et Y (fixedrange=False)
        fig.update_xaxes(rangeslider_visible=True, fixedrange=False)
        fig.update_yaxes(fixedrange=False)

        # Activation du zoom à la molette sur les deux axes (scrollZoom="xy")
        fig.show(config={"scrollZoom": "xy", "displaylogo": False, "displayModeBar": True})

        return None

    return None


if __name__ == "__main__":
    args = parse_args()
    entry(args=args)