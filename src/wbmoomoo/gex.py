"""Gamma Exposure (GEX) + call/put wall via moomoo OpenD.

Le GEX est CALCULÉ à partir du gamma et de l'open interest de chaque strike
(snapshot des options). moomoo n'expose pas d'endpoint GEX dédié (ni la route
REST "option-gamma-exposure"); on agrège donc nous-mêmes les greeks.

Par défaut: SPY (proxy du SPX — l'indice SPX n'est pas streamé par moomoo, alors
que le spot SPY est disponible via snapshot), expiration 0DTE (aujourd'hui si
listée, sinon la plus proche à venir). Sous-jacent paramétrable via `underlying`.

Convention "dealer GEX", en $ par mouvement de 1% du sous-jacent:
    call_gex = +gamma_call * OI_call * mult * spot^2 * 0.01
    put_gex  = -gamma_put  * OI_put  * mult * spot^2 * 0.01
    net      = call_gex + put_gex ;  total_gex = somme(net)
Total > 0: dealers long gamma (amortissent les moves); < 0: short gamma (amplifient).
Call/put wall = strike de plus forte exposition gamma (gamma * OI) call / put.
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd

from moomoo import RET_OK

try:
    from .spread_trading import HOST, PORT, _quote, _norm_expiry
except ImportError:  # exécution directe: python gex.py
    from spread_trading import HOST, PORT, _quote, _norm_expiry

__all__ = ["get_gamma_exposure"]

DEFAULT_GEX_UNDERLYING = "US.SPY"


def _resolve_expiry(q, underlying, expiry):
    if expiry is not None:
        return _norm_expiry(expiry)
    ret, exp = q.get_option_expiration_date(underlying)
    if ret != RET_OK:
        raise RuntimeError(f"get_option_expiration_date: {exp}")
    dates = exp["strike_time"].tolist()
    today = date.today().strftime("%Y-%m-%d")
    if today in dates:
        return today  # 0DTE
    upcoming = [d for d in dates if d >= today]
    return upcoming[0] if upcoming else dates[0]


def _snapshot_all(q, codes, batch_size):
    frames = []
    for i in range(0, len(codes), batch_size):
        ret, snap = q.get_market_snapshot(codes[i:i + batch_size])
        if ret != RET_OK:
            raise RuntimeError(f"get_market_snapshot: {snap}")
        frames.append(snap)
        if i + batch_size < len(codes):
            time.sleep(0.4)  # ménage le quota snapshot
    return pd.concat(frames, ignore_index=True)


def get_gamma_exposure(expiry=None, underlying=DEFAULT_GEX_UNDERLYING, spot=None,
                       host=HOST, port=PORT, batch_size=200):
    """GEX + call/put wall d'une expiration (défaut 0DTE) d'un sous-jacent (défaut SPY).

    Args:
        expiry: 'YYYY-MM-DD' ou date; None => 0DTE (aujourd'hui si listée).
        underlying: code moomoo (défaut "US.SPY"; ex. "US.QQQ", "US.AAPL").
        spot: force le spot; sinon lu via snapshot du sous-jacent (SPY ok, SPX non).
        batch_size: taille des lots de snapshot (quota).

    Retourne un dict: underlying, expiry, spot, multiplier, total_gex, call_gex,
    put_gex ($/1%), call_wall, put_wall (strikes), et by_strike (DataFrame détaillé).
    """
    with _quote(host, port) as q:
        expiry = _resolve_expiry(q, underlying, expiry)
        ret, chain = q.get_option_chain(underlying, start=expiry, end=expiry)
        if ret != RET_OK:
            raise RuntimeError(f"get_option_chain: {chain}")
        snap = _snapshot_all(q, chain["code"].tolist(), batch_size)
        if spot is None:
            ret, us = q.get_market_snapshot([underlying])
            if ret != RET_OK:
                raise RuntimeError(
                    f"spot {underlying} indisponible via snapshot; passez spot=... ({us})")
            spot = float(us.iloc[0]["last_price"])
    spot = float(spot)

    df = snap[["option_type", "option_strike_price", "option_gamma",
               "option_open_interest", "option_contract_multiplier"]].copy()
    df["option_gamma"] = pd.to_numeric(df["option_gamma"], errors="coerce").fillna(0.0)
    df["option_open_interest"] = pd.to_numeric(df["option_open_interest"], errors="coerce").fillna(0.0)
    mult = (float(df["option_contract_multiplier"].dropna().iloc[0])
            if df["option_contract_multiplier"].notna().any() else 100.0)

    calls = df[df["option_type"] == "CALL"].groupby("option_strike_price").agg(
        gamma=("option_gamma", "sum"), oi=("option_open_interest", "sum"))
    puts = df[df["option_type"] == "PUT"].groupby("option_strike_price").agg(
        gamma=("option_gamma", "sum"), oi=("option_open_interest", "sum"))

    by = pd.DataFrame(index=sorted(set(df["option_strike_price"])))
    by["call_gamma"] = calls["gamma"]
    by["call_oi"] = calls["oi"]
    by["put_gamma"] = puts["gamma"]
    by["put_oi"] = puts["oi"]
    by = by.fillna(0.0)

    scale = mult * spot * spot * 0.01  # $ par mouvement de 1%
    by["call_gex"] = by["call_gamma"] * by["call_oi"] * scale
    by["put_gex"] = -by["put_gamma"] * by["put_oi"] * scale
    by["net_gex"] = by["call_gex"] + by["put_gex"]
    by.index.name = "strike"

    return {
        "underlying": underlying,
        "expiry": expiry,
        "spot": spot,
        "multiplier": mult,
        "total_gex": float(by["net_gex"].sum()),
        "call_gex": float(by["call_gex"].sum()),
        "put_gex": float(by["put_gex"].sum()),
        "call_wall": float(by["call_gex"].idxmax()),
        "put_wall": float(by["put_gex"].idxmin()),  # put_gex le plus négatif
        "by_strike": by.reset_index(),
    }


if __name__ == "__main__":
    # Démo lecture seule: GEX SPY 0DTE.
    g = get_gamma_exposure()
    print(f"{g['underlying']} {g['expiry']} | spot={g['spot']}")
    print(f"total GEX = {g['total_gex'] / 1e9:.3f} Md$ / 1%  "
          f"(call {g['call_gex'] / 1e9:.3f} / put {g['put_gex'] / 1e9:.3f})")
    print(f"call wall = {g['call_wall']}  |  put wall = {g['put_wall']}")
    top = g["by_strike"].reindex(g["by_strike"]["net_gex"].abs().sort_values(ascending=False).index)
    print(top.head(10).to_string(index=False))
