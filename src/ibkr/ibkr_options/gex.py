"""GEX 0DTE du SPX via la chaîne d'options IBKR (gamma + open interest).

Par strike :
    GEX = (Gamma_Call * OI_Call - Gamma_Put * OI_Put) * 100 * Spot**2 * 0.01
soit le gamma dollar net pour un mouvement de 1 % du sous-jacent.

La chaîne 0DTE complète du SPX (SPXW) compte ~859 strikes (1718 contrats C/P) ;
IBKR limitant les lignes de market data simultanées (~100), les contrats sont
interrogés par lots : abonnement -> lecture gamma/OI -> annulation.

    from ibkr_options import gex_0dte
    df = gex_0dte()                          # SPX, chaîne 0DTE complète
    df = gex_0dte(strike_window_pct=2)       #fenêtre +/-2 % autour du spot (rapide)
    df.attrs["total_gex"]                    # GEX net total ($/1%)
    df.attrs["gamma_flip"]                   # prix où le GEX net bascule (re-pricé)
    df.attrs["call_wall"], df.attrs["put_wall"]   # strikes du GEX call/put max

CLI : python -m ibkr_options --window 2 --port 7496 --account U22094866
"""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ib_async import Option

try:
    from ibkr_hist.client import HistoricalError, IBHistoricalClient
    from ibkr_hist.config import IBConfig, PaceConfig
    from ibkr_hist.contracts import resolve
except ImportError:      # importé comme ibkr.ibkr_options depuis src/
    from ibkr.ibkr_hist.client import HistoricalError, IBHistoricalClient
    from ibkr.ibkr_hist.config import IBConfig, PaceConfig
    from ibkr.ibkr_hist.contracts import resolve

log = logging.getLogger(__name__)
NY = "America/New_York"
MULT = 100               # multiplicateur standard SPX (actions par contrat)
NAN = float("nan")


def _pick_0dte_chain(chains, today: str):
    cand = [c for c in chains if today in c.expirations]
    if not cand:
        raise HistoricalError(f"Aucune échéance 0DTE ({today}) pour ce sous-jacent "
                              f"(marché fermé ou pas d'expiry quotidienne ?)")
    for exch in ("CBOE", "SMART"):
        for c in cand:
            if c.exchange == exch:
                return c
    return cand[0]


def _num(x) -> float:
    return float(x) if x is not None and not math.isnan(x) else NAN


R_FREE = 0.04            # taux sans risque (effet négligeable sur du 0DTE)


def _bs_gamma(S, K, sigma, T, r=R_FREE):
    """Gamma Black-Scholes (identique call/put) ; S, K, sigma broadcastables."""
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        st = np.sqrt(T)
        d1 = (np.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * st)
        g = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S * sigma * st)
    return np.where(np.isfinite(g), g, 0.0)


def _gamma_flip(strikes, oi_c, oi_p, iv_c, iv_p, spot, T, r=R_FREE) -> float:
    """Spot où le GEX net agrégé re-pricé croise zéro (le plus proche du spot).

    Re-price le gamma de chaque contrat à des spots scénarios via son IV
    (smile sticky-strike), T = temps restant jusqu'à l'échéance 0DTE.
    """
    K = np.asarray(strikes, dtype=float)[None, :]
    oc = np.nan_to_num(np.asarray(oi_c, dtype=float))[None, :]
    op = np.nan_to_num(np.asarray(oi_p, dtype=float))[None, :]
    ic = np.nan_to_num(np.asarray(iv_c, dtype=float))[None, :]
    ip = np.nan_to_num(np.asarray(iv_p, dtype=float))[None, :]
    s = np.linspace(spot * 0.90, spot * 1.10, 801)
    S = s[:, None]
    gc = _bs_gamma(S, K, ic, T, r)
    gp = _bs_gamma(S, K, ip, T, r)
    net = (gc * oc - gp * op).sum(axis=1) * MULT * s ** 2 * 0.01
    cross = np.where(np.diff(np.sign(net)) != 0)[0]
    flips = []
    for i in cross:
        y0, y1 = net[i], net[i + 1]
        if y1 != y0:
            flips.append(s[i] - y0 * (s[i + 1] - s[i]) / (y1 - y0))
    if not flips:
        return NAN
    return float(min(flips, key=lambda x: abs(x - spot)))


def gex_0dte(symbol: str = "SPX", ib_cfg: IBConfig | None = None, *,
             strike_window_pct: float | None = None,
             batch_size: int = 80, wait: float = 4.0,
             client: IBHistoricalClient | None = None) -> pd.DataFrame:
    """GEX par strike de la chaîne 0DTE (échéance du jour, heure NY).

    strike_window_pct : si fourni, ne garde que les strikes dans +/-pct % du
    spot (beaucoup plus rapide ; la chaîne complète fait ~1700 contrats).
    batch_size : contrats par lot d'abonnement (< limite de lignes IBKR ~100).
    wait : secondes d'attente des ticks par lot.
    Retourne un DataFrame indexé par Strike : Gamma_Call, OI_Call, IV_Call,
    Gamma_Put, OI_Put, IV_Put, Call_GEX, Put_GEX, GEX.
    attrs : spot, expiry, symbol, total_gex, gamma_flip (prix de bascule du GEX
    net re-pricé), call_wall / put_wall (strikes du GEX call/put max) et leurs
    valeurs (call_wall_gex / put_wall_gex).
    Nécessite l'abonnement options CBOE (gamma + OI + IV en live).
    """
    spec = resolve(symbol)
    owns_client = client is None
    if owns_client:
        client = IBHistoricalClient(ib_cfg or IBConfig(client_id=24), PaceConfig())
    try:
        if owns_client:
            client.connect()
        ib = client.ib
        spec, under = client.qualify(spec)

        st = ib.reqMktData(under, "", False, False)
        ib.sleep(2.0)
        spot = _num(st.last)
        if math.isnan(spot):
            spot = _num(st.close)
        if math.isnan(spot) and not math.isnan(_num(st.bid)) and not math.isnan(_num(st.ask)):
            spot = (st.bid + st.ask) / 2
        ib.cancelMktData(under)
        if math.isnan(spot) or spot <= 0:
            raise HistoricalError(f"Spot {symbol} indisponible (abonnement index ?)")

        today = pd.Timestamp.now(tz=NY).strftime("%Y%m%d")
        sec_type = "IND" if spec.kind == "index" else "STK"
        chains = ib.reqSecDefOptParams(spec.symbol, "", sec_type, under.conId)
        chain = _pick_0dte_chain(chains, today)
        strikes = sorted(chain.strikes)
        if strike_window_pct is not None:
            lo = spot * (1 - strike_window_pct / 100)
            hi = spot * (1 + strike_window_pct / 100)
            strikes = [k for k in strikes if lo <= k <= hi]
        if not strikes:
            raise HistoricalError(f"Aucun strike dans la fenêtre +/-{strike_window_pct} %")
        log.info("GEX %s 0DTE %s : spot=%.2f, %d strikes (class %s, %s)",
                 symbol, today, spot, len(strikes), chain.tradingClass, chain.exchange)

        contracts = [Option(spec.symbol, today, k, right, chain.exchange,
                            multiplier=chain.multiplier or str(MULT),
                            tradingClass=chain.tradingClass, currency="USD")
                     for k in strikes for right in ("C", "P")]

        data: dict[float, dict] = {k: {} for k in strikes}
        for i in range(0, len(contracts), batch_size):
            batch = contracts[i:i + batch_size]
            ib.qualifyContracts(*batch)          # conId requis pour reqMktData
            pairs = []
            for c in batch:
                if not c.conId:
                    continue
                pairs.append((c, ib.reqMktData(c, "100,101,106", False, False)))
                ib.sleep(0.025)                 # < 50 messages/s IBKR
            ib.sleep(wait)
            for c, t in pairs:
                g = t.modelGreeks
                gamma = _num(g.gamma) if g is not None else NAN
                iv = _num(g.impliedVol) if g is not None else NAN
                oi = _num(t.callOpenInterest if c.right == "C" else t.putOpenInterest)
                data[c.strike][c.right] = (gamma, oi, iv)
            for c, _ in pairs:
                ib.cancelMktData(c)
                ib.sleep(0.01)
            log.info("GEX %s : %d/%d contrats lus", symbol,
                     min(i + batch_size, len(contracts)), len(contracts))

        now_ny = pd.Timestamp.now(tz=NY)
        expiry_dt = now_ny.normalize() + pd.Timedelta(hours=16)   # SPXW 0DTE : 16:00 ET
        T = max((expiry_dt - now_ny).total_seconds() / (365.25 * 24 * 3600),
                1.0 / (365.25 * 24 * 60))                          # plancher 1 min

        recs = []
        for k in strikes:
            gc, oic, ivc = data[k].get("C", (NAN, NAN, NAN))
            gp, oip, ivp = data[k].get("P", (NAN, NAN, NAN))
            cgex = gc * oic * MULT * spot * spot * 0.01
            pgex = gp * oip * MULT * spot * spot * 0.01
            recs.append({"Strike": k, "Gamma_Call": gc, "OI_Call": oic, "IV_Call": ivc,
                         "Gamma_Put": gp, "OI_Put": oip, "IV_Put": ivp,
                         "Call_GEX": cgex, "Put_GEX": pgex, "GEX": cgex - pgex})
        df = pd.DataFrame(recs).set_index("Strike")
        cw = df["Call_GEX"].idxmax()
        pw = df["Put_GEX"].idxmax()
        df.attrs.update(
            symbol=symbol, expiry=today, spot=spot,
            total_gex=float(df["GEX"].sum(skipna=True)),
            gamma_flip=_gamma_flip(strikes, df.OI_Call, df.OI_Put,
                                   df.IV_Call, df.IV_Put, spot, T),
            call_wall=cw, call_wall_gex=float(df.loc[cw, "Call_GEX"]) if cw == cw else NAN,
            put_wall=pw, put_wall_gex=float(df.loc[pw, "Put_GEX"]) if pw == pw else NAN)
        return df
    finally:
        if owns_client:
            client.close()


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m ibkr_options",
        description="GEX 0DTE par strike (chaîne d'options IBKR, gamma + OI).")
    p.add_argument("symbol", nargs="?", default="SPX")
    p.add_argument("--window", type=float, default=None,
                   help="fenêtre +/-pct %% autour du spot (défaut : chaîne complète)")
    p.add_argument("--batch", type=int, default=80)
    p.add_argument("--wait", type=float, default=4.0)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7496)
    p.add_argument("--account", default="")
    p.add_argument("--client-id", type=int, default=24)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    cfg = IBConfig(host=args.host, port=args.port, account=args.account,
                   client_id=args.client_id)
    df = gex_0dte(args.symbol, cfg, strike_window_pct=args.window,
                  batch_size=args.batch, wait=args.wait)
    pd.set_option("display.width", 160)
    print(df.head(8))
    print(df.tail(8))
    a = df.attrs
    flip, cw, pw = a["gamma_flip"], a["call_wall"], a["put_wall"]
    print("\n" + "=" * 60)
    print(f"  GEX {a['symbol']} 0DTE {a['expiry']}    spot = {a['spot']:.2f}")
    print("=" * 60)
    print(f"  GEX total   : {a['total_gex']:>16,.0f}   $ / 1%")
    print(f"  Gamma Flip  : {flip:>16.2f}   prix de bascule +/-" if flip == flip
          else "  Gamma Flip  : non trouvé dans +/-10% du spot")
    print(f"  Call Wall   : {cw:>16.2f}   GEX call max = {a['call_wall_gex']:,.0f}" if cw == cw
          else "  Call Wall   : n/d")
    print(f"  Put Wall    : {pw:>16.2f}   GEX put max  = {a['put_wall_gex']:,.0f}" if pw == pw
          else "  Put Wall    : n/d")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
