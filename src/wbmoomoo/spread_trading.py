"""Trading de credit spreads SPX (put/call) via moomoo OpenD.

Quatre fonctions réutilisables:
    get_credit_spread_price  -> crédit net (prix) d'un put/call credit spread
    sell_credit_spread       -> vendre un put/call credit spread (ordre combo)
    cancel_order             -> annuler un ordre existant
    list_open_orders         -> lister les ordres en cours (non entièrement exécutés)

Par défaut: sous-jacent SPX, largeur de 5 points, environnement SIMULATE (paper).
Le sous-jacent est paramétrable via `underlying` (code moomoo, défaut "US..SPX");
indices: double point (ex. "US..SPX"), actions/ETF: simple (ex. "US.SPY", "US.AAPL").

Le strike "ancre" (`short_strike`) est celui que l'on VEND. Le second strike est
soit fourni explicitement (`long_strike`), soit déduit de la largeur `width`:
    PUT  credit spread: vend K (haut), achète K - width (bas)
    CALL credit spread: vend K (bas),  achète K + width (haut)

Exemples:
    get_credit_spread_price("2026-12-31", 6800, option_type="PUT")            # 6800/6795
    get_credit_spread_price("2026-12-31", 6800, 6795, option_type="PUT")      # deux strikes
    sell_credit_spread("2026-12-31", 6800, option_type="PUT",
                       order_type="LIMIT", price=0.50, trd_env="REAL",
                       unlock_password="VOTRE_MOT_DE_PASSE")   # combo => compte réel
    get_credit_spread_price("2026-12-31", 680, 675, option_type="PUT",
                            underlying="US.SPY")                 # autre sous-jacent (SPY)

Prérequis:
    - OpenD démarré et connecté (host 127.0.0.1, port 11111).
    - Pour le trading réel: un compte connecté dans OpenD, trd_env="REAL" et le
      mot de passe de trading (unlock_trade). Aucun compte n'est requis pour les
      fonctions de cotation.
    - IMPORTANT: les ordres combo (spreads) exigent un compte RÉEL. Le paper
      trading moomoo ne supporte pas les stratégies d'options ("Paper trading
      does not support option strategy"). sell_credit_spread(..., trd_env="SIMULATE")
      sera donc refusé; les single-leg, eux, fonctionnent en paper.

Convention de prix des combos moomoo: le prix net est SIGNÉ (négatif = crédit,
on reçoit; positif = débit, on paie). `sell_credit_spread` accepte un crédit
POSITIF (ex. 0.50 = 50$ par spread) et le convertit en interne (price = -crédit).
Vérifié via get_option_strategy_analysis: pour un credit spread CALL 7000/7005 de
crédit net +4.65 (max_profit=465), le prix mid du combo vaut -4.65. Confirmé en
conditions réelles (2026-12-30): put spread 6800/6795 placé avec price=-0.4 (crédit
0.4) accepté comme ordre SPREAD (SELL 6800P / BUY 6795P), non exécuté puis annulé
(CANCELLED_ALL, dealt_qty=0).
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime

from moomoo import (
    ComboLeg,
    ModifyOrderOp,
    OpenQuoteContext,
    OpenSecTradeContext,
    OptionType,
    OrderStatus,
    OrderType,
    RET_OK,
    TrdEnv,
    TrdMarket,
    TrdSide,
)

HOST = "127.0.0.1"
PORT = 11111
DEFAULT_UNDERLYING = "US..SPX"  # défaut SPX; paramétrable (ex. "US.SPY", "US.AAPL")
DEFAULT_WIDTH = 5.0

__all__ = [
    "get_credit_spread_price",
    "sell_credit_spread",
    "cancel_order",
    "list_open_orders",
]

# Statuts représentant un ordre encore "vivant" (pas entièrement exécuté/annulé).
_OPEN_STATUSES = [
    OrderStatus.SUBMITTING,
    OrderStatus.SUBMITTED,
    OrderStatus.WAITING_SUBMIT,
    OrderStatus.UNSUBMITTED,
    OrderStatus.FILLED_PART,
    OrderStatus.CANCELLING_ALL,
    OrderStatus.CANCELLING_PART,
]


# --------------------------------------------------------------------------- #
# Helpers internes
# --------------------------------------------------------------------------- #
def _norm_expiry(expiry) -> str:
    if isinstance(expiry, (datetime, date)):
        return expiry.strftime("%Y-%m-%d")
    s = str(expiry).strip().replace("/", "-")
    datetime.strptime(s, "%Y-%m-%d")  # lève ValueError si format invalide
    return s


def _norm_option_type(option_type) -> str:
    s = str(option_type).strip().upper()
    if s in ("P", "PUT"):
        return OptionType.PUT
    if s in ("C", "CALL"):
        return OptionType.CALL
    raise ValueError(f"option_type invalide: {option_type!r} (attendu 'PUT' ou 'CALL')")


def _norm_trd_env(trd_env) -> str:
    s = str(trd_env).strip().upper()
    if s == "SIMULATE":
        return TrdEnv.SIMULATE
    if s == "REAL":
        return TrdEnv.REAL
    raise ValueError(f"trd_env invalide: {trd_env!r} (attendu 'SIMULATE' ou 'REAL')")


def _resolve_strikes(short_strike, long_strike, width, opt):
    """Retourne (short_strike, long_strike) pour un credit spread.

    `short_strike` est le strike vendu. Si `long_strike` est absent, il est
    déduit de `width` selon le type (PUT: en dessous; CALL: au-dessus).
    """
    short_strike = float(short_strike)
    if long_strike is None:
        if width is None or float(width) <= 0:
            raise ValueError("width doit être > 0 quand long_strike n'est pas fourni")
        width = float(width)
        long_strike = short_strike - width if opt == OptionType.PUT else short_strike + width
    else:
        long_strike = float(long_strike)

    if opt == OptionType.PUT and not short_strike > long_strike:
        raise ValueError("PUT credit spread: le strike vendu doit être > strike acheté")
    if opt == OptionType.CALL and not short_strike < long_strike:
        raise ValueError("CALL credit spread: le strike vendu doit être < strike acheté")
    return short_strike, long_strike


def _find_codes(quote_ctx, expiry, short_strike, long_strike, opt, underlying):
    """Trouve les codes de contrats exacts via la chaîne d'options du sous-jacent."""
    ret, chain = quote_ctx.get_option_chain(underlying, start=expiry, end=expiry, option_type=opt)
    if ret != RET_OK:
        raise RuntimeError(f"get_option_chain: {chain}")

    want = {short_strike, long_strike}
    sub = chain[chain["strike_price"].isin(want)]
    # Pour les indices (ex. SPX), préfère le règlement PM si les deux strikes y sont dispo.
    if "option_settlement_mode" in sub.columns:
        pm = sub[sub["option_settlement_mode"] == "PM"]
        if want.issubset(set(pm["strike_price"])):
            sub = pm

    codes = {}
    for strike in want:
        rows = sub[sub["strike_price"] == strike]
        if rows.empty:
            raise RuntimeError(f"Strike {strike} introuvable pour {expiry} ({opt})")
        codes[strike] = rows.iloc[0]["code"]
    return codes[short_strike], codes[long_strike]


@contextmanager
def _quote(host=HOST, port=PORT):
    ctx = OpenQuoteContext(host=host, port=port)
    try:
        yield ctx
    finally:
        ctx.close()


@contextmanager
def _trade(host=HOST, port=PORT):
    # filter_trdmarket=US est requis pour les options US (SPX); le défaut SDK est HK.
    ctx = OpenSecTradeContext(filter_trdmarket=TrdMarket.US, host=host, port=port)
    try:
        yield ctx
    finally:
        ctx.close()


def _maybe_unlock(trade_ctx, env, unlock_password):
    if env == TrdEnv.REAL and unlock_password:
        ret, msg = trade_ctx.unlock_trade(password=unlock_password)
        if ret != RET_OK:
            raise RuntimeError(f"unlock_trade: {msg}")


# --------------------------------------------------------------------------- #
# 1) Prix d'un credit spread
# --------------------------------------------------------------------------- #
def get_credit_spread_price(expiry, short_strike, long_strike=None, width=DEFAULT_WIDTH,
                            option_type="PUT", underlying=DEFAULT_UNDERLYING, host=HOST, port=PORT):
    """Retourne le crédit net d'un put/call credit spread (dict).

    `underlying` est le code moomoo du sous-jacent (défaut "US..SPX"). Indices:
    double point (ex. "US..SPX"); actions/ETF: simple (ex. "US.SPY", "US.AAPL").

    Le crédit est POSITIF quand on reçoit. Trois estimations:
        credit_bid  = short_bid - long_ask   (marketable: traverse le spread)
        credit_mid  = mid_short - mid_long   (prix médian)
        credit_ask  = short_ask - long_bid   (optimiste)
    """
    expiry = _norm_expiry(expiry)
    opt = _norm_option_type(option_type)
    short_strike, long_strike = _resolve_strikes(short_strike, long_strike, width, opt)

    with _quote(host, port) as q:
        short_code, long_code = _find_codes(q, expiry, short_strike, long_strike, opt, underlying)
        ret, snap = q.get_market_snapshot([short_code, long_code])
        if ret != RET_OK:
            raise RuntimeError(f"get_market_snapshot: {snap}")

    snap = snap.set_index("code")
    sb, sa = float(snap.loc[short_code, "bid_price"]), float(snap.loc[short_code, "ask_price"])
    lb, la = float(snap.loc[long_code, "bid_price"]), float(snap.loc[long_code, "ask_price"])

    return {
        "expiry": expiry,
        "option_type": opt,
        "short_strike": short_strike,
        "long_strike": long_strike,
        "width": abs(short_strike - long_strike),
        "short_code": short_code,
        "long_code": long_code,
        "short_bid": sb,
        "short_ask": sa,
        "long_bid": lb,
        "long_ask": la,
        "credit_bid": sb - la,
        "credit_mid": (sb + sa) / 2 - (lb + la) / 2,
        "credit_ask": sa - lb,
    }


# --------------------------------------------------------------------------- #
# 2) Vendre un credit spread (ordre combo)
# --------------------------------------------------------------------------- #
def sell_credit_spread(expiry, short_strike, long_strike=None, width=DEFAULT_WIDTH,
                       option_type="PUT", underlying=DEFAULT_UNDERLYING, order_type="LIMIT",
                       price=None, qty=1, trd_env=TrdEnv.SIMULATE, acc_id=0, host=HOST,
                       port=PORT, unlock_password=None, remark=""):
    """Vend un put/call credit spread via un ordre combo (2 jambes).

    Args:
        underlying: code moomoo du sous-jacent (défaut "US..SPX"; ex. "US.SPY").
        price: crédit net souhaité, POSITIF (ex. 0.50 = 50$ par spread).
               Requis pour LIMIT; ignoré pour MARKET.
        order_type: 'LIMIT' (défaut) ou 'MARKET'.
        trd_env: 'SIMULATE' (défaut, paper) ou 'REAL'.
        unlock_password: mot de passe de trading, requis pour le réel si verrouillé.

    Retourne le dict de l'ordre placé (order_id, order_status, ...).

    Note: les ordres combo exigent trd_env="REAL" (le paper moomoo ne supporte
    pas les stratégies d'options). Le prix passé au SDK est -price (crédit négatif).
    """
    expiry = _norm_expiry(expiry)
    opt = _norm_option_type(option_type)
    env = _norm_trd_env(trd_env)
    short_strike, long_strike = _resolve_strikes(short_strike, long_strike, width, opt)

    ot = str(order_type).strip().upper()
    if ot == "LIMIT":
        if price is None or float(price) <= 0:
            raise ValueError("Pour LIMIT, price = crédit net souhaité (> 0), ex. 0.50")
        sdk_order_type = OrderType.NORMAL
        sdk_price = -float(price)  # moomoo: crédit net = prix signé négatif
    elif ot == "MARKET":
        sdk_order_type = OrderType.MARKET
        sdk_price = 0.0
    else:
        raise ValueError("order_type doit être 'LIMIT' ou 'MARKET'")

    with _quote(host, port) as q:
        short_code, long_code = _find_codes(q, expiry, short_strike, long_strike, opt, underlying)

    sell_leg = ComboLeg()
    sell_leg.code, sell_leg.trd_side, sell_leg.qty_ratio = short_code, TrdSide.SELL, 1
    buy_leg = ComboLeg()
    buy_leg.code, buy_leg.trd_side, buy_leg.qty_ratio = long_code, TrdSide.BUY, 1

    with _trade(host, port) as t:
        _maybe_unlock(t, env, unlock_password)
        ret, order = t.place_combo_order(
            [sell_leg, buy_leg], price=sdk_price, qty=qty,
            order_type=sdk_order_type, trd_env=env, acc_id=acc_id, remark=remark,
        )
        if ret != RET_OK:
            raise RuntimeError(f"place_combo_order: {order}")

    return order.iloc[0].to_dict()


# --------------------------------------------------------------------------- #
# 3) Annuler un ordre existant
# --------------------------------------------------------------------------- #
def cancel_order(order_id, trd_env=TrdEnv.SIMULATE, acc_id=0, host=HOST, port=PORT,
                 unlock_password=None):
    """Annule un ordre existant par son order_id."""
    env = _norm_trd_env(trd_env)
    with _trade(host, port) as t:
        _maybe_unlock(t, env, unlock_password)
        ret, data = t.modify_order(
            ModifyOrderOp.CANCEL, order_id, qty=0, price=0, trd_env=env, acc_id=acc_id,
        )
        if ret != RET_OK:
            raise RuntimeError(f"modify_order(CANCEL): {data}")
    return {"order_id": str(order_id), "cancelled": True}


# --------------------------------------------------------------------------- #
# 4) Ordres en cours (non entièrement exécutés)
# --------------------------------------------------------------------------- #
def list_open_orders(trd_env=TrdEnv.SIMULATE, acc_id=0, code="", host=HOST, port=PORT):
    """Retourne un DataFrame des ordres encore vivants (y compris partiellement
    exécutés). Filtre optionnel par `code` de contrat."""
    env = _norm_trd_env(trd_env)
    with _trade(host, port) as t:
        ret, orders = t.order_list_query(
            status_filter_list=_OPEN_STATUSES, code=code,
            trd_env=env, acc_id=acc_id, refresh_cache=True,
        )
        if ret != RET_OK:
            raise RuntimeError(f"order_list_query: {orders}")
    return orders


if __name__ == "__main__":
    # Démo en lecture seule (ne place aucun ordre): prix d'un put credit spread
    # de largeur DEFAULT_WIDTH, sur l'expiration la plus proche, strikes médians.
    from pprint import pprint

    with _quote() as q:
        ret, exp = q.get_option_expiration_date(DEFAULT_UNDERLYING)
        if ret != RET_OK:
            raise RuntimeError(f"get_option_expiration_date: {exp}")
        expiry = exp.iloc[0]["strike_time"]
        ret, chain = q.get_option_chain(DEFAULT_UNDERLYING, start=expiry, end=expiry, option_type=OptionType.PUT)
        if ret != RET_OK:
            raise RuntimeError(f"get_option_chain: {chain}")

    strikes = set(chain["strike_price"])
    pairs = [(k, k - DEFAULT_WIDTH) for k in sorted(strikes) if (k - DEFAULT_WIDTH) in strikes]
    if not pairs:
        raise RuntimeError(f"Aucune paire de strikes écartée de {DEFAULT_WIDTH} pour {expiry}")
    short_strike, long_strike = pairs[len(pairs) // 2]
    pprint(get_credit_spread_price(expiry, short_strike, long_strike, option_type="PUT"))
