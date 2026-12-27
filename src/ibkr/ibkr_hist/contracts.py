"""Résolution ticker -> contrat IBKR.
CME Group : exchanges NATIFS (CME/CBOT/COMEX/NYMEX). GLOBEX = ancien nom, gardé en fallback.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace

from ib_async import ContFuture, Contract, Forex, Future, Index, Stock

log = logging.getLogger(__name__)

DEFAULT_EXCHANGE = {"index": "CBOE", "stock": "SMART", "contfuture": "CME",
                    "future": "CME", "forex": "IDEALPRO"}
DEFAULT_WHAT_TO_SHOW = {"index": "TRADES", "stock": "TRADES", "contfuture": "TRADES",
                        "future": "TRADES", "forex": "MIDPOINT"}
KEY_PREFIX = {"index": "IDX", "stock": "STK", "contfuture": "CFUT",
              "future": "FUT", "forex": "FX"}
KIND_ALIASES = {
    "idx": "index", "index": "index",
    "stk": "stock", "stock": "stock",
    "cf": "contfuture", "contfut": "contfuture", "contfuture": "contfuture",
    "fut": "future", "future": "future",
    "fx": "forex", "forex": "forex",
}

# Exchange de listing (le seul qui résout sur TWS récent).
FUT_LISTING_EXCHANGE = {
    "MES": "CME", "ES": "CME", "NQ": "CME", "MNQ": "CME", "RTY": "CME", "M2K": "CME",
    "EMD": "CME", "NKD": "CME", "BTC": "CME", "MBT": "CME", "6E": "CME", "M6E": "CME",
    "YM": "CBOT", "MYM": "CBOT", "ZN": "CBOT", "ZB": "CBOT", "ZF": "CBOT", "ZT": "CBOT",
    "ZC": "CBOT", "ZS": "CBOT", "ZW": "CBOT", "ZM": "CBOT", "ZL": "CBOT",
    "GC": "COMEX", "MGC": "COMEX", "SI": "COMEX", "HG": "COMEX", "MHG": "COMEX",
    "CL": "NYMEX", "MCL": "NYMEX", "NG": "NYMEX", "HO": "NYMEX", "RB": "NYMEX",
    "PL": "NYMEX",
}
GLOBEX_MEMBERS = ("CME", "CBOT", "COMEX", "NYMEX")

ALIASES: dict[str, tuple[str, str, str]] = {
    "SPX": ("index", "SPX", "CBOE"),
    "XSP": ("index", "XSP", "CBOE"),
    "VIX": ("index", "VIX", "CBOE"),
    "NDX": ("index", "NDX", "NASDAQ"),
    "MES": ("contfuture", "MES", "CME"),
    "ES":  ("contfuture", "ES", "CME"),
    "MNQ": ("contfuture", "MNQ", "CME"),
    "NQ":  ("contfuture", "NQ", "CME"),
    "M2K": ("contfuture", "M2K", "CME"),
    "RTY": ("contfuture", "RTY", "CME"),
    "MYM": ("contfuture", "MYM", "CBOT"),
    "YM":  ("contfuture", "YM", "CBOT"),
    "MGC": ("contfuture", "MGC", "COMEX"),
    "GC":  ("contfuture", "GC", "COMEX"),
    "MCL": ("contfuture", "MCL", "NYMEX"),
    "CL":  ("contfuture", "CL", "NYMEX"),
    "SPY": ("stock", "SPY", "SMART"),
    "QQQ": ("stock", "QQQ", "SMART"),
    "IWM": ("stock", "IWM", "SMART"),
}


@dataclass(frozen=True)
class SymbolSpec:
    raw: str
    kind: str
    symbol: str
    exchange: str
    currency: str = "USD"
    expiry: str = ""
    multiplier: str = ""
    what_to_show: str = "TRADES"

    @property
    def key(self) -> str:
        parts = [KEY_PREFIX[self.kind], self.symbol, self.exchange]
        if self.expiry:
            parts.append(self.expiry)
        return "_".join(p.replace("/", "-") for p in parts).upper()

    def with_exchange(self, exchange: str) -> "SymbolSpec":
        return replace(self, exchange=exchange)

    def to_contract(self) -> Contract:
        # Arguments NOMMÉS obligatoire (ContFuture a localSymbol en 3e positionnel).
        if self.kind == "index":
            return Index(symbol=self.symbol, exchange=self.exchange, currency=self.currency)
        if self.kind == "stock":
            return Stock(symbol=self.symbol, exchange=self.exchange, currency=self.currency)
        if self.kind == "contfuture":
            return ContFuture(symbol=self.symbol, exchange=self.exchange,
                              currency=self.currency)
        if self.kind == "future":
            kw = dict(symbol=self.symbol, lastTradeDateOrContractMonth=self.expiry,
                      exchange=self.exchange, currency=self.currency,
                      includeExpired=True)   # sinon les échéances passées sont introuvables
            if self.multiplier:
                kw["multiplier"] = self.multiplier
            return Future(**kw)
        if self.kind == "forex":
            return Forex(pair=self.symbol, exchange=self.exchange)
        raise ValueError(f"Type de contrat inconnu : {self.kind}")

    def meta(self) -> dict:
        return asdict(self)


def exchange_candidates(spec: SymbolSpec) -> list[str]:
    """Ordre d'essai des exchanges (natif d'abord, GLOBEX en dernier recours)."""
    cands = [spec.exchange]
    if spec.kind in ("future", "contfuture"):
        listing = FUT_LISTING_EXCHANGE.get(spec.symbol)
        for e in ([listing] if listing else list(GLOBEX_MEMBERS)) + ["GLOBEX"]:
            if e and e not in cands:
                cands.append(e)
    return cands


def resolve(raw: str, what_to_show: str | None = None) -> SymbolSpec:
    """
    SPX | VIX | MES | SPY                  (alias)
    index:SPX:CBOE | stock:SPY:SMART
    contfut:MES[:CME]                      (continu IBKR, non ajusté aux rolls)
    future:MES:20270319[:CME][:5]
    forex:EURUSD
    """
    txt = raw.strip()
    if ":" in txt:
        p = txt.split(":")
        kind = KIND_ALIASES.get(p[0].lower())
        if kind is None:
            raise ValueError(f"Type inconnu dans '{raw}'")
        if kind == "future":
            if len(p) < 3:
                raise ValueError("Format : future:SYMBOLE:YYYYMMDD[:EXCHANGE][:MULT]")
            symbol, expiry = p[1].upper(), p[2]
            exchange = (p[3] if len(p) > 3 else DEFAULT_EXCHANGE[kind]).upper()
            mult = p[4] if len(p) > 4 else ""
            spec = SymbolSpec(raw=txt, kind=kind, symbol=symbol, exchange=exchange,
                              expiry=expiry, multiplier=mult)
        elif kind == "forex":
            symbol = p[1].upper().replace(".", "").replace("/", "")
            exchange = (p[2] if len(p) > 2 else DEFAULT_EXCHANGE[kind]).upper()
            spec = SymbolSpec(raw=txt, kind=kind, symbol=symbol, exchange=exchange)
        else:
            symbol = p[1].upper()
            exchange = (p[2] if len(p) > 2 else DEFAULT_EXCHANGE[kind]).upper()
            currency = p[3].upper() if len(p) > 3 else "USD"
            spec = SymbolSpec(raw=txt, kind=kind, symbol=symbol,
                              exchange=exchange, currency=currency)
    else:
        up = txt.upper()
        kind, symbol, exchange = ALIASES.get(up, ("stock", up, "SMART"))
        if up not in ALIASES:
            log.warning("'%s' inconnu -> action SMART. Forme explicite : index:..., "
                        "contfut:..., future:...", up)
        spec = SymbolSpec(raw=txt, kind=kind, symbol=symbol, exchange=exchange)

    # GLOBEX -> exchange natif (TWS récent)
    if spec.kind in ("future", "contfuture") and spec.exchange in ("GLOBEX", ""):
        listing = FUT_LISTING_EXCHANGE.get(spec.symbol)
        if listing:
            log.info("%s : GLOBEX -> %s (exchange natif)", spec.symbol, listing)
            spec = spec.with_exchange(listing)

    wts = what_to_show or DEFAULT_WHAT_TO_SHOW[spec.kind]
    return replace(spec, what_to_show=wts)