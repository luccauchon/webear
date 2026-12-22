"""Résolution ticker -> contrat IBKR. Ajoute tes symboles dans ALIASES au besoin."""
from __future__ import annotations

import logging
from dataclasses import dataclass, asdict

from ib_async import ContFuture, Contract, Forex, Future, Index, Stock

log = logging.getLogger(__name__)

DEFAULT_EXCHANGE = {
    "index": "CBOE", "stock": "SMART", "contfuture": "GLOBEX",
    "future": "GLOBEX", "forex": "IDEALPRO",
}
DEFAULT_WHAT_TO_SHOW = {
    "index": "TRADES", "stock": "TRADES", "contfuture": "TRADES",
    "future": "TRADES", "forex": "MIDPOINT",
}
KEY_PREFIX = {"index": "IDX", "stock": "STK", "contfuture": "CFUT",
              "future": "FUT", "forex": "FX"}
KIND_ALIASES = {
    "idx": "index", "index": "index",
    "stk": "stock", "stock": "stock",
    "cf": "contfuture", "contfut": "contfuture", "contfuture": "contfuture",
    "fut": "future", "future": "future",
    "fx": "forex", "forex": "forex",
}

# ticker -> (kind, symbol, exchange)
ALIASES: dict[str, tuple[str, str, str]] = {
    "SPX": ("index", "SPX", "CBOE"),
    "XSP": ("index", "XSP", "CBOE"),
    "VIX": ("index", "VIX", "CBOE"),
    "NDX": ("index", "NDX", "NASDAQ"),
    "MES": ("contfuture", "MES", "GLOBEX"),
    "ES":  ("contfuture", "ES", "GLOBEX"),
    "MNQ": ("contfuture", "MNQ", "GLOBEX"),
    "NQ":  ("contfuture", "NQ", "GLOBEX"),
    "MYM": ("contfuture", "MYM", "CBOT"),
    "M2K": ("contfuture", "M2K", "GLOBEX"),
    "MGC": ("contfuture", "MGC", "COMEX"),
    "MCL": ("contfuture", "MCL", "NYMEX"),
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
    expiry: str = ""        # futures datés : YYYYMMDD ou YYYYMM
    multiplier: str = ""
    what_to_show: str = "TRADES"

    @property
    def key(self) -> str:
        """Identifiant disque, ex. IDX_SPX_CBOE / CFUT_MES_GLOBEX."""
        parts = [KEY_PREFIX[self.kind], self.symbol, self.exchange]
        if self.expiry:
            parts.append(self.expiry)
        return "_".join(p.replace("/", "-") for p in parts).upper()

    def to_contract(self) -> Contract:
        if self.kind == "index":
            return Index(self.symbol, self.exchange, self.currency)
        if self.kind == "stock":
            return Stock(self.symbol, self.exchange, self.currency)
        if self.kind == "contfuture":
            return ContFuture(self.symbol, self.exchange, self.currency)
        if self.kind == "future":
            kw = dict(symbol=self.symbol, lastTradeDateOrContractMonth=self.expiry,
                      exchange=self.exchange, currency=self.currency)
            if self.multiplier:
                kw["multiplier"] = self.multiplier
            return Future(**kw)
        if self.kind == "forex":
            return Forex(pair=self.symbol, exchange=self.exchange)
        raise ValueError(f"Type de contrat inconnu : {self.kind}")

    def meta(self) -> dict:
        return asdict(self)


def resolve(raw: str, what_to_show: str | None = None) -> SymbolSpec:
    """
    Formes acceptées :
      SPX | VIX | MES | SPY                       (alias / heuristique)
      index:SPX:CBOE                              (explicite)
      stock:SPY:SMART
      contfut:MES:GLOBEX                          (continu, non ajusté aux rolls)
      future:MES:20260320[:GLOBEX][:5]            (contrat daté)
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
                raise ValueError("Format attendu : future:SYMBOLE:YYYYMMDD[:EXCHANGE][:MULT]")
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
            log.warning("'%s' inconnu -> traité comme action SMART. "
                        "Utilise la forme explicite (index:..., contfut:..., future:...).", up)
        spec = SymbolSpec(raw=txt, kind=kind, symbol=symbol, exchange=exchange)

    wts = what_to_show or DEFAULT_WHAT_TO_SHOW[spec.kind]
    return SymbolSpec(**{**spec.meta(), "what_to_show": wts})