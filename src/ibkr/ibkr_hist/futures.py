"""
Chaîne d'échéances IBKR + calendrier de roll.

Pourquoi ce module :
  * CONTFUT (futur continu d'IBKR) est inégalement servi par l'API et n'est PAS
    ajusté aux rolls -> inutilisable tel quel pour un backtest propre.
  * On télécharge donc des contrats DATÉS, chacun sur sa fenêtre de détention,
    puis `continuous.py` assemble la série continue (back-adjustment diff/ratio).

Conventions :
  * Exchange de listing natif (CME/CBOT/COMEX/NYMEX) ; GLOBEX = ancien nom,
    essayé en dernier recours (TWS récents : serverVersion >= 178 -> natif requis).
  * `includeExpired=True` est indispensable : sans lui, les échéances passées
    (donc l'historique) sont introuvables.
  * Roll à (dernier jour de cotation - roll_days), minuit UTC.
    roll_days=8 sur une expiry vendredi -> jeudi de la semaine précédente,
    soit la bascule de liquidité usuelle des index futures CME.
    Minuit UTC est à ~1 h de l'ouverture CME (18:00 ET) : les fenêtres restent
    contiguës [start, end) -> ni trou ni doublon, seule l'heure de roll est approchée.
  * Extension possible : roll par croisement des volumes (nécessite les données
    des deux contrats autour du roll) -> à brancher dans `continuous.py`.

Vérification sans rien télécharger :
    python -m ibkr_hist.futures MES --years 2 --port 7496 --account U22094866
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
from ib_async import Contract, Future, IB

from .contracts import FUT_LISTING_EXCHANGE, GLOBEX_MEMBERS, SymbolSpec
from .storage import as_utc

log = logging.getLogger(__name__)

DEFAULT_ROLL_DAYS = 8          # expiry vendredi - 8 j = jeudi précédent
DEFAULT_EXCHANGE = "CME"

__all__ = [
    "Segment", "exchange_order", "list_contracts", "roll_instant", "roll_table",
    "spec_for", "build_chain", "front_month", "plan_chain",
]


# --------------------------------------------------------------------------- #
# Types
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Segment:
    """Un contrat daté et la fenêtre UTC sur laquelle on le détient."""
    spec: SymbolSpec            # kind="future", expiry renseignée
    start: pd.Timestamp         # inclus
    end: pd.Timestamp           # exclu = instant de roll vers le contrat suivant

    @property
    def label(self) -> str:
        return f"{self.spec.expiry}[{self.start.date()}->{self.end.date()}]"


# --------------------------------------------------------------------------- #
# Résolution des exchanges
# --------------------------------------------------------------------------- #
def exchange_order(symbol: str, exchange: str | None = None) -> list[str]:
    """Ordre d'essai des exchanges : natif d'abord, GLOBEX en dernier."""
    symbol = symbol.upper()
    listing = FUT_LISTING_EXCHANGE.get(symbol)
    first = (exchange or listing or DEFAULT_EXCHANGE).upper()
    if first == "GLOBEX":                       # ancien nom -> natif si connu
        first = listing or DEFAULT_EXCHANGE
    order = [first]
    for e in ([listing] if listing else list(GLOBEX_MEMBERS)) + ["GLOBEX"]:
        if e and e not in order:
            order.append(e)
    return order


# --------------------------------------------------------------------------- #
# Découverte des échéances
# --------------------------------------------------------------------------- #
def list_contracts(ib: IB, symbol: str, exchange: str | None = None,
                   currency: str = "USD", include_expired: bool = True,
                   multiplier: str | None = None) -> list[Contract]:
    """
    Toutes les échéances listées chez IBKR pour ce symbole, triées par date.

    Essaie les exchanges natifs puis GLOBEX. Filtre les contrats génériques
    (YYYYMM) pour ne garder que les vraies échéances (YYYYMMDD), et dédoublonne
    par échéance (trading classes / multiplicateurs multiples).
    """
    symbol = symbol.upper()
    for ex in exchange_order(symbol, exchange):
        kw = dict(symbol=symbol, exchange=ex, currency=currency,
                  includeExpired=include_expired)
        if multiplier:
            kw["multiplier"] = str(multiplier)
        try:
            det = ib.reqContractDetails(Future(**kw))
        except Exception as e:
            det = []
            log.debug("reqContractDetails %s@%s : %s", symbol, ex, e)

        contracts = [d.contract for d in det
                     if d.contract.secType == "FUT"
                     and len(d.contract.lastTradeDateOrContractMonth or "") == 8]
        if not contracts:
            log.debug("Aucune échéance pour %s@%s", symbol, ex)
            ib.sleep(0.4)                       # politesse anti-pacing
            continue

        by_expiry: dict[str, Contract] = {}
        for c in sorted(contracts, key=lambda x: (x.lastTradeDateOrContractMonth, x.conId)):
            if multiplier and str(c.multiplier or "") != str(multiplier):
                continue
            ltd = c.lastTradeDateOrContractMonth
            if ltd in by_expiry:
                log.debug("%s %s : doublon ignoré (%s conId=%s)",
                          symbol, ltd, c.localSymbol, c.conId)
                continue
            by_expiry[ltd] = c

        out = [by_expiry[k] for k in sorted(by_expiry)]
        if out:
            log.info("%s@%s : %d échéances (%s ... %s), expirées incluses=%s",
                     symbol, ex, len(out),
                     out[0].lastTradeDateOrContractMonth,
                     out[-1].lastTradeDateOrContractMonth, include_expired)
            return out
        ib.sleep(0.4)

    log.error("Aucune échéance IBKR pour %s (exchanges testés : %s)",
              symbol, exchange_order(symbol, exchange))
    return []


def front_month(contracts: list[Contract], asof=None) -> Contract:
    """Échéance la plus proche encore cotée à la date `asof` (défaut : maintenant)."""
    ref = as_utc(asof or datetime.now(timezone.utc)).strftime("%Y%m%d")
    cands = [c for c in contracts if c.lastTradeDateOrContractMonth >= ref]
    if not cands:
        raise ValueError(f"Aucune échéance >= {ref}")
    return min(cands, key=lambda c: c.lastTradeDateOrContractMonth)


# --------------------------------------------------------------------------- #
# Règle de roll
# --------------------------------------------------------------------------- #
def roll_instant(contract: Contract, roll_days: int = DEFAULT_ROLL_DAYS) -> pd.Timestamp:
    """Instant de sortie du contrat : (dernier jour de cotation - roll_days), minuit UTC."""
    ltd = contract.lastTradeDateOrContractMonth
    if len(ltd or "") != 8:
        raise ValueError(f"Échéance invalide (YYYYMMDD attendu) : {ltd!r}")
    expiry = pd.Timestamp(datetime.strptime(ltd, "%Y%m%d"), tz="UTC")
    return (expiry - pd.Timedelta(days=roll_days)).normalize()


def roll_table(contracts: list[Contract], roll_days: int = DEFAULT_ROLL_DAYS) -> pd.DataFrame:
    """Calendrier de roll, pour inspection/logging."""
    rows = [{
        "expiry": c.lastTradeDateOrContractMonth,
        "local_symbol": c.localSymbol,
        "con_id": c.conId,
        "exchange": c.exchange,
        "multiplier": c.multiplier,
        "roll_utc": roll_instant(c, roll_days),
    } for c in sorted(contracts, key=lambda x: x.lastTradeDateOrContractMonth)]
    return pd.DataFrame(rows)


def spec_for(contract: Contract, what_to_show: str = "TRADES") -> SymbolSpec:
    """Contrat IBKR -> SymbolSpec (kind='future'), avec un `raw` réutilisable en CLI."""
    expiry = contract.lastTradeDateOrContractMonth
    mult = str(contract.multiplier or "")
    raw = f"future:{contract.symbol}:{expiry}:{contract.exchange}"
    if mult:
        raw += f":{mult}"
    return SymbolSpec(raw=raw, kind="future", symbol=contract.symbol,
                      exchange=contract.exchange, currency=contract.currency or "USD",
                      expiry=expiry, multiplier=mult, what_to_show=what_to_show)


# --------------------------------------------------------------------------- #
# Construction de la chaîne
# --------------------------------------------------------------------------- #
def build_chain(contracts: list[Contract], start, end,
                roll_days: int = DEFAULT_ROLL_DAYS,
                what_to_show: str = "TRADES") -> list[Segment]:
    """
    Découpe [start, end) en segments contigus, un contrat daté par segment.

    Le contrat i est détenu de son prédécesseur'roll jusqu'à son propre roll.
    Si les échéances expirées ne sont pas disponibles, le contrat le plus ancien
    disponible couvre le début de la fenêtre (avertissement émis) : les barres
    peuvent alors être peu liquides / lacunaires.
    """
    start, end = as_utc(start), as_utc(end)
    if end <= start:
        raise ValueError("end doit être postérieur à start")
    contracts = sorted(contracts, key=lambda c: c.lastTradeDateOrContractMonth)
    if not contracts:
        return []

    rolls = [(c, roll_instant(c, roll_days)) for c in contracts]
    segs: list[Segment] = []
    for i, (c, r_end) in enumerate(rolls):
        r_start = rolls[i - 1][1] if i else start
        if r_end <= start or r_start >= end:
            continue
        s, e = max(r_start, start), min(r_end, end)
        if s < e:
            segs.append(Segment(spec_for(c, what_to_show), s, e))

    if not segs:
        log.warning("Aucun segment ne couvre %s -> %s (échéances dispo : %s ... %s)",
                    start.date(), end.date(),
                    contracts[0].lastTradeDateOrContractMonth,
                    contracts[-1].lastTradeDateOrContractMonth)
        return []

    if segs[0].start > start:
        log.warning("Début de fenêtre non couvert : %s -> %s (plus ancienne échéance : %s)",
                    start, segs[0].start, segs[0].spec.expiry)
    if segs[-1].end < end:
        log.warning("Fin de fenêtre non couverte : %s -> %s (plus récente échéance : %s)",
                    segs[-1].end, end, segs[-1].spec.expiry)

    first_expiry = pd.Timestamp(
        datetime.strptime(segs[0].spec.expiry, "%Y%m%d"), tz="UTC")
    if first_expiry - start > pd.Timedelta(days=120):
        log.warning("Le contrat le plus ancien disponible (%s) est loin du début demandé "
                    "(%s) : échéances expirées peut-être indisponibles -> barres "
                    "possiblement illiquides.", segs[0].spec.expiry, start.date())

    log.info("Chaîne : %d segments | %s", len(segs), ", ".join(s.label for s in segs))
    return segs


def plan_chain(ib: IB, symbol: str, start, end, exchange: str | None = None,
               roll_days: int = DEFAULT_ROLL_DAYS, what_to_show: str = "TRADES",
               currency: str = "USD", multiplier: str | None = None) -> list[Segment]:
    """Raccourci : découverte des échéances + découpage (utilisable hors downloader)."""
    contracts = list_contracts(ib, symbol, exchange, currency=currency,
                               multiplier=multiplier)
    return build_chain(contracts, start, end, roll_days=roll_days,
                       what_to_show=what_to_show)


# --------------------------------------------------------------------------- #
# Auto-vérification : python -m ibkr_hist.futures MES --years 2
# --------------------------------------------------------------------------- #
def _main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m ibkr_hist.futures",
        description="Affiche échéances, calendrier de roll et segments (aucun téléchargement).")
    p.add_argument("symbol", nargs="?", default="MES")
    p.add_argument("--exchange", default=None, help="défaut : exchange natif (CME pour MES)")
    p.add_argument("--years", type=float, default=2.0)
    p.add_argument("--roll-days", type=int, default=DEFAULT_ROLL_DAYS)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7496)
    p.add_argument("--client-id", type=int, default=36)
    p.add_argument("--account", default="")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    ib = IB()
    ib.connect(args.host, args.port, clientId=args.client_id, readonly=True,
               account=args.account)
    try:
        contracts = list_contracts(ib, args.symbol, args.exchange)
        if not contracts:
            return 1
        print("\n=== Échéances et instants de roll ===")
        print(roll_table(contracts, args.roll_days).to_string(index=False))

        end = pd.Timestamp.now(tz="UTC")
        start = end - pd.Timedelta(days=int(round(args.years * 365.25)))
        segs = build_chain(contracts, start, end, args.roll_days)
        print(f"\n=== Chaîne pour {start.date()} -> {end.date()} ===")
        for s in segs:
            print(f"  {s.spec.key:30s} {s.start} -> {s.end}")

        try:
            fm = front_month(contracts)
            print(f"\nFront month : {fm.localSymbol} {fm.lastTradeDateOrContractMonth} "
                  f"conId={fm.conId} @ {fm.exchange}")
        except ValueError as e:
            print("\nFront month :", e)
    finally:
        ib.disconnect()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())