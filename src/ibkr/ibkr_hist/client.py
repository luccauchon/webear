"""Connexion IBKR + requêtes historiques robustes (pacing, retries, reconnexion)."""
from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone

import pandas as pd
from ib_async import Contract, IB

from .config import IBConfig, PaceConfig
from .contracts import SymbolSpec
from .pacing import Pacer
from .storage import BAR_COLS, empty_bars
from .contracts import SymbolSpec, exchange_candidates

log = logging.getLogger(__name__)

BENIGN_CODES = {2103, 2104, 2106, 2107, 2108, 2157, 2158, 10167, 10275}

PACING_HINTS = ("pacing violation", "pacing", "max rate of messages")
NODATA_HINTS = ("hmds query returned no data", "query returned no data",
                "no data found", "no historical data")
CONNECTIVITY_CODES = (1100, 1101, 1102, 2110)
CONTRACT_HINTS = ("no security definition",)
CONTINUOUS_HINTS = ("setting end date/time for continuous future",)   # erreur 10339
SUBSCRIPTION_HINTS = ("not subscribed", "no market data permissions")

class ContractError(RuntimeError): ...
class HistoricalError(RuntimeError): ...


@dataclass
class _Err:
    t: float
    req_id: int
    code: int
    text: str


class IBHistoricalClient:
    def __init__(self, ib_cfg: IBConfig, pace_cfg: PaceConfig):
        self.cfg = ib_cfg
        self.pace_cfg = pace_cfg
        self.pacer = Pacer(pace_cfg.min_interval, pace_cfg.max_requests, pace_cfg.window)
        self.ib = IB()
        self._errors: deque[_Err] = deque(maxlen=500)
        self.ib.errorEvent += self._on_error

    # ---------- cycle de vie ----------
    def connect(self) -> None:
        if self.ib.isConnected():
            return
        log.info("Connexion %s:%s (clientId=%s)", self.cfg.host, self.cfg.port,
                 self.cfg.client_id)
        self.ib.connect(self.cfg.host, self.cfg.port, clientId=self.cfg.client_id,
                        timeout=20, readonly=self.cfg.readonly, account=self.cfg.account)

    def close(self) -> None:
        if self.ib.isConnected():
            self.ib.disconnect()

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    def _ensure_connected(self) -> None:
        if self.ib.isConnected():
            return
        log.warning("Connexion perdue -> reconnexion")
        for i in range(5):
            try:
                self.connect()
                return
            except Exception as e:
                log.warning("Reconnexion %d/5 échouée : %s", i + 1, e)
                time.sleep(5 * (i + 1))
        raise HistoricalError("Impossible de se reconnecter à TWS/Gateway")

    # ---------- erreurs ----------
    def _on_error(self, reqId, errorCode, errorString, contract):
        self._errors.append(_Err(time.monotonic(), reqId, errorCode, str(errorString)))
        if errorCode in BENIGN_CODES:
            log.debug("IBKR info [%s] %s", errorCode, errorString)
        elif errorCode in CONNECTIVITY_CODES:
            log.warning("Connectivité IBKR [%s] %s", errorCode, errorString)
        else:
            log.debug("IBKR reqId=%s code=%s : %s", reqId, errorCode, errorString)

    def _errors_since(self, t0: float) -> list[str]:
        return [e.text for e in self._errors if e.t >= t0]

    @staticmethod
    def _match(texts: list[str], hints) -> bool:
        return any(h in t.lower() for t in texts for h in hints)

    # ---------- contrat ----------
    def qualify(self, spec: SymbolSpec) -> tuple[SymbolSpec, Contract]:
        last_err = ""
        for ex in exchange_candidates(spec):
            cand = spec.with_exchange(ex)
            c = cand.to_contract()
            try:
                res = self.ib.qualifyContracts(c)
            except Exception as e:
                res, last_err = [], str(e)
            valid = [x for x in (res or [])
                     if x is not None and getattr(x, "conId", 0)]  # ib_async peut renvoyer [None]
            if valid:
                c = valid[0]
                log.info("%s -> conId=%s %s %s @ %s", cand.raw, c.conId, c.secType,
                         c.localSymbol or c.symbol, c.exchange)
                return cand, c
            log.debug("Qualification échouée : %s @ %s", cand.symbol, ex)
            self.ib.sleep(0.4)

        if spec.kind == "contfuture":
            log.warning("CONTFUT non qualifié (%s) -> requête historique directe", spec.to_contract())
            return spec, spec.to_contract()
        raise ContractError(f"Contrat introuvable : {spec.raw} "
                            f"(exchanges testés : {exchange_candidates(spec)}) {last_err}")

    # ---------- requête ----------
    def fetch(self, contract: Contract, *, end: datetime | None, duration: str,
              bar_size: str, what_to_show: str, use_rth: bool) -> pd.DataFrame:
        """end=None -> '' (= maintenant). Retourne un DataFrame indexé en UTC."""
        end_arg = "" if end is None else end.astimezone(timezone.utc)
        last = ""
        for attempt in range(1, self.pace_cfg.max_retries + 1):
            self._ensure_connected()
            self.pacer.wait()
            t0 = time.monotonic()
            bars, exc = None, None
            try:
                bars = self.ib.reqHistoricalData(
                    contract,
                    endDateTime=end_arg,
                    durationStr=duration,
                    barSizeSetting=bar_size,
                    whatToShow=what_to_show,
                    useRTH=use_rth,
                    formatDate=2,          # dates UTC pour l'intraday
                    keepUpToDate=False,
                    chartOptions=[],
                    timeout=self.cfg.timeout,
                )
            except Exception as e:         # timeout, RequestError, socket, etc.
                exc = e

            texts = ([str(exc)] if exc else []) + self._errors_since(t0)

            if self._match(texts, PACING_HINTS):
                pause = self.pace_cfg.backoff * attempt
                log.warning("Pacing violation -> pause %.0f s (essai %d/%d)",
                            pause, attempt, self.pace_cfg.max_retries)
                time.sleep(pause)
                continue
            if self._match(texts, CONTRACT_HINTS):
                raise ContractError(f"Contrat refusé par IBKR : {contract} "
                                    f"({' | '.join(texts)})")
            if self._match(texts, CONTINUOUS_HINTS):
                raise ContractError(
                    "CONTFUT n'accepte pas endDateTime (erreur 10339) : historique récent "
                    f"seulement. Utilisez l'alias {contract.symbol} (chaîne de contrats datés) "
                    f"ou future:{contract.symbol}:<YYYYMMDD>.")
            if self._match(texts, SUBSCRIPTION_HINTS):
                log.warning("Abonnement de données possiblement manquant "
                            "(CME Globex pour MES, CBOE indices pour SPX/VIX) : %s",
                            " | ".join(texts))
            if bars:
                return self._to_frame(bars)
            if self._match(texts, NODATA_HINTS):
                return empty_bars()
            if exc is not None or texts:
                last = " | ".join(texts) or "réponse vide"
                log.warning("Requête échouée (%s) -> essai %d/%d",
                            last, attempt, self.pace_cfg.max_retries)
                time.sleep(min(5 * attempt, 30))
                continue
            return empty_bars()            # vide sans erreur = fenêtre sans données
        raise HistoricalError(f"Échec après {self.pace_cfg.max_retries} essais : {last}")

    @staticmethod
    def _to_frame(bars) -> pd.DataFrame:
        recs = []
        for b in bars:
            d = b.date
            if isinstance(d, datetime):
                ts = pd.Timestamp(d)
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            else:                          # barres quotidiennes -> minuit UTC
                ts = pd.Timestamp(d, tz="UTC")
            recs.append((ts, b.open, b.high, b.low, b.close, b.volume,
                         getattr(b, "barCount", None), getattr(b, "average", None)))
        df = pd.DataFrame(recs, columns=["ts"] + BAR_COLS).set_index("ts")
        df = df.astype("float64").sort_index()
        return df[~df.index.duplicated(keep="last")]