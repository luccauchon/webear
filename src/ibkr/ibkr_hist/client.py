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

log = logging.getLogger(__name__)

PACING_HINTS = ("pacing violation", "pacing", "max rate of messages")
NODATA_HINTS = ("hmds query returned no data", "query returned no data",
                "no data found", "no historical data")
CONNECTIVITY_CODES = (1100, 1101, 1102, 2110)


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
                        timeout=20, readonly=self.cfg.readonly)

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
        if errorCode in CONNECTIVITY_CODES:
            log.warning("Connectivité IBKR [%s] %s", errorCode, errorString)
        else:
            log.debug("IBKR reqId=%s code=%s : %s", reqId, errorCode, errorString)

    def _errors_since(self, t0: float) -> list[str]:
        return [e.text for e in self._errors if e.t >= t0]

    @staticmethod
    def _match(texts: list[str], hints) -> bool:
        return any(h in t.lower() for t in texts for h in hints)

    # ---------- contrat ----------
    def qualify(self, spec: SymbolSpec) -> Contract:
        c = spec.to_contract()
        try:
            qualified = self.ib.qualifyContracts(c)
        except Exception as e:
            qualified = []
            log.warning("Qualification impossible pour %s : %s", spec.raw, e)
        if qualified:
            c = qualified[0]
            log.info("%s -> conId=%s %s %s @ %s", spec.raw, c.conId, c.secType,
                     c.localSymbol or c.symbol, c.exchange)
            return c
        if spec.kind == "contfuture":
            log.warning("CONTFUT non qualifié : on tente la requête historique tel quel")
            return c
        raise ContractError(f"Contrat introuvable : {spec.raw} "
                            "(ticker/exchange/abonnements de données à vérifier)")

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