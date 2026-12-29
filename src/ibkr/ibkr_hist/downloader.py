"""Orchestration : planification par blocs, skip du cache, écriture, rapport.

Les aliases futures (ES, MES...) sont téléchargés en chaîne de contrats DATÉS
(un par fenêtre de roll, voir futures.py) : IBKR refuse endDateTime sur CONTFUT
(erreur 10339), donc l'historique long n'est accessible que par contrats datés.
La forme explicite `contfut:ES` garde le comportement CONTFUT (fenêtre récente).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone

import pandas as pd

from .client import ContractError, IBHistoricalClient
from .config import CHUNK_BY_BAR, JobConfig
from .contracts import SymbolSpec, resolve
from .futures import plan_chain
from .storage import ParquetStore, as_utc

log = logging.getLogger(__name__)
UTC = timezone.utc
CHUNK_DAYS = {"1 D": 1, "2 D": 2, "1 W": 7, "2 W": 14, "1 M": 30, "1 Y": 365}
# Futures : la durée IBKR est comptée en SÉANCES (1 D = 1 session, pas 24 h).
# Une requête finissant à minuit UTC ne couvre sinon que la dernière heure de la
# veille (ouverture 23:00 UTC) -> on demande une séance de plus que le bloc.
FUT_DURATION_BUMP = {"1 D": "2 D", "1 W": "2 W", "1 M": "2 M"}


@dataclass
class Report:
    key: str
    bar_size: str
    start: pd.Timestamp
    end: pd.Timestamp
    days_planned: int = 0
    days_skipped: int = 0
    days_downloaded: int = 0
    days_empty: int = 0
    rows: int = 0
    stopped_early: str = ""

    def summary(self) -> str:
        s = (f"{self.key} [{self.bar_size}] {self.start.date()} -> {self.end.date()} | "
             f"jours: {self.days_planned} (cachés {self.days_skipped}, "
             f"téléchargés {self.days_downloaded}, vides {self.days_empty}) | "
             f"{self.rows} barres")
        return s + (f" | ARRÊT: {self.stopped_early}" if self.stopped_early else "")


class Downloader:
    def __init__(self, client: IBHistoricalClient, store: ParquetStore, job: JobConfig):
        self.client, self.store, self.job = client, store, job

    def run(self, tickers: list[str]) -> list[Report]:
        reports = []
        for t in tickers:
            try:
                reports.extend(self.download(t))
            except Exception as e:
                log.error("Échec pour %s : %s", t, e)
        return reports

    # ---------- helpers ----------
    def _missing_days(self, key: str, days: list[date]) -> list[date]:
        out = []
        for d in days:
            st = self.store.status(key, self.job.bar_size, d)
            if st == "missing" or self.job.force or (st == "empty" and self.job.refresh_empty):
                out.append(d)
        return out

    def _write_meta(self, spec: SymbolSpec, contract, bar: str, chunk: str,
                    start: pd.Timestamp, end: pd.Timestamp, rep: Report,
                    extra: dict | None = None) -> None:
        meta = {
            "ticker": spec.raw, "contract": spec.meta(),
            "con_id": getattr(contract, "conId", None),
            "local_symbol": getattr(contract, "localSymbol", ""),
            "bar_size": bar, "what_to_show": spec.what_to_show,
            "use_rth": self.job.use_rth, "chunk": chunk,
            "requested_start": start.isoformat(), "requested_end": end.isoformat(),
            "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "stopped_early": rep.stopped_early,
        }
        if extra:
            meta.update(extra)
        self.store.write_meta(spec.key, bar, meta)

    # ---------- coeur ----------
    def download(self, ticker: str) -> list[Report]:
        spec = resolve(ticker, what_to_show=self.job.what_to_show)
        bar = self.job.bar_size
        chunk = self.job.chunk or CHUNK_BY_BAR.get(bar)
        if chunk not in CHUNK_DAYS:
            raise ValueError(f"Chunk non supporté ({chunk}); valeurs : {list(CHUNK_DAYS)}")

        end = as_utc(self.job.end or datetime.now(UTC))
        start = end - pd.Timedelta(days=int(round(self.job.years * 365.25)))

        if spec.kind == "contfuture":
            return self._download_chain(spec, start, end, bar, chunk)

        spec, contract = self.client.qualify(spec)
        rep = Report(key=spec.key, bar_size=bar, start=start, end=end)
        log.info("[%s] début : %s -> %s (chunk=%s, RTH=%s, %s)",
                 spec.key, start.date(), end.date(), chunk, self.job.use_rth,
                 spec.what_to_show)
        self._download_window(spec, contract, start, end, rep)
        self._write_meta(spec, contract, bar, chunk, start, end, rep)
        log.info(rep.summary())
        return [rep]

    def _download_chain(self, spec: SymbolSpec, start: pd.Timestamp, end: pd.Timestamp,
                        bar: str, chunk: str) -> list[Report]:
        """CONTFUT -> contrats datés, un segment contigu par fenêtre de détention."""
        segs = plan_chain(self.client.ib, spec.symbol, start, end,
                          exchange=spec.exchange, roll_days=self.job.roll_days,
                          what_to_show=spec.what_to_show)
        if not segs:
            raise ContractError(f"Aucune échéance IBKR pour {spec.symbol} "
                                f"(exchange={spec.exchange}) -> chaîne impossible")
        log.info("[%s] chaîne : %d contrats datés (roll=%d j)",
                 spec.raw, len(segs), self.job.roll_days)

        reports = []
        for seg in reversed(segs):                      # récent -> ancien (reprise naturelle)
            sspec, contract = self.client.qualify(seg.spec)
            rep = Report(key=sspec.key, bar_size=bar, start=seg.start, end=seg.end)
            log.info("[%s] début : %s -> %s (chunk=%s, RTH=%s, %s)",
                     sspec.key, seg.start.date(), seg.end.date(), chunk,
                     self.job.use_rth, sspec.what_to_show)
            self._download_window(sspec, contract, seg.start, seg.end, rep)
            self._write_meta(sspec, contract, bar, chunk, seg.start, seg.end, rep,
                             extra={"chain_of": spec.raw, "roll_days": self.job.roll_days})
            log.info(rep.summary())
            reports.append(rep)
            if rep.stopped_early:
                log.warning("[%s] profondeur d'historique atteinte -> arrêt de la chaîne",
                            spec.raw)
                break
        return reports

    def _download_window(self, spec: SymbolSpec, contract, start: pd.Timestamp,
                         end: pd.Timestamp, rep: Report) -> None:
        """Remonte [start, end) par blocs alignés sur minuit UTC, avec skip du cache."""
        bar = self.job.bar_size
        chunk = self.job.chunk or CHUNK_BY_BAR.get(bar)
        step = pd.Timedelta(days=CHUNK_DAYS[chunk])
        duration = (FUT_DURATION_BUMP.get(chunk, chunk)
                    if spec.kind in ("future", "contfuture") else chunk)

        skip_we = self.job.skip_weekends
        if skip_we is None:
            skip_we = spec.kind in ("index", "stock")   # pas pour les futures (session du dimanche)

        today = datetime.now(UTC).date()
        cursor = end.ceil("D")                          # blocs alignés sur minuit UTC
        empty_streak = 0

        while cursor > start:
            block_start = max(cursor - step, start)
            days = [ts.date() for ts in pd.date_range(
                block_start.normalize(), cursor - pd.Timedelta(nanoseconds=1), freq="D")]
            if skip_we:
                days = [d for d in days if d.weekday() < 5]
            rep.days_planned += len(days)

            wanted = self._missing_days(spec.key, days)
            if not wanted:                              # === SKIP DISQUE ===
                rep.days_skipped += len(days)
                empty_streak = 0                        # bloc caché = pas de requête : coupe la
                cursor = block_start                    # série de vides (sinon --refresh-empty
                continue                                # accumule les fériés -> faux arrêt profondeur)

            now = pd.Timestamp.now(tz="UTC")
            df = self.client.fetch(
                contract,
                end=None if cursor > now else cursor.to_pydatetime(),
                duration=duration, bar_size=bar,
                what_to_show=spec.what_to_show, use_rth=self.job.use_rth,
            )
            if not df.empty:
                df = df.loc[(df.index >= block_start) & (df.index < cursor)]

            if df.empty:
                empty_streak += 1
                for d in wanted:
                    if d >= today:                      # journée en cours : pas de marqueur figé
                        continue
                    self.store.write_day(spec.key, bar, d, None)
                    rep.days_empty += 1
                log.info("[%s] %s : aucune donnée (vide consécutif %d/%d)",
                         spec.key, block_start.date(), empty_streak, self.job.max_empty_streak)
                if empty_streak >= self.job.max_empty_streak:
                    rep.stopped_early = "IBKR ne renvoie plus rien (profondeur d'historique atteinte)"
                    break
            else:
                empty_streak = 0
                for d in wanted:
                    g = df.loc[df.index.date == d]
                    if g.empty and d >= today:
                        continue
                    n = self.store.write_day(spec.key, bar, d, g)
                    rep.rows += n
                    if n:
                        rep.days_downloaded += 1
                    else:
                        rep.days_empty += 1
                log.info("[%s] %s : %d barres", spec.key, block_start.date(), len(df))

            cursor = block_start
