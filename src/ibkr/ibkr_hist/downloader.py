"""Orchestration : planification par blocs, skip du cache, écriture, rapport."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timezone

import pandas as pd

from .client import IBHistoricalClient
from .config import CHUNK_BY_BAR, JobConfig
from .contracts import resolve
from .storage import ParquetStore, as_utc

log = logging.getLogger(__name__)
UTC = timezone.utc
CHUNK_DAYS = {"1 D": 1, "2 D": 2, "1 W": 7, "2 W": 14, "1 M": 30, "1 Y": 365}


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
                reports.append(self.download(t))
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

    # ---------- coeur ----------
    def download(self, ticker: str) -> Report:
        spec = resolve(ticker, what_to_show=self.job.what_to_show)
        spec, contract = self.client.qualify(spec)
        bar = self.job.bar_size
        chunk = self.job.chunk or CHUNK_BY_BAR.get(bar)
        if chunk not in CHUNK_DAYS:
            raise ValueError(f"Chunk non supporté ({chunk}); valeurs : {list(CHUNK_DAYS)}")
        step = pd.Timedelta(days=CHUNK_DAYS[chunk])

        end = as_utc(self.job.end or datetime.now(UTC))
        start = end - pd.Timedelta(days=int(round(self.job.years * 365.25)))
        rep = Report(key=spec.key, bar_size=bar, start=start, end=end)

        skip_we = self.job.skip_weekends
        if skip_we is None:
            skip_we = spec.kind in ("index", "stock")   # pas pour les futures (session du dimanche)

        today = datetime.now(UTC).date()
        cursor = end.ceil("D")                          # blocs alignés sur minuit UTC
        empty_streak = 0

        log.info("[%s] début : %s -> %s (chunk=%s, RTH=%s, %s)",
                 spec.key, start.date(), end.date(), chunk, self.job.use_rth,
                 spec.what_to_show)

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
                cursor = block_start
                continue

            now = pd.Timestamp.now(tz="UTC")
            df = self.client.fetch(
                contract,
                end=None if cursor > now else cursor.to_pydatetime(),
                duration=chunk, bar_size=bar,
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

        self.store.write_meta(spec.key, bar, {
            "ticker": spec.raw, "contract": spec.meta(),
            "con_id": getattr(contract, "conId", None),
            "local_symbol": getattr(contract, "localSymbol", ""),
            "bar_size": bar, "what_to_show": spec.what_to_show,
            "use_rth": self.job.use_rth, "chunk": chunk,
            "requested_start": start.isoformat(), "requested_end": end.isoformat(),
            "updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "stopped_early": rep.stopped_early,
        })
        log.info(rep.summary())
        return rep