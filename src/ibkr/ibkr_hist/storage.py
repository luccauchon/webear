"""Cache disque : 1 parquet par (symbole, taille de barre, jour UTC).
Un parquet de 0 ligne = journée connue sans données (week-end, férié, avant l'historique).
"""
from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Iterator, Literal

import pandas as pd
import pyarrow.parquet as pq

log = logging.getLogger(__name__)

BAR_COLS = ["open", "high", "low", "close", "volume", "bar_count", "average"]
DayStatus = Literal["missing", "empty", "data"]


def empty_bars() -> pd.DataFrame:
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in BAR_COLS})
    df.index = pd.DatetimeIndex([], tz="UTC", name="ts")
    return df


def as_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class ParquetStore:
    def __init__(self, root: Path | str = "data"):
        self.root = Path(root)

    # ---------- chemins ----------
    def subdir(self, key: str, bar_size: str) -> Path:
        return self.root / key / bar_size.replace(" ", "")

    def path(self, key: str, bar_size: str, day: date) -> Path:
        return self.subdir(key, bar_size) / f"{day.isoformat()}.parquet"

    # ---------- état / écriture ----------
    def status(self, key: str, bar_size: str, day: date) -> DayStatus:
        p = self.path(key, bar_size, day)
        if not p.exists():
            return "missing"
        try:
            n = pq.ParquetFile(p).metadata.num_rows
        except Exception:
            log.warning("Fichier illisible (sera retéléchargé) : %s", p)
            return "missing"
        return "data" if n else "empty"

    def write_day(self, key: str, bar_size: str, day: date,
                  df: pd.DataFrame | None) -> int:
        if df is None or df.empty:
            out = empty_bars()
        else:
            out = df.copy()
            out.index = pd.DatetimeIndex(out.index).tz_convert("UTC")
            out = out.loc[out.index.date == day].sort_index()
            out = out[~out.index.duplicated(keep="last")].reindex(columns=BAR_COLS)
            out.index.name = "ts"
        p = self.path(key, bar_size, day)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        out.to_parquet(tmp, engine="pyarrow", compression="zstd", index=True)
        tmp.replace(p)                      # écriture atomique
        return len(out)

    # ---------- lecture ----------
    def load(self, key: str, bar_size: str = "1 min",
             start=None, end=None) -> pd.DataFrame:
        d = self.subdir(key, bar_size)
        if not d.exists():
            return empty_bars()
        lo = str(as_utc(start).date()) if start is not None else "0000-00-00"
        hi = str(as_utc(end).date()) if end is not None else "9999-99-99"
        frames = []
        for p in sorted(d.glob("*.parquet")):
            if lo <= p.stem <= hi and pq.ParquetFile(p).metadata.num_rows:
                frames.append(pd.read_parquet(p))
        if not frames:
            return empty_bars()
        df = pd.concat(frames).sort_index()
        df = df[~df.index.duplicated(keep="last")]
        if start is not None:
            df = df[df.index >= as_utc(start)]
        if end is not None:
            df = df[df.index < as_utc(end)]
        return df

    # ---------- métadonnées / couverture ----------
    def write_meta(self, key: str, bar_size: str, meta: dict) -> None:
        d = self.subdir(key, bar_size)
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    def _coverage_dir(self, key: str, bar_size: str, d: Path) -> dict:
        files = sorted(d.glob("*.parquet"))
        rows = empty = 0
        for p in files:
            n = pq.ParquetFile(p).metadata.num_rows
            rows += n
            empty += (n == 0)
        return {"key": key, "bar_size": bar_size, "days": len(files),
                "empty_days": empty, "rows": rows,
                "first": files[0].stem if files else "-",
                "last": files[-1].stem if files else "-"}

    def coverage(self, key: str, bar_size: str) -> dict:
        return self._coverage_dir(key, bar_size, self.subdir(key, bar_size))

    def iter_coverage(self) -> Iterator[dict]:
        if not self.root.exists():
            return
        for key_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            for bar_dir in sorted(p for p in key_dir.iterdir() if p.is_dir()):
                mp = bar_dir / "meta.json"
                meta = json.loads(mp.read_text()) if mp.exists() else {}
                yield self._coverage_dir(key_dir.name, meta.get("bar_size", bar_dir.name),
                                         bar_dir)