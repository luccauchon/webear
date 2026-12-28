"""Assemblage des fichiers jour du cache en un DataFrame unique par symbole.

Sélectionne les bons dossiers (ES -> FUT_ES_CME_<expiry>, SPX -> IDX_SPX_CBOE),
charge tous les jours non vides et concatène en ordre chronologique. Pour les
futures, chaque contrat daté est restreint à sa fenêtre de détention (calendrier
de roll de futures.py) : aucun chevauchement même si des téléchargements se
recouvrent. Prix BRUTS, non ajustés aux rolls (sauts de prix aux rolls).

    from ibkr_hist.assemble import assemble_symbol
    df = assemble_symbol("ES", r"D:\\Finance\\data\\ibkr\\hist")
    df = assemble_symbol("SPX", r"D:\\Finance\\data\\ibkr\\hist", start="2026-12-01")
    df = assemble_symbol("SPX", r"D:\\Finance\\data\\ibkr\\hist", tz="America/New_York")
    df = assemble_symbol("SPX", r"D:\\Finance\\data\\ibkr\\hist", tz="America/New_York",
                         volume_from="SPY")   # volume SPY aligné sur les barres SPX

CLI : python -m ibkr_hist.assemble ES --data-dir D:/Finance/data/ibkr/hist
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from ib_async import Future

from .futures import DEFAULT_ROLL_DAYS, roll_instant
from .storage import BAR_COLS, ParquetStore, as_utc, empty_bars

log = logging.getLogger(__name__)

# inverse de contracts.KEY_PREFIX
PREFIX_KIND = {"IDX": "index", "STK": "stock", "FUT": "future",
               "CFUT": "contfuture", "FX": "forex"}


def _parse_key(key: str) -> tuple[str, str, str, str | None] | None:
    """FUT_ES_CME_20261218 -> ('FUT', 'ES', 'CME', '20261218') ; IDX_SPX_CBOE -> expiry None."""
    parts = key.split("_")
    if len(parts) < 3 or parts[0] not in PREFIX_KIND:
        return None
    expiry = parts[3] if parts[0] == "FUT" and len(parts) > 3 else None
    return parts[0], parts[1], parts[2], expiry


def list_symbol_keys(store: ParquetStore, symbol: str,
                     bar_size: str = "1 min") -> list[tuple[str, str | None]]:
    """Dossiers (clé, expiry) correspondant au symbole pour la bar_size demandée.

    Les contrats datés (FUT) ont priorité sur le continu IBKR (CFUT) si les deux
    existent, pour ne pas mélanger deux sources sur la même période.
    """
    bar = bar_size.replace(" ", "")     # même convention que ParquetStore.subdir
    sym = symbol.upper().strip()
    found = []
    for d in sorted(store.root.iterdir()):
        if not d.is_dir() or not (d / bar).is_dir():
            continue
        parsed = _parse_key(d.name)
        if parsed is not None and parsed[1] == sym:
            found.append((d.name, parsed[3]))
    dated = [(k, e) for k, e in found if e is not None]
    return dated or found


def assemble_symbol(symbol: str, data_dir: str | Path = ".", bar_size: str = "1 min",
                    roll_days: int = DEFAULT_ROLL_DAYS,
                    start=None, end=None, tz: str = "UTC",
                    volume_from: str | None = None) -> pd.DataFrame:
    """Un seul DataFrame pour le symbole, tous contrats confondus.

    Colonnes : Open, High, Low, Close, Volume, Bar_count, Average (index ts).
    start/end : bornes optionnelles [start, end), interprétées en UTC.
    roll_days : règle de roll pour borner chaque contrat daté (défaut 8, comme
    au téléchargement). tz : fuseau de l'index en sortie (défaut "UTC" ;
    ex. "America/New_York" — heures d'été/hiver gérées).
    volume_from : symbole déjà téléchargé (ex. "SPY") dont le volume remplace
    la colonne Volume, aligné par timestamp (NaN si barre absente à cet instant).
    Utile pour SPX, dont le volume IBKR est nul (indice non négocié).
    Lève FileNotFoundError si aucun dossier ne correspond (y compris volume_from).
    """
    store = ParquetStore(data_dir)
    bar = bar_size.replace(" ", "")
    keys = list_symbol_keys(store, symbol, bar)
    if not keys:
        raise FileNotFoundError(f"Aucun dossier pour {symbol} [{bar}] dans {store.root}")

    frames = []
    if len(keys) > 1 and all(e is not None for _, e in keys):
        # futures datés : chacun borné à sa fenêtre de détention [roll(prev), roll(self))
        keys = sorted(keys, key=lambda ke: ke[1])
        # roll_instant attend un contrat ; seul lastTradeDateOrContractMonth est utilisé
        rolls = [roll_instant(Future(lastTradeDateOrContractMonth=e), roll_days)
                 for _, e in keys]
        for i, (key, _) in enumerate(keys):
            df = store.load(key, bar)
            if i > 0:
                df = df.loc[df.index >= rolls[i - 1]]
            if i < len(keys) - 1:
                df = df.loc[df.index < rolls[i]]
            log.info("%s : %d barres (fenêtre %s -> %s)", key, len(df),
                     rolls[i - 1].date() if i > 0 else "début",
                     rolls[i].date() if i < len(keys) - 1 else "fin")
            if not df.empty:
                frames.append(df)
    else:
        for key, _ in keys:
            df = store.load(key, bar)
            log.info("%s : %d barres", key, len(df))
            if not df.empty:
                frames.append(df)

    if not frames:
        out = empty_bars()
    else:
        out = pd.concat(frames).sort_index()
        out = out[~out.index.duplicated(keep="first")]
        if start is not None:
            out = out.loc[out.index >= as_utc(start)]
        if end is not None:
            out = out.loc[out.index < as_utc(end)]
        out = out[BAR_COLS]
    out.index = out.index.tz_convert(tz)
    out.columns = [c[:1].upper() + c[1:] for c in out.columns]
    if volume_from is not None and not out.empty:
        vol = assemble_symbol(volume_from, data_dir, bar_size,
                              start=start, end=end, tz=tz)
        out["Volume"] = vol["Volume"].reindex(out.index)
    return out


def _main(argv=None):
    p = argparse.ArgumentParser(description="Assemble un symbole du cache en un DataFrame.")
    p.add_argument("symbol", help="ES, SPX, MES...")
    p.add_argument("--data-dir", default=".")
    p.add_argument("--bar", default="1 min")
    p.add_argument("--roll-days", type=int, default=DEFAULT_ROLL_DAYS)
    p.add_argument("--start", default=None)
    p.add_argument("--end", default=None)
    p.add_argument("--tz", default="UTC", help='fuseau de sortie, ex. "America/New_York"')
    p.add_argument("--volume-from", default=None,
                   help="remplace Volume par celui d'un autre symbole téléchargé (ex. SPY)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = assemble_symbol(args.symbol, args.data_dir, args.bar,
                         args.roll_days, args.start, args.end, tz=args.tz,
                         volume_from=args.volume_from)
    if df.empty:
        print(f"{args.symbol} : aucune barre")
        return
    print(f"\n{args.symbol} [{args.bar.replace(' ', '')}] : {len(df)} barres, "
          f"{df.index.min()} -> {df.index.max()}")
    print(df.head(3))
    print(df.tail(3))


if __name__ == "__main__":
    _main()
