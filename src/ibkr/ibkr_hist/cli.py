"""Interface ligne de commande."""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from .client import IBHistoricalClient
from .config import CHUNK_BY_BAR, IBConfig, JobConfig, PaceConfig
from .contracts import ALIASES, resolve
from .downloader import Downloader
from .storage import ParquetStore, as_utc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ibkr_hist",
        description="Télécharge l'historique IBKR (1 min par défaut) avec cache disque. "
                    "Les futures (ES, MES...) sont téléchargés en chaîne de contrats datés "
                    "(un dossier par échéance) ; contfut:ES garde le continu IBKR (récent seulement).",
        epilog="Ex.: python -m ibkr_hist SPX VIX ES --years 2 --port 7496")
    p.add_argument("tickers", nargs="*",
                   help="SPX VIX ES ... ou index:SPX:CBOE, future:ES:20270319, contfut:ES")
    p.add_argument("--years", type=float, default=1.0)
    p.add_argument("--bar", default="1 min", help=f"taille de chandelle {list(CHUNK_BY_BAR)}")
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--end", default=None, help="fin (ISO, ex. 2026-12-23), défaut = maintenant")
    p.add_argument("--what-to-show", default=None, help="TRADES, MIDPOINT, BID, ASK...")
    p.add_argument("--rth", action="store_true", help="heures régulières seulement")
    p.add_argument("--chunk", default=None, help="durée par requête (défaut selon --bar)")
    p.add_argument("--force", action="store_true", help="ignore le cache")
    p.add_argument("--refresh-empty", action="store_true", help="retente les journées vides")
    p.add_argument("--max-empty-streak", type=int, default=20)
    p.add_argument("--skip-weekends", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--roll-days", type=int, default=8,
                   help="futures : roll à expiry - N jours (défaut 8, jeudi avant expiry vendredi)")
    # connexion
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7496)
    p.add_argument("--client-id", type=int, default=21)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--account", default="", help="ex. U22094866")
    # débit
    p.add_argument("--min-interval", type=float, default=0.6)
    p.add_argument("--max-requests", type=int, default=60)
    p.add_argument("--window", type=float, default=600.0)
    # divers
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--coverage", action="store_true", help="affiche ce qui est déjà sur disque")
    p.add_argument("--list-aliases", action="store_true")
    p.add_argument("--log-file", type=Path, default=Path("ibkr_hist.log"))
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def setup_logging(log_file: Path, verbose: bool) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s | %(message)s",
                            datefmt="%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
    class _Noise(logging.Filter):
        def filter(self, record):
            msg = record.getMessage()
            return not any(f"Error {c}," in msg for c in (10275, 2104, 2106, 2158, 10167))
    logging.getLogger("ib_async.wrapper").addFilter(_Noise())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_file, args.verbose)
    store = ParquetStore(args.data_dir)

    if args.list_aliases:
        for k, v in sorted(ALIASES.items()):
            print(f"{k:6s} -> {v[0]:10s} {v[1]:6s} @ {v[2]}")
        return 0

    if args.coverage:
        rows = list(store.iter_coverage())
        if not rows:
            print("Aucune donnée sur disque.")
        else:
            print(pd.DataFrame(rows).to_string(index=False))
        return 0

    if not args.tickers:
        build_parser().error("au moins un ticker est requis")

    end = as_utc(args.end) if args.end else None
    job = JobConfig(years=args.years, bar_size=args.bar, what_to_show=args.what_to_show,
                    use_rth=args.rth, end=end.to_pydatetime() if end is not None else None,
                    data_dir=args.data_dir, chunk=args.chunk, force=args.force,
                    refresh_empty=args.refresh_empty, max_empty_streak=args.max_empty_streak,
                    skip_weekends=args.skip_weekends, roll_days=args.roll_days)

    if args.dry_run:
        e = end or as_utc(datetime.utcnow())
        s = e - pd.Timedelta(days=int(round(args.years * 365.25)))
        n_cal = (e.ceil("D") - s.floor("D")).days
        n_bus = len(pd.bdate_range(s, e))
        print(f"Fenêtre : {s} -> {e}")
        print(f"~{n_cal} jours calendrier (~{n_bus} jours ouvrables) par symbole, "
              f"{len(args.tickers)} symbole(s)")
        print(f"Requêtes max ≈ {n_cal * len(args.tickers)} ; "
              f"à {args.max_requests} req/{args.window:.0f}s "
              f"≈ {n_cal * len(args.tickers) / args.max_requests * args.window / 3600:.1f} h")
        for t in args.tickers:
            if resolve(t).kind == "contfuture":
                print(f"{t} : chaîne de contrats datés (roll={args.roll_days} j), "
                      f"1 dossier par échéance")
        return 0

    ib_cfg = IBConfig(host=args.host, port=args.port, client_id=args.client_id,
                      timeout=args.timeout, account=args.account)
    pace_cfg = PaceConfig(min_interval=args.min_interval, max_requests=args.max_requests,
                          window=args.window)
    try:
        with IBHistoricalClient(ib_cfg, pace_cfg) as client:
            reports = Downloader(client, store, job).run(args.tickers)
    except KeyboardInterrupt:
        print("\nInterrompu — les journées déjà écrites sont conservées (relance = reprise).")
        return 130

    print("\n=== RÉSUMÉ ===")
    for r in reports:
        print(r.summary())
    return 0 if reports else 1