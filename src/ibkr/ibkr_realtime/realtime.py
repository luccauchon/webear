"""Données IBKR du jour même, à la minute, en heure de New York.

Snapshot rafraîchi à chaque appel (reqHistoricalData endDateTime="") :
  - actions/indices (SPY, SPX...) : de l'ouverture RTH 09:30 NY à maintenant ;
  - futures (ES, NQ...) : de minuit NY à maintenant (session ~23 h).
Colonnes Open, High, Low, Close, Volume, Bar_count, Average (même schéma
qu'ibkr_hist.assemble) ; index ts en America/New_York.

    from ibkr_realtime import get_realtime
    df = get_realtime()                 # SPX, 1 min, 09:30 -> maintenant (volume SPY)
    df = get_realtime("ES")             # future : 00:00 -> maintenant
    df = get_realtime("SPY", "5 mins")  # autre taille de chandelle

    from ibkr_realtime import fetch_today
    df = fetch_today("ES", with_history=True)   # + historique concaténé (IBKR_HIST)

    from ibkr_realtime import stream_realtime
    stream_realtime("SPX", on_bar=lambda bar, new: print(bar["Close"].iloc[0]),
                    max_seconds=60)             # chandelle 1 min poussée en continu

CLI : python -m ibkr_realtime SPY --port 7496 --account U22094866
      python -m ibkr_realtime SPX --stream --seconds 60
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

try:
    from ibkr_hist.assemble import assemble_symbol
    from ibkr_hist.client import ContractError, HistoricalError, IBHistoricalClient
    from ibkr_hist.config import CHUNK_BY_BAR, IBConfig, PaceConfig
    from ibkr_hist.contracts import SymbolSpec, resolve
    from ibkr_hist.downloader import FUT_DURATION_BUMP
    from ibkr_hist.futures import front_month, list_contracts, spec_for
    from ibkr_hist.storage import BAR_COLS, empty_bars
except ImportError:      # importé comme ibkr.ibkr_realtime depuis src/
    from ibkr.ibkr_hist.assemble import assemble_symbol
    from ibkr.ibkr_hist.client import ContractError, HistoricalError, IBHistoricalClient
    from ibkr.ibkr_hist.config import CHUNK_BY_BAR, IBConfig, PaceConfig
    from ibkr.ibkr_hist.contracts import SymbolSpec, resolve
    from ibkr.ibkr_hist.downloader import FUT_DURATION_BUMP
    from ibkr.ibkr_hist.futures import front_month, list_contracts, spec_for
    from ibkr.ibkr_hist.storage import BAR_COLS, empty_bars

try:
    from constants import IBKR_HIST
except ImportError:
    # CLI lancé depuis src/ibkr : src/ (où vit constants.py) n'est pas dans le path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from constants import IBKR_HIST

log = logging.getLogger(__name__)
NY = "America/New_York"

# Indice sans volume négocié -> proxy ETF usuel (surchargeable via volume_from)
DEFAULT_VOLUME_PROXY = {"SPX": "SPY"}


def _session_params(spec: SymbolSpec, today: pd.Timestamp,
                    session_start: str | None,
                    bar_size: str) -> tuple[pd.Timestamp, bool, str]:
    is_fut = spec.kind in ("future", "contfuture")
    if session_start:
        t = pd.Timestamp(session_start)          # "HH:MM" ou "HH:MM:SS"
        start_ny = today + (t - t.normalize())
    else:
        start_ny = today if is_fut else today + pd.Timedelta(hours=9, minutes=30)
    use_rth = not is_fut and session_start is None
    # durée comptée en SÉANCES chez IBKR : on bump pour couvrir minuit NY (futures)
    # ou la session étendue (useRTH=False), même après 18:00
    base = CHUNK_BY_BAR.get(bar_size, "1 D")
    duration = FUT_DURATION_BUMP.get(base, base) if (is_fut or not use_rth) else base
    return start_ny, use_rth, duration


def _fetch_session(client: IBHistoricalClient, spec: SymbolSpec,
                   session_start: str | None = None,
                   bar_size: str = "1 min") -> tuple[pd.DataFrame, SymbolSpec]:
    """Barres du jour (NY, minuscules BAR_COLS) + spec résolue (front-month si continu)."""
    today = pd.Timestamp.now(tz=NY).normalize()
    start_ny, use_rth, duration = _session_params(spec, today, session_start, bar_size)
    if spec.kind == "contfuture":
        # contrat daté front-month : volume réel, pas de quirks CONTFUT
        contracts = list_contracts(client.ib, spec.symbol, spec.exchange)
        if not contracts:
            raise ContractError(f"Aucune échéance IBKR pour {spec.symbol}")
        spec = spec_for(front_month(contracts), spec.what_to_show)
    spec, contract = client.qualify(spec)
    log.info("%s : %s -> barres %s depuis %s (RTH=%s, durée=%s)", spec.raw,
             contract.localSymbol or contract.symbol, bar_size, start_ny, use_rth, duration)
    df = client.fetch(contract, end=None, duration=duration, bar_size=bar_size,
                      what_to_show=spec.what_to_show, use_rth=use_rth)
    if df.empty:
        return empty_bars(), spec
    df = df.tz_convert(NY)
    return df.loc[df.index >= start_ny, BAR_COLS], spec


def fetch_today(symbol: str, ib_cfg: IBConfig | None = None, *,
                bar_size: str = "1 min",
                session_start: str | None = None,
                with_history: bool = False, data_dir: str = IBKR_HIST,
                volume_from: str | None = None,
                pace_cfg: PaceConfig | None = None,
                client: IBHistoricalClient | None = None) -> pd.DataFrame:
    """Barres du jour même (NY), de session_start à maintenant (taille bar_size).

    session_start : "HH:MM" NY ; défaut 09:30 pour actions/indices, 00:00 pour
    les futures. with_history : concatène l'historique du cache (assemble_symbol
    sur data_dir, défaut IBKR_HIST de constants.py) ; le temps réel gagne sur les
    timestamps communs. Sans cache historique, temps réel seul (avertissement).
    volume_from : symbole dont le volume remplace la colonne Volume, aligné par
    timestamp (NaN si barre absente), comme dans assemble_symbol. Défaut : SPY
    pour SPX (indice non négocié) ; "" pour désactiver.
    client : IBHistoricalClient déjà connecté (sinon connexion temporaire avec
    ib_cfg ; défaut clientId=22 pour ne pas percuter le downloader hist).
    """
    spec = resolve(symbol)
    if volume_from is None:
        volume_from = DEFAULT_VOLUME_PROXY.get(spec.symbol) if spec.kind == "index" else None

    owns_client = client is None
    if owns_client:
        client = IBHistoricalClient(ib_cfg or IBConfig(client_id=22),
                                    pace_cfg or PaceConfig())
    try:
        if owns_client:
            client.connect()
        out, spec = _fetch_session(client, spec, session_start, bar_size)
        if volume_from and not out.empty:
            vdf, _ = _fetch_session(client, resolve(volume_from), bar_size=bar_size)
            if vdf.empty:
                log.warning("Volume %s : aucune barre aujourd'hui -> NaN", volume_from)
            out = out.copy()
            out["volume"] = vdf["volume"].reindex(out.index)
    finally:
        if owns_client:
            client.close()

    out.index = out.index.tz_convert(NY)
    out.index.name = "ts"
    out.columns = [c[:1].upper() + c[1:] for c in out.columns]

    if with_history:
        try:
            hist = assemble_symbol(spec.symbol, data_dir, bar_size=bar_size, tz=NY,
                                   volume_from=volume_from or None)
        except FileNotFoundError:
            if volume_from:
                log.warning("Historique de %s absent -> volume historique non joint",
                            volume_from)
                try:
                    hist = assemble_symbol(spec.symbol, data_dir, bar_size=bar_size, tz=NY)
                except FileNotFoundError:
                    hist = None
            else:
                hist = None
            if hist is None:
                log.warning("Pas d'historique pour %s dans %s -> temps réel seul",
                            spec.symbol, data_dir)
                return out
        if hist.empty:
            return out
        if out.empty:
            return hist
        combined = pd.concat([hist, out])
        # dédoublonner AVANT le tri : sort_index (quicksort) n'est pas stable et
        # mélangerait l'ordre hist/temps réel ; concaténé en dernier, le temps
        # réel doit gagner sur les timestamps communs
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined.sort_index()
    return out


def get_realtime(symbol: str = "SPX", bar_size: str = "1 min",
                 ib_cfg: IBConfig | None = None, *,
                 session_start: str | None = None,
                 volume_from: str | None = None,
                 pace_cfg: PaceConfig | None = None,
                 client: IBHistoricalClient | None = None) -> pd.DataFrame:
    """Valeurs temps réel du jour même pour un ticker (défaut SPX, chandelle 1 min).

    Snapshot rafraîchi à chaque appel, SANS historique (pour l'historique + jour,
    voir fetch_today(with_history=True)). Index ts en America/New_York, colonnes
    Open, High, Low, Close, Volume, Bar_count, Average.
    Actions/indices depuis 09:30 NY ; futures depuis minuit NY.
    volume_from : défaut SPY pour SPX (indice non négocié) ; "" pour désactiver.
    ib_cfg : IBConfig(port=..., account=..., client_id=...) ; défaut port 7496,
    clientId 22. client : connexion IBHistoricalClient existante à réutiliser.

        from ibkr_realtime import get_realtime
        df = get_realtime()                # SPX 1 min du jour, volume SPY
        df = get_realtime("ES")            # E-mini S&P, depuis minuit NY
        df = get_realtime("SPY", "5 mins")
    """
    return fetch_today(symbol, ib_cfg, bar_size=bar_size,
                       session_start=session_start, volume_from=volume_from,
                       pace_cfg=pace_cfg, client=client)


def stream_realtime(symbol: str = "SPX", ib_cfg: IBConfig | None = None, *,
                    bar_size: str = "1 min",
                    on_bar=None,
                    use_rth: bool | None = None,
                    max_seconds: float | None = None,
                    pace_cfg: PaceConfig | None = None,
                    client: IBHistoricalClient | None = None):
    """Stream les chandelles temps réel d'un ticker (défaut SPX, 1 min).

    Abonnement IBKR `reqHistoricalData(keepUpToDate=True)` : la barre en cours
    est mise à jour en continu et les nouvelles barres sont poussées (pas de
    polling, pas de limite 60 req/10 min sur les mises à jour). Nécessite
    l'abonnement de données temps réel du contrat.

    on_bar(bar: pd.DataFrame, has_new_bar: bool) : appelé à chaque mise à jour ;
    bar = la dernière chandelle (1 ligne, index ts NY, colonnes Open/High/Low/
    Close/Volume/Bar_count/Average). has_new_bar=True quand une nouvelle minute
    commence, False quand la barre en cours évolue. Si None : affiche la barre.
    use_rth : défaut True pour actions/indices, False pour futures.
    max_seconds : durée du stream (None = illimité, arrêt par Ctrl+C).
    client : connexion IBHistoricalClient existante à réutiliser.

    Bloque jusqu'à max_seconds / Ctrl+C / déconnexion, puis annule l'abonnement.

        from ibkr_realtime import stream_realtime
        def ma_strategie(bar, has_new_bar):
            print(bar.index[0], bar["Close"].iloc[0], "nouvelle" if has_new_bar else "maj")
        stream_realtime("SPX", on_bar=ma_strategie, max_seconds=60)

    Note : le volume d'un indice (SPX) est nul en propre ; streamez "SPY" pour
    le volume, ou utilisez get_realtime() (volume SPY joint) en polling.
    """
    spec = resolve(symbol)
    owns_client = client is None
    if owns_client:
        client = IBHistoricalClient(ib_cfg or IBConfig(client_id=22),
                                    pace_cfg or PaceConfig())
    try:
        if owns_client:
            client.connect()
        if spec.kind == "contfuture":
            contracts = list_contracts(client.ib, spec.symbol, spec.exchange)
            if not contracts:
                raise ContractError(f"Aucune échéance IBKR pour {spec.symbol}")
            spec = spec_for(front_month(contracts), spec.what_to_show)
        spec, contract = client.qualify(spec)

        is_fut = spec.kind in ("future", "contfuture")
        rth = (not is_fut) if use_rth is None else use_rth
        base = CHUNK_BY_BAR.get(bar_size, "1 D")
        duration = FUT_DURATION_BUMP.get(base, base) if (is_fut or not rth) else base

        client.pacer.wait()
        try:
            bars = client.ib.reqHistoricalData(
                contract, endDateTime="", durationStr=duration,
                barSizeSetting=bar_size, whatToShow=spec.what_to_show, useRTH=rth,
                formatDate=2, keepUpToDate=True, chartOptions=[],
                timeout=client.cfg.timeout)
        except Exception as e:
            raise HistoricalError(
                f"Streaming {symbol} indisponible ({e}) — abonnement de données "
                f"temps réel requis pour ce contrat ?") from e
        if not bars:
            raise HistoricalError(
                f"Streaming {symbol} : aucune barre — abonnement temps réel "
                f"manquant ou marché fermé ?")
        log.info("Streaming %s [%s] : %d barres initiales, abonnement actif "
                 "(Ctrl+C pour arrêter)", symbol, bar_size, len(bars))

        def emit(has_new_bar: bool) -> None:
            df = client._to_frame([bars[-1]])
            df.index = df.index.tz_convert(NY)
            df.index.name = "ts"
            df.columns = [c[:1].upper() + c[1:] for c in df.columns]
            if on_bar is not None:
                on_bar(df, has_new_bar)
            else:
                print(df.to_string(header=False), flush=True)

        def handler(_bars, has_new_bar: bool) -> None:
            emit(has_new_bar)

        bars.updateEvent += handler
        emit(True)                                  # état initial (barre en cours)
        try:
            deadline = None if max_seconds is None else time.monotonic() + max_seconds
            while client.ib.isConnected():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                client.ib.sleep(0.5)                # pompe la boucle -> événements
        except KeyboardInterrupt:
            log.info("Streaming interrompu (Ctrl+C)")
        finally:
            bars.updateEvent -= handler
            client.ib.cancelHistoricalData(bars)
    finally:
        if owns_client:
            client.close()


def _main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m ibkr_realtime",
        description="Barres du jour même en heure de New York (snapshot IBKR).")
    p.add_argument("symbol", nargs="?", default="SPX",
                   help="SPX (défaut), SPY, ES, NQ... ou future:ES:20270319")
    p.add_argument("--bar", default="1 min", help="taille de chandelle (défaut '1 min')")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7496)
    p.add_argument("--account", default="")
    p.add_argument("--client-id", type=int, default=22)
    p.add_argument("--session-start", default=None,
                   help='"HH:MM" NY (défaut : 09:30 actions/indices, 00:00 futures)')
    p.add_argument("--with-history", action="store_true",
                   help="concatène l'historique du cache (assemble_symbol)")
    p.add_argument("--data-dir", default=IBKR_HIST)
    p.add_argument("--volume-from", default=None,
                   help="symbole source du volume (défaut : SPY pour SPX ; '' pour désactiver)")
    p.add_argument("--stream", action="store_true",
                   help="streaming temps réel (abonnement keepUpToDate) au lieu du snapshot")
    p.add_argument("--seconds", type=float, default=None,
                   help="durée du stream en secondes (défaut : illimité, Ctrl+C)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    cfg = IBConfig(host=args.host, port=args.port, account=args.account,
                   client_id=args.client_id)
    if args.stream:
        stream_realtime(args.symbol, cfg, bar_size=args.bar, max_seconds=args.seconds)
        return 0
    df = fetch_today(args.symbol, cfg, bar_size=args.bar, session_start=args.session_start,
                     with_history=args.with_history, data_dir=args.data_dir,
                     volume_from=args.volume_from)
    if df.empty:
        print(f"{args.symbol} : aucune barre aujourd'hui "
              f"(marché fermé ou avant l'ouverture ?)")
        return 0
    print(f"\n{args.symbol} [{args.bar}] : {len(df)} barres, "
          f"{df.index.min()} -> {df.index.max()}")
    print(df.head(3))
    print(df.tail(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
