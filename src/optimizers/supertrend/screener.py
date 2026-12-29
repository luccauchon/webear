"""
Filtrage parallèle de modèles Supertrend, puis exécution « realtime » des modèles retenus.

Exemples :
    python filter_and_run.py
    python filter_and_run.py --rdir "D:\\PyCharmProjects\\webear\\src\\optimizers\\supertrend\\__n_optuna_trials2002__..." -j 8
    python filter_and_run.py --dte 5 20 --test-win-rate 0.6 1.0 --st-multiplier 1.0 4.0 --side bear_call
    python filter_and_run.py --min-density 0.05 --min-trend-bars 2 --filter-only
    python filter_and_run.py --action any --side any --verbose
    python filter_and_run.py --action any --side any --trend-stats
"""
try:
    from version import sys__name, sys__version
except ImportError:
    # Fallback: dynamically add parent directory to path if 'version' module isn't found
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
import argparse
import os
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from fnmatch import fnmatch
from types import SimpleNamespace
import textwrap
from tqdm import tqdm
from constants import SUPERTREND_DEFAULT_MODEL
from fetchers.data_factory import factory_load_data
from optimizers.supertrend.realtime_and_backtest_hyperparameter_search_optuna import load_model
from optimizers.supertrend.realtime_and_backtest_hyperparameter_search_optuna import entry as supertrend_entry
from utils import calcul_jours_trading


ANY_TOKENS = {"any", "all", "none", "*"}


# ----------------------------------------------------------------------------- #
# Paramètres CLI
# ----------------------------------------------------------------------------- #
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Filtre les modèles Supertrend d'un répertoire puis exécute ceux retenus en temps réel.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Source / données ---
    parser.add_argument("--rdir", "--dir", dest="rdir", type=str, default=SUPERTREND_DEFAULT_MODEL,
                        help="Répertoire contenant les fichiers de modèles.")
    parser.add_argument("--pattern", type=str, default="*",
                        help="Motif des fichiers à considérer (ex: '*.json', 'sti__*').")
    parser.add_argument("--dataset-id", type=str, default="day",
                        help="Identifiant du dataset passé à factory_load_data.")
    parser.add_argument("--ticker", type=str, default="^GSPC",
                        help="Ticker passé à factory_load_data.")

    # --- Filtres (bornes inclusives pour les ranges) ---
    parser.add_argument("--dte", nargs=2, type=int, metavar=("MIN", "MAX"), default=(5, 20),
                        help="Bornes du DTE (mettre 0 99999 pour ne pas filtrer).")
    parser.add_argument("--test-win-rate", nargs=2, type=float, metavar=("MIN", "MAX"), default=(0.6, 1.0),
                        help="Bornes du win rate en test.")
    parser.add_argument("--train-win-rate", nargs=2, type=float, metavar=("MIN", "MAX"), default=(0.6, 1.0),
                        help="Bornes du win rate en train.")
    parser.add_argument("--min-density", type=float, default=None,
                        help="Densité de trades en test strictement supérieure à cette valeur (ex: 0.05).")
    parser.add_argument("--max-wr-drop", type=float, default=0.05,
                        help="Écart maximal (train_wr - test_wr), en fraction (0.10 = 10 points de %%).")
    parser.add_argument("--st-multiplier", nargs=2, type=float, metavar=("MIN", "MAX"), default=(1.0, 4.0),
                        help="Bornes du multiplicateur Supertrend.")
    parser.add_argument("--min-trend-bars", type=int, default=None,
                        help="min_trend_bars du modèle strictement supérieur à cette valeur.")
    parser.add_argument("--include-all", action="store_true",
                        help="Inclure tous les fichiers")

    # --- Filtres sur le résultat realtime ---
    parser.add_argument("--side", type=str, default="any",
                        help="Côté recherché : bear_call, bull_put ou 'any' (aucun filtre).")
    parser.add_argument("--action", type=str, default="enter",
                        help="Action recherchée : enter, exit, hold, ... ou 'any' (aucun filtre).")

    # --- Exécution ---
    parser.add_argument("-j", "--workers", type=int, default=12,
                        help="Nombre de processus (cœurs) utilisés.")
    parser.add_argument("--filter-only", dest="run_selected_files", action="store_false",
                        help="Ne faire que le filtrage, sans exécuter les modèles en realtime.")
    parser.add_argument("--trend-stats", action="store_true",
                        help="Afficher un résumé des tendances courantes (bull/bear, longueurs, actions) "
                             "de tous les modèles exécutés en realtime, avant le filtre action/side.")
    parser.add_argument("--verbose", action="store_true",
                        help="Afficher les lignes de log du filtrage et les erreurs ignorées.")
    parser.set_defaults(run_selected_files=True)

    args = parser.parse_args(argv)

    # Normalisation : 'any' / 'all' / 'none' => pas de filtre
    if args.side and args.side.lower() in ANY_TOKENS:
        args.side = None
    if args.action and args.action.lower() in ANY_TOKENS:
        args.action = None

    args.workers = max(1, args.workers)
    return args


# ----------------------------------------------------------------------------- #
# Affichage des paramètres
# ----------------------------------------------------------------------------- #
def _f_bool(v):
    return "OUI" if v else "NON"


def _f_pct(v):
    return f"{v:.2%}"


def _f_num(v):
    return f"{v:g}" if isinstance(v, float) else str(v)


def _f_frac(v):
    return f"{v:g}  ({v:.0%})"


def _f_any(v):
    return "any  (aucun filtre)" if v is None else str(v)


def _f_range(fmt):
    def _inner(bounds):
        if bounds is None:
            return "any  (aucun filtre)"
        lo, hi = bounds
        return f"{fmt(lo)}  ..  {fmt(hi)}"
    return _inner


def _f_opt(fmt, prefix=""):
    def _inner(v):
        return "--  (désactivé)" if v is None else f"{prefix}{fmt(v)}"
    return _inner


# (titre de section, ((libellé, dest argparse, formateur), ...))
_PARAM_SECTIONS = (
    ("SOURCE / DONNÉES", (
        ("rdir",           "rdir",               str),
        ("pattern",        "pattern",            str),
        ("dataset_id",     "dataset_id",         str),
        ("ticker",         "ticker",             str),
    )),
    ("FILTRES MODÈLES", (
        ("dte",            "dte",                _f_range(_f_num)),
        ("test_win_rate",  "test_win_rate",      _f_range(_f_pct)),
        ("train_win_rate", "train_win_rate",     _f_range(_f_pct)),
        ("st_multiplier",  "st_multiplier",      _f_range(_f_num)),
        ("min_density",    "min_density",        _f_opt(_f_pct, "> ")),
        ("min_trend_bars", "min_trend_bars",     _f_opt(_f_num, "> ")),
        ("max_wr_drop",    "max_wr_drop",        _f_opt(_f_frac, "<= ")),
    )),
    ("FILTRES REALTIME", (
        ("side",           "side",               _f_any),
        ("action",         "action",             _f_any),
    )),
    ("EXÉCUTION", (
        ("workers (-j)",   "workers",            _f_num),
        ("run realtime",   "run_selected_files", _f_bool),
        ("trend stats",    "trend_stats",        _f_bool),
        ("verbose",        "verbose",            _f_bool),
    )),
)


def print_params(args, width=94):
    """Récapitulatif lisible de tous les paramètres effectifs (après normalisation)."""
    label_w = max(len(lbl) for _, items in _PARAM_SECTIONS for lbl, _, _ in items)
    indent = "    "
    value_col = len(indent) + label_w + 4          # colonne où commence la valeur
    value_w = max(24, width - value_col - 1)       # largeur dispo avant retour à la ligne

    bar, thin = "=" * width, "-" * width

    print(f"\n{bar}")
    print("  SUPERTREND  |  FILTRAGE PARALLÈLE + EXÉCUTION REALTIME")
    print(f"  {datetime.now():%Y-%m-%d %H:%M:%S}  |  pid {os.getpid()}  |  "
          f"{args.workers}/{os.cpu_count()} cœurs")
    print(bar)

    for i, (section, items) in enumerate(_PARAM_SECTIONS):
        if i:
            print(thin)
        print(f"  [ {section} ]")
        for label, key, fmt in items:
            value = fmt(getattr(args, key, None))
            dots = "." * (label_w - len(label) + 2)
            chunks = textwrap.wrap(value, width=value_w,
                                   break_long_words=True, break_on_hyphens=False) or [""]
            print(f"{indent}{label} {dots} {chunks[0]}")
            for chunk in chunks[1:]:                # chemins trop longs : alignés sous la valeur
                print(f"{' ' * value_col}{chunk}")

    mode = "FILTRAGE + REALTIME" if args.run_selected_files else "FILTRAGE SEUL (--filter-only)"
    print(thin)
    print(f"  MODE : {mode}")
    print(f"{bar}\n", flush=True)


# ----------------------------------------------------------------------------- #
# Helpers
# ----------------------------------------------------------------------------- #
def _in_range(value, bounds):
    """True si pas de filtre, sinon MIN <= value <= MAX."""
    if bounds is None:
        return True
    lo, hi = bounds
    return lo <= value <= hi


# ----------------------------------------------------------------------------- #
# Étape 1 : filtrage d'un fichier (exécuté en parallèle)
# ----------------------------------------------------------------------------- #
def process_file(a_file, args):
    try:
        file_path = os.path.join(args.rdir, a_file)
        params, _args, _command_line, model = load_model(file_path)

        start_dt = datetime.fromisoformat(model["test_start"])
        end_dt = datetime.fromisoformat(model["test_end"])
        nb_jours = calcul_jours_trading(start_dt, end_dt)

        st_multiplier = model["st_multiplier"]
        min_trend_bars = model["min_trend_bars"]
        test_density = model["test_stats"]["density"]
        test_winrate = model["test_stats"]["win_rate"]
        train_winrate = model["train_stats"]["win_rate"]
        assert 0<= test_winrate <=1 and 0<= train_winrate <=1
        wr_drop = train_winrate - test_winrate

        log_msg = (
            f"{start_dt.strftime('%Y%m%d')}/{end_dt.strftime('%Y%m%d')} ({nb_jours} jours) | "
            f"TWR: {test_winrate:.2%} ({wr_drop:.2%}), "
            f"N/D: {model['test_stats']['n_trades']}/{test_density:.2%} ({a_file})"
        )

        if getattr(args, "include_all", False): return file_path, log_msg

        if not _in_range(int(params["dte"]), args.dte):
            return None
        if not _in_range(test_winrate, args.test_win_rate):
            return None
        if not _in_range(train_winrate, args.train_win_rate):
            return None
        if not _in_range(st_multiplier, args.st_multiplier):
            return None
        # Comparaisons strictes (comme le script d'origine)
        if args.min_density is not None and test_density <= args.min_density:
            return None
        if args.min_trend_bars is not None and min_trend_bars <= args.min_trend_bars:
            return None
        if args.max_wr_drop is not None and wr_drop > args.max_wr_drop:
            return None

        return file_path, log_msg
    except Exception as exc:
        if args.verbose:
            print(f"[skip] {a_file}: {type(exc).__name__}: {exc}")
        return None


# ----------------------------------------------------------------------------- #
# Étape 2 : exécution realtime d'un modèle (exécuté en parallèle)
# ----------------------------------------------------------------------------- #
def run_realtime_model(file_path, prefetched_df, wanted_side=None, wanted_action="enter", verbose=False, trend_stats=False):
    try:
        results_of_realtime = supertrend_entry(
            args=SimpleNamespace(
                mode="realtime",
                filepath=file_path,
                clip_n=0,
                verbose=False,
                prefetched_df=prefetched_df.copy(),
            )
        )
        if not results_of_realtime:
            return None

        action = results_of_realtime.get("action")
        side = results_of_realtime.get("side")
        matched = ((wanted_action is None or action == wanted_action)
                   and (wanted_side is None or side == wanted_side))
        # --trend-stats : les modèles non retenus par le filtre action/side sont
        # quand même renvoyés (matched=False) pour alimenter les statistiques.
        if not matched and not trend_stats:
            return None

        return results_of_realtime, file_path, matched
    except Exception as exc:
        if verbose:
            print(f"[error] {os.path.basename(file_path)}: {type(exc).__name__}: {exc}")
        return None


# ----------------------------------------------------------------------------- #
# Statistiques des tendances courantes (--trend-stats)
# ----------------------------------------------------------------------------- #
def print_trend_summary(records, width=94):
    """Résumé des tendances courantes (trend / trend_bars) de tous les modèles exécutés.

    `records` = dicts realtime collectés AVANT le filtre action/side.
    """
    bar, thin = "=" * width, "-" * width
    print(f"\n{bar}")
    if not records:
        print("  STATISTIQUES DES TENDANCES : aucun résultat realtime.")
        print(bar, flush=True)
        return

    n_total = len(records)
    by_trend = {"bull": [], "bear": [], "none": []}
    for r in records:
        by_trend.setdefault(r.get("trend") or "none", []).append(r)
    lengths = {t: [int(r.get("trend_bars") or 0) for r in recs] for t, recs in by_trend.items()}

    print(f"  STATISTIQUES DES TENDANCES COURANTES  |  {n_total} modèles realtime (avant filtre action/side)")
    print(bar)

    # --- Répartition bull / bear / none ---
    print("  [ RÉPARTITION DES TENDANCES ]")
    max_count = max(len(recs) for recs in by_trend.values())
    for label in ("bull", "bear", "none"):
        n = len(by_trend[label])
        # '#' plutôt que '█' : sûr même si stdout est redirigé (cp1252 sur Windows).
        hist = "#" * round(40 * n / max_count) if max_count else ""
        print(f"    {label:<5} {n:>5}  ({n / n_total:6.2%})  {hist}")

    # --- Longueurs de la tendance actuelle (trend_bars) ---
    print(thin)
    print("  [ LONGUEUR DE LA TENDANCE ACTUELLE (trend_bars) ]")
    print(f"    {'type':<6}{'n':>6}{'min':>6}{'médiane':>10}{'moyenne':>10}{'max':>6}")
    for label, lens in (("bull", lengths["bull"]), ("bear", lengths["bear"]),
                        ("total", lengths["bull"] + lengths["bear"])):
        if not lens:
            continue
        print(f"    {label:<6}{len(lens):>6}{min(lens):>6}"
              f"{statistics.median(lens):>10.1f}{statistics.mean(lens):>10.1f}{max(lens):>6}")

    # --- Distribution des longueurs par tranches ---
    print(thin)
    print("  [ DISTRIBUTION DES LONGUEURS (barres) ]")
    print(f"    {'barres':<8}{'bull':>16}{'bear':>16}")
    for label, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4-7", 4, 7),
                          ("8-15", 8, 15), ("16-30", 16, 30), (">30", 31, None)):
        cells = []
        for t in ("bull", "bear"):
            lens = lengths[t]
            n = sum(1 for x in lens if x >= lo and (hi is None or x <= hi))
            cells.append(f"{n} ({n / len(lens):.1%})" if lens else "--")
        print(f"    {label:<8}{cells[0]:>16}{cells[1]:>16}")

    # --- Croisement tendance × action ---
    actions = sorted({r.get("action") or "?" for r in records})
    print(thin)
    print("  [ TENDANCE × ACTION ]")
    print(f"    {'trend':<7}" + "".join(f"{a:>9}" for a in actions))
    for label in ("bull", "bear", "none"):
        counts = Counter(r.get("action") or "?" for r in by_trend[label])
        print(f"    {label:<7}" + "".join(f"{counts.get(a, 0):>9}" for a in actions))

    # --- Autres informations disponibles dans les dicts realtime ---
    print(thin)
    print("  [ AUTRES INFORMATIONS ]")
    side_counts = Counter(r.get("side") for r in records if r.get("side"))
    if side_counts:
        print("    côtés (positions)    : " + " | ".join(f"{s}: {n}" for s, n in sorted(side_counts.items())))
    for label in ("bull", "bear"):
        wrs = [float(r.get("test_winrate") or 0.0) for r in by_trend[label]]
        if wrs:
            print(f"    win rate test ({label}) : {statistics.mean(wrs):.2%} en moyenne")
    mtb_counts = Counter(r.get("min-trend-bars") for r in records if r.get("min-trend-bars") is not None)
    if mtb_counts:
        print("    min-trend-bars       : " + " | ".join(f"{v}: {n} modèles" for v, n in sorted(mtb_counts.items())))
    print(bar, flush=True)


# ----------------------------------------------------------------------------- #
# Orchestration
# ----------------------------------------------------------------------------- #
def entry(argv=None):
    args = parse_args(argv)

    print_params(args)
    if not os.path.isdir(args.rdir):
        raise SystemExit(f"Répertoire introuvable : {args.rdir}")

    all_files = [
        f for f in os.listdir(args.rdir)
        if os.path.isfile(os.path.join(args.rdir, f)) and fnmatch(f, args.pattern)
    ]

    # --- PREMIÈRE BOUCLE PARALLÈLE : FILTRAGE ---
    print(f"Filtrage de {len(all_files)} fichiers sur {args.workers} cœurs...")
    selected_files = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures_filter = {
            executor.submit(process_file, a_file, args): a_file
            for a_file in all_files
        }
        for future in tqdm(as_completed(futures_filter), total=len(futures_filter),
                           desc="Filtering models", disable=False):
            result = future.result()
            if result is not None:
                file_path, log_msg = result
                if args.verbose:
                    print(log_msg)
                selected_files.append(file_path)

    print(f"{'=' * 80}")
    print(f"Selected {len(selected_files)} files / {len(all_files)}")

    if not args.run_selected_files or not selected_files:
        return []

    # --- DONNÉES PRÉCHARGÉES (une seule fois, partagées aux workers) ---
    prefetched_df = factory_load_data(
        _dataset_id=args.dataset_id,
        _ticker=args.ticker,
        _args={"remove_multi_index": True, "realtime": True},
    )

    # --- DEUXIÈME BOUCLE PARALLÈLE : EXÉCUTION ---
    selected_files.sort()
    print(f"Exécution de supertrend_entry sur {args.workers} cœurs...")
    collected_actions = []
    trend_records = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures_run = {
            executor.submit(
                run_realtime_model, file_path, prefetched_df,
                args.side, args.action, args.verbose, args.trend_stats,
            ): file_path
            for file_path in selected_files
        }
        for future in tqdm(as_completed(futures_run), total=len(futures_run), desc="Processing models"):
            result = future.result()
            if result is not None:
                results_of_realtime, file_path, matched = result
                if args.trend_stats:
                    trend_records.append(results_of_realtime)
                if matched:
                    collected_actions.append((results_of_realtime, file_path))

    # --- AFFICHAGE FINAL (trié pour un résultat déterministe) ---
    collected_actions.sort(key=lambda item: item[1])
    for results_of_realtime, file_path in collected_actions:
        if not args.trend_stats: print(f"\n{'=' * 80}")
        # Exemple:
        # {'action': 'enter', 'side': 'bear_call', 'entry_idx': 16341, 'entry_date': Timestamp('2026-12-07 00:00:00'),
        #  'dte': 5, 'exit_days': 3, 'short_strike': 7330.0, 'long_strike': 7370.0, 'credit': 11.99,
        #  'max_loss': 28.01, 'trend_age_at_entry': 1, 'trend': 'bear', 'trend_bars': 1, 'min-trend-bars': 0}
        if not args.trend_stats: print(f"{results_of_realtime} {file_path}")
        if not args.trend_stats: print(f"{'=' * 80}")

    print(f"\n{len(collected_actions)} modèle(s) avec action={args.action or 'any'} / side={args.side or 'any'}")
    if args.trend_stats:
        print_trend_summary(trend_records)
    return collected_actions


if __name__ == "__main__":
    entry()