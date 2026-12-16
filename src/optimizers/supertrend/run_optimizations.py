try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
from optimizers.supertrend.realtime_and_backtest_hyperparameter_search_optuna import entry as entry_point_supertrend
from types import SimpleNamespace
import time
import sys
import re
from multiprocessing import freeze_support, Lock, Process, Queue, Value
import traceback


def _worker_processor(use_cases__shared, master_cmd__shared, out__shared):
    # Attendre le Go du master
    while True:
        with master_cmd__shared.get_lock():
            if 0 != master_cmd__shared.value:
                break
        time.sleep(0.333)

    def _run(**_base_args):
        results_optimization = entry_point_supertrend(args=SimpleNamespace(**_base_args))
        _base_args.update({"optimize": False, "verify_parity": True, "filepath": results_optimization["model_path"], "clip_n": _base_args["trim_start_n"]-500})
        results_verification = entry_point_supertrend(args=SimpleNamespace(**_base_args))
        _warn_str = '🔴' if not (0 == results_verification["n_mismatch"] and 0 == results_verification["n_entry_mismatch"] and 0 == results_verification["n_exit_mismatch"]) else ''
        _str = (f"📊{_warn_str}[Train: {results_optimization['model_to_save']['train_start'].strftime("%Y%m%d")} ➔ {results_optimization['model_to_save']['train_end'].strftime("%Y%m%d")}] |"
                f" [Test: {results_optimization['model_to_save']['test_start'].strftime("%Y%m%d")} ➔ {results_optimization['model_to_save']['test_end'].strftime("%Y%m%d")}] | "
                f"TEST WR: {results_optimization['test_stats']['win_rate']:.1%} / Dens: {results_optimization['test_stats']['density']:.1%} | "
                f"TRAIN WR: {results_optimization['train_stats']['win_rate']:.1%} / Dens: {results_optimization['train_stats']['density']:.1%}")
        return _str

    # Traitement des requêtes
    all_results_computed = []
    while True:
        selected_use_case = {}
        try:
            selected_use_case = use_cases__shared.get(timeout=5.)
        except:
            pass  # Queue is empty or no more items within timeout
        if 0 == len(selected_use_case): break
        try:
            all_results_computed.append(_run(**selected_use_case))
        except Exception as eeee:
            print(eeee)
            traceback.print_exc()

    out__shared.put(all_results_computed)


def entry():
    ###########################################################################
    #
    ###########################################################################
    nb_worker = 6
    _g_kwargs = {"dataset_id": "day", "ticker": "^GSPC", "st_multiplier": (2, 2), "dte": (5, 21), "trim_start_n": 6464,
                 "n_optuna_trials": 2002, "train_test_split": 0.9, "n_splits": 5, "rolling_function": "tscv", "variance_penalty_factor": 1,
                 "output_dir": "optimization_lot"}

    ###########################################################################
    #
    ###########################################################################
    _g_kwargs.update({"output_dir": f"__"
                                    f"n_optuna_trials{_g_kwargs['n_optuna_trials']}__"
                                    f"train_test_split{_g_kwargs['train_test_split']}__"
                                    f"trim_start_n{_g_kwargs['trim_start_n']}__"
                                    f"variance_penalty_factor{_g_kwargs['variance_penalty_factor']}__"
                                    f""})
    data_from_workers = []
    # Construction des cas à traiter
    use_cases = []
    for _rf in ["walk-forward", "tscv", "min-trend", "trend-respect"]:
        for _min_trades_per_fold in [5, 10, 20, 40]:
            for _st_multiplier in [(2,2), (0., 0.), (0.5,0.5), (1,1), (2,3), (2,4)]:
                for _dte in [(5, 21), (20, 20), (15, 15), (10, 10), (5, 5), (2, 2)]:
                    for _min_trend_bars in [0, 5, 10, 20]:
                        use_cases.append(_g_kwargs | {"optimize": True, "rolling_function": _rf, "min_trades_per_fold": _min_trades_per_fold,
                                                      "st_multiplier": _st_multiplier, "dte": _dte, "min_trend_bars": _min_trend_bars})
    # Variables partagées
    use_cases__shared, master_cmd__shared = Queue(), Value("i", 0)
    out__shared = [Queue(1) for k in range(0, nb_worker)]
    # Lancement des workers
    for k in range(0, nb_worker):
        p = Process(target=_worker_processor, args=(use_cases__shared, master_cmd__shared, out__shared[k],))
        p.start()
    # Envoie les informations aux workers pour traitement
    # Préparation des lots de travail
    for use_case in use_cases:
        use_cases__shared.put(use_case)
    # Autoriser les workers à traiter
    with master_cmd__shared.get_lock():
        master_cmd__shared.value = 1
    # Récupération des résultats
    for k in range(0, nb_worker):
        data_from_workers.extend(out__shared[k].get())

    ###########################################################################
    #
    ###########################################################################
    liste_triee = sorted(data_from_workers, key=lambda x: float(re.search(r"TEST WR:\s*([\d.]+)", x).group(1)))
    print("\n".join(liste_triee))


if __name__ == "__main__":
    freeze_support()
    entry()
