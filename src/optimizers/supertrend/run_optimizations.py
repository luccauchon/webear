try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
from optimizers.supertrend.realtime_and_backtest_hyperparameter_search_optuna import entry
from types import SimpleNamespace


if __name__ == "__main__":
    _g_kwargs = {"dataset_id": "day", "ticker": "^GSPC", "st_multiplier": (2, 2), "dte": (5, 21), "trim_start_n": 6464,
                 "n_optuna_trials":8000, "train_test_split":0.9, "n_splits":5, "rolling_function":"tscv", "min_trades_per_fold":12, "variance_penalty_factor":1,
                 "output_dir": "optimization_lot_1"}
    _str_runs = []
    def _run(**_base_args):
        results_optimization = entry(args=SimpleNamespace(**(_g_kwargs | _base_args)))
        _base_args.update({"optimization":False, "verify_parity": True, "filepath": results_optimization["model_path"], "clip_n": 6000})
        results_verification=entry(args=SimpleNamespace(**(_g_kwargs | _base_args)))
        assert 0 == results_verification["n_mismatch"] and 0 == results_verification["n_entry_mismatch"] and 0 == results_verification["n_exit_mismatch"]
        _str = (f"📊 [Train: {results_optimization['model_to_save']['train_start']} ➔ {results_optimization['model_to_save']['train_end']}] | [Test: {results_optimization['model_to_save']['test_start']} ➔ {results_optimization['model_to_save']['test_end']}] | "
                f"TEST WR: {results_optimization['test_stats']['win_rate']:.1%} / Dens: {results_optimization['test_stats']['density']:.1%} | "
                f"TRAIN WR: {results_optimization['train_stats']['win_rate']:.1%} / Dens: {results_optimization['train_stats']['density']:.1%}")
        return _str
    _str_runs.append(_run(**{"optimize": True, "rolling_function": "walk-forward"}))
    _str_runs.append(_run(**{"optimize": True, "rolling_function": "tcsv"}))
    for _abc in [6, 24, 48]:  _str_runs.append(_run(**{"optimize": True, "rolling_function": "walk-forward", "min_trades_per_fold": _abc}))
    for _abc in [6, 24, 48]:  _str_runs.append(_run(**{"optimize": True, "rolling_function": "tcsv", "min_trades_per_fold": _abc}))
    print(_str_runs)

