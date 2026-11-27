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
    kwargs = {"dataset_id": "day", "ticker": "^GSPC", "st_multiplier": (2,2), "dte": (5,21), "trim_start_n": 6464,
              "n_optuna_trials":20, "train_test_split":0.9, "n_splits":5, "rolling_function":"tscv", "min_trades_per_fold":12, "variance_penalty_factor":1}

    base_args = {"optimize": True, "rolling_function": "tscv"}
    results_optimization = entry(args=SimpleNamespace(**(kwargs | base_args)))

    base_args = {"verify_parity": True, "filepath": results_optimization["model_path"], "clip_n": 5000}
    entry(args=SimpleNamespace(**(kwargs | base_args)))