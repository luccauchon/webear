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
    entry(args=SimpleNamespace(default=True))