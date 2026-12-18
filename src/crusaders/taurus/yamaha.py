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
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import numpy as np
import pandas as pd
from functools import lru_cache
from numba import njit, prange
import math
from pathlib import Path
import copy
import matplotlib.pyplot as plt
from typing import Optional, Tuple
import pickle
import argparse
from utils import get_filename_for_dataset, send_html_email
from fetchers.data_factory import factory_load_data
import os
import warnings
import optuna
from sklearn.model_selection import TimeSeriesSplit
from constants import GET_EMAILS, TITLE_WEBEAR, CLAUSE_NON_RESPONSABILITE, GET_SUBJECT
from datetime import datetime
import sys
from tqdm import tqdm
from argparse import Namespace
from optimizers.oerh.realtime_and_backtest_hyperparameter_search_optuna import entry as oerh_entry_point
from optimizers.apcs.realtime_and_backtest_hyperparameter_search_optuna import entry as apcs_entry_point
from optimizers.autotune.realtime_and_backtest_hyperparameter_search_optuna import entry as autotune_entry_point
from optimizers.dgdr.realtime_and_backtest_hyperparameter_search_optuna import entry as dgdr_entry_point
from utils import get_taurus_v1_models, get_taurus_v2_models, get_next_step, round_price_for_put_credit_spread, compute_break_even_credit
from crusaders.taurus.yamaha_backtesting import entry as yamaha_backtesting


def setup_argparse() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--production-setup", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--version", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument('--clip-n', type=int, default=0, help="Do a .iloc[:-n] on the loaded dataset. A value of greater than 0 enable it.")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=False, help='Verbose output')
    return parser


def entry(args):
    verbose = False
    def dual_print(message, buffer_str):
        print(message)
        return buffer_str + "\n" + message
    trade_detected = False
    msg_str = ""
    spread_width = 500
    func_models = get_taurus_v1_models
    version = getattr(args, "version", "v2")
    if version == "v2": func_models = get_taurus_v2_models
    ###########################################################################
    # APCS
    ###########################################################################
    msg_str = dual_print(f"Models APCS", msg_str)
    apcs_models = func_models()["apcs"]
    for model_name, model_info in apcs_models.items():
        model_path = model_info["filepath"]
        config = Namespace(realtime=True, model_path=model_path, use_realtime_data=True, verbose=verbose, return_values_as_dict=True, clip_n=0)
        result_apcs = apcs_entry_point(args=config)
        if 1 == result_apcs['signal']:
            msg_str = dual_print(result_apcs, msg_str)
            trade_detected = True

    ###########################################################################
    # DGDR
    ###########################################################################
    msg_str = dual_print(f"Models DGDR", msg_str)
    dgdr_models = func_models()["dgdr"]
    for model_name, model_info in dgdr_models.items():
        model_path = model_info["filepath"]
        config = Namespace(realtime=True, model_path=model_path, use_realtime_data=True, verbose=verbose, return_values_as_dict=True, clip_n=0)
        result_dgdr = dgdr_entry_point(args=config)
        if 1 == result_dgdr['signal']:
            msg_str = dual_print(result_dgdr, msg_str)
            trade_detected = True

    ###########################################################################
    # AUTOTUNE
    ###########################################################################
    msg_str = dual_print(f"Models AutoTune", msg_str)
    autotune_models = func_models()["autotune"]
    for model_name, model_info in autotune_models.items():
        model_path = model_info["filepath"]
        config = Namespace(realtime=True, model_path=model_path, use_realtime_data=True, verbose=verbose, return_values_as_dict=True, clip_n=0)
        result_autotune = autotune_entry_point(args=config)
        if 0 != result_autotune["signal"]:
            msg_str = dual_print("\t"+result_autotune["status_message"], msg_str)
            trade_detected = True

    ###########################################################################
    # OERH
    ###########################################################################
    msg_str = dual_print(f"Models OERH", msg_str)
    oerh_models = func_models()["oerh"]
    for model_name, model_info in oerh_models.items():
        model_path = model_info["filepath"]
        config = Namespace(realtime=True, model_path=model_path, use_realtime_data=True, verbose=verbose, return_values_as_dict=True, clip_n=getattr(args, "clip_n", 0))
        result_oerh = oerh_entry_point(args=config)
        emoji = "🟢" if result_oerh["signal"] == 1 else "🔴"
        if 1 == result_oerh["signal"]:
            lookahead_bars = result_oerh['lookahead_bars']
            entry_price = result_oerh['current_price'] * (1 + result_oerh['threshold_pct'])
            assert math.isclose(entry_price, result_oerh['target_price'], abs_tol=0.1)
            assert result_oerh['dataset_id'] == "day"
            if 'long_accuracy::any_half_B' == result_oerh['metric_target_type']:
                date_future_t_lookahead = get_next_step(the_date=result_oerh['current_date'], dataset_id=result_oerh['dataset_id'], nn=lookahead_bars//2)
            elif 'long_accuracy::exact' == result_oerh['metric_target_type']:
                date_future_t_lookahead = get_next_step(the_date=result_oerh['current_date'], dataset_id=result_oerh['dataset_id'], nn=lookahead_bars)
            else: assert False, f"{result_oerh['metric_target_type']}  {model_path}"
            now = datetime.now().strftime("%Y%m%d_%Hh%Mm%Ss")
            test_win_rate = result_oerh["val_win_rate"]
            str_strike_price = f"{round_price_for_put_credit_spread(entry_price):.0f}"
            if 0 == getattr(args, "clip_n", 0):
                assert datetime.strptime(result_oerh['current_date'], "%Y-%m-%d").strftime("%Y%m%d") == datetime.now().strftime("%Y%m%d")
            days_to_expiration = get_next_step(the_date=result_oerh['current_date'], dataset_id=result_oerh['dataset_id'], nn=lookahead_bars).strftime("%Y%m%d")
            break_even = compute_break_even_credit(test_win_rate,spread_width)
            msg_str = dual_print(f"\t{emoji}Today @{result_oerh['current_date']} , buy a Put Credit Spread located at {str_strike_price} expiring on {days_to_expiration} (LA of {lookahead_bars}B), "
                                 f"and get profit starting on {date_future_t_lookahead.strftime("%Y%m%d")} , "
                                 f"targetting that price shall be above {str_strike_price} at that point on, grabbing time decay.\n\t"
                                 f"Model has a {test_win_rate:.1%} Test Win Rate. Break Even is {break_even:.0f}$ for {spread_width:.0f}$ Credit Spread", msg_str)
            trade_detected = True
        else:
            if verbose: msg_str = dual_print(f"\t{model_name} ({Path(model_path).stem}) has not triggered a signal", msg_str)

    if trade_detected:
        dct_results = yamaha_backtesting(args=Namespace(retro_bars_n=90, version=version, verbose=False))
        destinataires = GET_EMAILS() if args.production_setup else GET_EMAILS(dev=True)
        msg_str += f"\n\nBACKTESTING\n{dct_results['txt']['oerh']}"
        send_html_email(destinataires=destinataires, sujet=GET_SUBJECT(f"YAMAHA {version}", args.production_setup), corps=msg_str)


if __name__ == "__main__":
    parser = setup_argparse()
    args = parser.parse_args()
    entry(args)