try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
import time
from utils import str2bool, format_duration, round_price_for_put_credit_spread, round_price_for_call_credit_spread, get_and_clean_stub_dir, get_stub_dir
from fetchers.data_factory import factory_load_data
from datetime import datetime, timedelta
import os
import sys
import joblib
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from datetime import datetime
import pickle
import json
from collections import Counter
import io
from multiprocessing import Process, Queue, freeze_support, Value
import warnings
import argparse
from argparse import Namespace
import os
import time
from utils import format_execution_time
from functools import lru_cache
import math
from types import SimpleNamespace
from optimizers.quantloop.quant_morning_alpha_miner import entry as quant_morning_alpha_miner
from optimizers.quantloop.quant_morning_beta_miner_realtime_and_backtesting import entry as quant_morning_beta_miner
import json


def _parse_arguments():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=False, help='Verbose output')
    # Ticker de l'actif financier (ex: ^GSPC)
    parser.add_argument('--ticker', type=str, default="^GSPC", help="Ticker de l'actif à analyser.")

    # Identifiant du dataset à charger
    parser.add_argument('--dataset-id', type=str, default="intraday_1min", help="ID du dataset à charger.")

    parser.add_argument('--nb-worker', type=int, default=12, help="Nombre de workers pour l'évaluation parallèle.")
    return parser.parse_args()


def entry(args):
    # TODO precompiler le dataset au debut et le reutiliser partout. Bon aussi pour shipper chez casir.
    ###########################################################################
    # Experiences
    ###########################################################################
    dataset_id = "intraday-1min"
    ticker = "^GSPC"
    style_execution = "trader_style"
    nb_worker = 4

    experience = "abcd" # phase_2__twr00.943056_td00.058792
    phase_1__target_definition = "last_morning_close_as_level"  # Ne pas changer
    phase_1__limit_feature_dim = 15
    phase_1__seuils = (0.00030, -0.00060)
    phase_1__nb_worker = nb_worker
    phase_1__st1 = "09:30"
    phase_1__st2 = "10:00"
    phase_1__increment_for_st2 = 5
    phase_1__timedelta_for_et1, phase_1__timedelta_for_et2 = 1, 30
    phase_1__max_for_et1 = "14:00"
    phase_1__train_ratio = 0.8
    phase_1__ema_9=9
    phase_1__ema_21=21
    phase_1__rsi_14=14
    phase_1__macd_5=5

    experience = "abcde" #
    phase_1__target_definition = "last_morning_close_as_level"  # Ne pas changer
    phase_1__limit_feature_dim = 15
    phase_1__seuils = (0.00060, -0.00060)
    phase_1__nb_worker = nb_worker
    phase_1__st1 = "09:30"
    phase_1__st2 = "10:00"
    phase_1__increment_for_st2 = 5
    phase_1__timedelta_for_et1, phase_1__timedelta_for_et2 = 1, 60
    phase_1__max_for_et1 = "14:00"
    phase_1__train_ratio = 0.8
    phase_1__ema_9 = 9
    phase_1__ema_21 = 21
    phase_1__rsi_14 = 14
    phase_1__macd_5 = 5

    ###########################################################################
    # Phase 1
    ###########################################################################
    _tmp_str = f"{phase_1__st1}{phase_1__st2}{phase_1__max_for_et1}_{phase_1__limit_feature_dim}{phase_1__increment_for_st2}{phase_1__timedelta_for_et1}{phase_1__timedelta_for_et2}"
    _tmp_str = f"{_tmp_str}{phase_1__ema_9}{phase_1__ema_21}{phase_1__rsi_14}{phase_1__macd_5}".replace(":","x")
    phase_1__output_dir = get_stub_dir(os.path.join(experience, f"phase_1__{phase_1__seuils}__{_tmp_str}"))

    # Conversion en objets datetime pour manipuler le temps facilement
    _fmt = "%H:%M"
    _st2_dt = datetime.strptime(phase_1__st2, _fmt)
    for i in range(1, 99999):
        # Calcul des variables de la phase
        phase_1__st2 = _st2_dt.strftime(_fmt)
        assert phase_1__max_for_et1 < "16:00"
        _et1_dt = _st2_dt + timedelta(minutes=phase_1__timedelta_for_et1)
        phase_1__et1 = _et1_dt.strftime(_fmt)
        if phase_1__et1 > phase_1__max_for_et1: break

        _et2_dt = _et1_dt + timedelta(minutes=phase_1__timedelta_for_et2)
        phase_1__et2 = _et2_dt.strftime(_fmt)

        # Affichage du résultat
        print(f"[Phase_1]  {phase_1__st1} | {phase_1__st2} | {phase_1__et1} | {phase_1__et2}")
        assert phase_1__seuils[0] > 0
        seuil_pos, et_gt_open = phase_1__seuils[0], 1
        output_dir = os.path.join(phase_1__output_dir, f"{phase_1__st1}_{phase_1__st2}__{phase_1__et1}_{phase_1__et2}".replace(":","x"))
        if os.path.exists(output_dir) and os.listdir(output_dir):
            _st2_dt += timedelta(minutes=phase_1__increment_for_st2)
            continue  # Les données sont déjà présentes
        quant_morning_alpha_miner(args=SimpleNamespace(target_definition=phase_1__target_definition, ema9=phase_1__ema_9, ema21=phase_1__ema_21,rsi14=phase_1__rsi_14,macd5=phase_1__macd_5,
                                                       limit_feature_dim=phase_1__limit_feature_dim, n_split=phase_1__train_ratio,
                                                       seuil_pos=seuil_pos,style_execution=style_execution,
                                                       et_gt_open=et_gt_open, dataset_id=dataset_id, ticker=ticker,
                                                       et1=phase_1__et1,et2=phase_1__et2,st1=phase_1__st1,st2=phase_1__st2,
                                                       nb_worker=phase_1__nb_worker,
                                                       output_dir=output_dir))
        assert phase_1__seuils[1] < 0
        seuil_pos, et_gt_open = phase_1__seuils[1], 0
        quant_morning_alpha_miner(args=SimpleNamespace(target_definition=phase_1__target_definition, ema9=phase_1__ema_9, ema21=phase_1__ema_21,rsi14=phase_1__rsi_14,macd5=phase_1__macd_5,
                                                       limit_feature_dim=phase_1__limit_feature_dim, n_split=phase_1__train_ratio,
                                                       seuil_pos=seuil_pos, style_execution=style_execution,
                                                       et_gt_open=et_gt_open, dataset_id=dataset_id, ticker=ticker,
                                                       et1=phase_1__et1, et2=phase_1__et2, st1=phase_1__st1, st2=phase_1__st2,
                                                       nb_worker=phase_1__nb_worker,
                                                       output_dir=output_dir))

        _st2_dt += timedelta(minutes=phase_1__increment_for_st2)

    ###########################################################################
    # Phase 2
    ###########################################################################
    phase_2__nb_worker = nb_worker
    phase__2__results = {}
    for a_dir in os.listdir(phase_1__output_dir):
        a_dir = os.path.join(phase_1__output_dir, a_dir)
        if not os.path.isdir(a_dir): continue
        print(f"[Phase 2] Processing {a_dir}")
        result = quant_morning_beta_miner(args=SimpleNamespace(style_execution=style_execution, ticker=ticker,
                                                               extract_experiences_configuration=a_dir,
                                                               nb_worker=phase_2__nb_worker, verbose=False))
        phase__2__results.update(result)
    test_win_rate = float(np.mean([v["test_win_rate"] for k, v in phase__2__results.items() if v["test_density"] != 0]))
    test_density = float(np.mean([v["test_density"] for k, v in phase__2__results.items()]))
    phase_2__output_dir = get_stub_dir(os.path.join(experience, f"phase_2__twr{test_win_rate:09.6f}_td{test_density:09.6f}"))
    output_file_path = os.path.join(phase_2__output_dir, "phase_2_results.json")
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump(phase__2__results, f, indent=4, ensure_ascii=False)
    output_file_path = os.path.join(phase_2__output_dir, f"test_win_rate_{test_win_rate:09.6f}___test_density_{test_density:09.6f}.txt")
    with open(output_file_path, "w", encoding="utf-8") as f:
        json.dump({"test_win_rate": test_win_rate, "test_density": test_density}, f, indent=4, ensure_ascii=False)
    return {"test_win_rate": test_win_rate, "test_density": test_density}


if __name__ == "__main__":
    freeze_support()
    args = _parse_arguments()
    entry(args=args)