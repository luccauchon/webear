try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
import traceback
import time
from utils import str2bool, format_duration, round_price_for_put_credit_spread, round_price_for_call_credit_spread
from optimizers.quantloop.quant_morning_alpha_miner import entry as entry_quant_morning_alpha_miner
from optimizers.quantloop.quant_morning_alpha_miner import TopNEnsembleModel
from fetchers.data_factory import factory_load_data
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


def _parse_arguments():
    parser = argparse.ArgumentParser(description="")
    parser.add_argument('--verbose', action=argparse.BooleanOptionalAction, default=False, help='Verbose output')
    # Ticker de l'actif financier (ex: ^GSPC)
    parser.add_argument('--ticker', type=str, default="^GSPC", help="Ticker de l'actif à analyser.")
    # Identifiant du dataset à charger
    parser.add_argument('--dataset-id', type=str, default="intraday_1min", help="ID du dataset à charger.")
    parser.add_argument('--ibkr', action="store_true", default=False, help="Utilisation des données historiques de IBKR pour créer le dataset.")
    parser.add_argument("--realtime", action="store_true", default=False, help="")
    parser.add_argument("--extract-experiences-configuration", type=str, default=None, help="Extrait st1/st2/et1/et2/seuil-pos des expériences présentes dans le répertoire spécifié")
    parser.add_argument("--models-dir", type=str, default="quant", help="Directory where all the models are located")
    parser.add_argument('--style-execution', type=str, default="option_credit_spread_style", choices=["option_credit_spread_style", "trader_style"], help="Définition du mode d'exécution à utiliser")
    # Fenêtres d'analyse matinale (listes)
    parser.add_argument('--st1', type=str, nargs="+", default=["09:30"], help="Liste des heures de début de la fenêtre d'analyse (HH:MM).")
    parser.add_argument('--st2', type=str, nargs="+", default=["09:45"], help="Liste des heures de fin de la fenêtre d'analyse (HH:MM).")
    # Fenêtres cibles après-midi (listes)
    parser.add_argument('--et1', type=str, nargs="+", default=["15:59"], help="Liste des heures de début de la fenêtre cible (HH:MM).")
    parser.add_argument('--et2', type=str, nargs="+", default=["16:00"], help="Liste des heures de fin de la fenêtre cible (HH:MM).")
    # Définition des cibles (liste de seuils)
    parser.add_argument('--seuil-pos', type=float, nargs="+", default=[0.999], help="Liste des seuils multiplicateurs du Daily Open (ou autre) pour la cible.")
    parser.add_argument('--seuil-pos-atr', type=float, nargs="+", default=None, help="Liste des multiplicateurs ATR signés (mode --seuil-pos-atr du miner). Si fourni, a préséance sur --seuil-pos. Modèles nommés {mult}atr1min.")
    parser.add_argument('--seuil-up', type=float, nargs="+", default=[0.0005], help="")
    parser.add_argument('--seuil-down', type=float, nargs="+", default=[-0.00015], help="")
    parser.add_argument('--seuil-up-atr', type=float, nargs="+", default=None, help="Mode ATR trader_style : multiplicateur ATR signé du TAKE PROFIT (>0). Si fourni, a préséance sur --seuil-up. Modèles nommés {mult}atr1min.")
    parser.add_argument('--seuil-down-atr', type=float, nargs="+", default=None, help="Mode ATR trader_style : multiplicateur ATR signé du STOP LOSS (<0). Si fourni, a préséance sur --seuil-down. Modèles nommés {mult}atr1min.")
    parser.add_argument('--nb-worker', type=int, default=6, help="Nombre de workers pour l'évaluation parallèle.")
    return parser.parse_args()


def _realtime(ticker, st1, st2, et1, et2, seuil_pos, models_dir, verbose, seuil_pos_atr=None):
    df_1minute = factory_load_data(_dataset_id="intraday-1min", _ticker=ticker, _args={"realtime": True})
    if isinstance(df_1minute.columns, pd.MultiIndex): df_1minute.columns = df_1minute.columns.get_level_values(0)
    df_1minute = df_1minute.sort_index()
    winrate_file = os.path.join(models_dir, "win_rate.json")
    if os.path.exists(winrate_file):
        with open(winrate_file, "r", encoding="utf-8") as fichier:
            computed_win_rate = json.load(fichier)
    else:
        computed_win_rate = None
    all_models = _read_models__credit_spread_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_pos=seuil_pos, models_dir=models_dir, seuil_pos_atr=seuil_pos_atr)
    pred_results = _compute_prediction__credit_spread_style(df_=df_1minute, all_models_=all_models, args_=Namespace(et1=et1, et2=et2, st1=st1, st2=st2, seuil_pos=seuil_pos, seuil_pos_atr=seuil_pos_atr, models_dir=models_dir, verbose=verbose))
    result_pcs, result_ccs, best_model_ccs, best_model_pcs = pred_results['result_pcs'], pred_results['result_ccs'], pred_results['best_model_ccs'], pred_results['best_model_pcs']
    groupes_par_jour = list(df_1minute.groupby(df_1minute.index.date))
    date_derniere_journee, df_dernier_jour = groupes_par_jour[-1]
    open_derniere_journee = df_dernier_jour["Open"].iloc[0]
    key_dict = _get_key_from_parameters__credit_spread_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_pos=seuil_pos, seuil_pos_atr=seuil_pos_atr)
    win_rate = [0.] if computed_win_rate is None else [v for k, v in computed_win_rate.items() if key_dict == k]
    assert len(win_rate) == 1, f"La donnees {key_dict} devrait exister dans le fichier {os.path.join(models_dir, 'win_rate.json')}"
    win_rate = win_rate[0]
    #######################################################################
    # Niveau de référence du strike : selon target_definition du modèle
    #   - open_as_level               : Daily Open (comportement historique)
    #   - last_morning_vwap_as_level  : dernier VWAP de la fenêtre st1->st2
    #   - last_morning_close_as_level : dernier Close de la fenêtre st1->st2
    #######################################################################
    target_definition = getattr(best_model_pcs.args, "target_definition", "open_as_level")
    assert getattr(best_model_ccs.args, "target_definition", "open_as_level") == target_definition
    assert target_definition in ["open_as_level", "last_morning_vwap_as_level", "last_morning_close_as_level"], f"target_definition non supporté: {target_definition}"
    if target_definition in ("last_morning_vwap_as_level", "last_morning_close_as_level"):
        st1_morning, st2_morning = best_model_pcs.get_st1_st2()
        assert best_model_ccs.get_st1_st2() == (st1_morning, st2_morning)
        # En realtime, la fenêtre matinale doit être TERMINÉE, sinon le niveau est partiel (strike biaisé)
        heure_fin_fenetre = datetime.strptime(str(st2_morning), "%H:%M").time()
        if df_dernier_jour.index[-1].time() < heure_fin_fenetre:
            if verbose: print(f"[REALTIME] Fenêtre matinale {st1_morning}->{st2_morning} incomplète "
                              f"(dernière barre: {df_dernier_jour.index[-1]}). Aucun signal.")
            return {"action": "PASS", "strike_price": None, "win_rate": win_rate}
        if "last_morning_vwap_as_level" == target_definition:
            prix_reference = _compute_last_morning_vwap(df_dernier_jour, st1_morning, st2_morning)
        else:  # last_morning_close_as_level
            prix_reference = _compute_last_morning_close(df_dernier_jour, st1_morning, st2_morning)
        if prix_reference is None or not np.isfinite(prix_reference):
            if verbose: print(f"[REALTIME] Niveau matinal ({target_definition}) non calculable pour {date_derniere_journee} "
                              f"(volume nul / Close NaN / fenêtre absente). Aucun signal.")
            return {"action": "PASS", "strike_price": None, "win_rate": win_rate}
        if verbose: print(f"[REALTIME] {target_definition} du {date_derniere_journee} ({st1_morning}->{st2_morning}) : {prix_reference}")
    else:
        prix_reference = open_derniere_journee
    # Mode ATR : le strike nécessite l'ATR-14 matinal (bougies 1-min [st1,st2], figé st2) du jour courant.
    atr14 = None
    if getattr(best_model_pcs.args, "seuil_pos_atr", None) is not None:
        st1_morning, st2_morning = best_model_pcs.get_st1_st2()
        assert best_model_ccs.get_st1_st2() == (st1_morning, st2_morning)
        heure_fin_fenetre = datetime.strptime(str(st2_morning), "%H:%M").time()
        if df_dernier_jour.index[-1].time() < heure_fin_fenetre:
            if verbose: print(f"[REALTIME] Fenêtre matinale {st1_morning}->{st2_morning} incomplète pour l'ATR (dernière barre: {df_dernier_jour.index[-1]}). Aucun signal.")
            return {"action": "PASS", "strike_price": None, "win_rate": win_rate}
        atr14 = _compute_morning_atr14(df_dernier_jour, st1_morning, st2_morning)
        if atr14 is None:
            if verbose: print(f"[REALTIME] ATR-14 matinal non calculable pour {date_derniere_journee} (<14 bougies). Aucun signal.")
            return {"action": "PASS", "strike_price": None, "win_rate": win_rate}
        if verbose: print(f"[REALTIME] ATR-14 matinal ({st1_morning}->{st2_morning}) du {date_derniere_journee} : {atr14:.4f}")
    assert best_model_ccs.get_adjusted_strike_price(prix_reference, atr14=atr14) == best_model_pcs.get_adjusted_strike_price(prix_reference, atr14=atr14)
    strike_price = int(best_model_pcs.get_adjusted_strike_price(prix_reference, atr14=atr14))
    win_dict = _compute_win_situation_from_computed_predictions__credit_spread_style(result_pcs=result_pcs, result_ccs=result_ccs, future_price_max=None, future_price_min=None, strike_price=strike_price)
    dict_returned = {"action": win_dict["action"], "strike_price": strike_price, "win_rate": win_rate}
    if verbose: print(f"{dict_returned=}")
    return dict_returned


def _compute_prediction__credit_spread_style(df_, all_models_, args_):
    def get_models_from_parameters(all_models, **kwargs):
        results = []
        for a_model, a_filename in all_models:
            keep_model = True
            for k, v in kwargs.items():
                if isinstance(v, (list, tuple)):
                    if not hasattr(a_model.args, k) or str(getattr(a_model.args, k)) != str(v[0]): keep_model = False
                else:
                    if not hasattr(a_model.args, k) or str(getattr(a_model.args, k)) != str(v): keep_model = False
            if keep_model: results.append((a_model, a_filename))
        return results

    def get_best_model(models):
        # Le protocole idéal pour faire votre choix :
        # 1. Comparez les scores F1 sur le jeu de test de tous vos modèles entraînés.
        # 2. Éliminez les modèles qui montrent un écart trop grand entre la CV et le test (signe de surapprentissage).
        # 3. Sélectionnez le modèle avec le F1-score de test le plus élevé.
        # 4. Bonus : Si deux modèles ont un score de test presque identique (ex: 0.852 vs 0.851), choisissez celui qui a le score de CV le plus stable (variance la plus faible)
        best_model, best_ecart_cv_tf1, best_std_cv = None, 0, 0
        for a_model_, a_filename_ in models:
            # Sélectionnez le modèle avec le F1-score de test le plus élevé.
            if best_model is None or a_model_.get_test_f1_score() > best_model[0].get_test_f1_score():
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
            # Si deux modèles ont un score de test identique, choisissez celui qui a le score de CV le plus stable (variance la plus faible)
            elif a_model_.get_test_f1_score() == best_model[0].get_test_f1_score() and a_model_.get_mean_std_cv_f1_score()[1] < best_std_cv:
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
            # Score de test identique + même std en CV, choisir celui avec le plus de sous-modèles
            elif a_model_.get_test_f1_score() == best_model[0].get_test_f1_score() and a_model_.get_mean_std_cv_f1_score()[1] == best_std_cv and a_model_.n_models_ > best_model[0].n_models_:
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
        return best_model

    _seuil_filter = {"seuil_pos_atr": args_.seuil_pos_atr} if getattr(args_, "seuil_pos_atr", None) is not None else {"seuil_pos": args_.seuil_pos}
    models_for_ccs = get_models_from_parameters(all_models_, **{"st1": args_.st1, "st2": args_.st2, "et1": args_.et1, "et2": args_.et2, **_seuil_filter, "et_gt_open": 0})
    if 0 == len(models_for_ccs): raise Exception(f"Aucun modèle pour le CALL CREDIT SPREAD (et-gt-open=0) dans {getattr(args_, 'models_dir', None)}. Revoir les paramètres utilisés.")
    models_for_pcs = get_models_from_parameters(all_models_, **{"st1": args_.st1, "st2": args_.st2, "et1": args_.et1, "et2": args_.et2, **_seuil_filter, "et_gt_open": 1})
    if 0 == len(models_for_pcs): raise Exception(f"Aucun modèle pour le PUT CREDIT SPREAD (et-gt-open=1) dans {getattr(args_, 'models_dir', None)}. Revoir les paramètres utilisés.")
    best_model_ccs, file_model_ccs = get_best_model(models=models_for_ccs)
    best_model_pcs, file_model_pcs = get_best_model(models=models_for_pcs)
    if getattr(args_, "verbose", False): print(f"{'='*80}\nCALL CREDIT SPREAD\n{'='*80}")
    result_ccs = entry_quant_morning_alpha_miner(args=Namespace(modelfile=file_model_ccs, realtime=True, daily_df_precomputed=df_.copy(), verbose=getattr(args_, "verbose", False)))
    if getattr(args_, "verbose", False): print(f"{'='*80}\nPUT CREDIT SPREAD\n{'='*80}")
    result_pcs = entry_quant_morning_alpha_miner(args=Namespace(modelfile=file_model_pcs, realtime=True, daily_df_precomputed=df_.copy(), verbose=getattr(args_, "verbose", False)))
    return {'result_ccs': result_ccs, 'best_model_ccs': best_model_ccs, 'result_pcs': result_pcs, 'best_model_pcs': best_model_pcs, 'file_model_ccs': file_model_ccs, 'file_model_pcs': file_model_pcs}


def _compute_prediction__trader_style(df_, all_models_, args_):
    def get_models_from_parameters(all_models, **kwargs):
        results = []
        for a_model, a_filename in all_models:
            keep_model = True
            for k, v in kwargs.items():
                target = v[0] if isinstance(v, (list, tuple)) else v
                if not hasattr(a_model.args, k): keep_model = False
                actual = getattr(a_model.args, k)
                if isinstance(target, float) or isinstance(actual, float):
                    try:
                        if not math.isclose(float(actual), float(target), rel_tol=1e-9, abs_tol=1e-9): keep_model = False
                    except (ValueError, TypeError):
                        keep_model = False
                elif str(actual) != str(target):
                    keep_model = False
            if keep_model: results.append((a_model, a_filename))
        return results

    def get_best_model(models):
        # Le protocole idéal pour faire votre choix :
        # 1. Comparez les scores F1 sur le jeu de test de tous vos modèles entraînés.
        # 2. Éliminez les modèles qui montrent un écart trop grand entre la CV et le test (signe de surapprentissage).
        # 3. Sélectionnez le modèle avec le F1-score de test le plus élevé.
        # 4. Bonus : Si deux modèles ont un score de test presque identique (ex: 0.852 vs 0.851), choisissez celui qui a le score de CV le plus stable (variance la plus faible)
        best_model, best_ecart_cv_tf1, best_std_cv = None, 0, 0
        for a_model_, a_filename_ in models:
            # Sélectionnez le modèle avec le F1-score de test le plus élevé.
            if best_model is None or a_model_.get_test_f1_score() > best_model[0].get_test_f1_score():
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
            # Si deux modèles ont un score de test identique, choisissez celui qui a le score de CV le plus stable (variance la plus faible)
            elif a_model_.get_test_f1_score() == best_model[0].get_test_f1_score() and a_model_.get_mean_std_cv_f1_score()[1] < best_std_cv:
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
            # Score de test identique + même std en CV, choisir celui avec le plus de sous-modèles
            elif a_model_.get_test_f1_score() == best_model[0].get_test_f1_score() and a_model_.get_mean_std_cv_f1_score()[1] == best_std_cv and a_model_.n_models_ > best_model[0].n_models_:
                best_model = a_model_, a_filename_
                best_ecart_cv_tf1 = abs(a_model_.get_mean_std_cv_f1_score()[0] - a_model_.get_test_f1_score())
                best_std_cv = a_model_.get_mean_std_cv_f1_score()[1]
        return best_model

    if args_.go_long:
        _up_filter = {"seuil_pos_atr": args_.seuil_up_atr} if getattr(args_, "seuil_up_atr", None) is not None else {"seuil_pos": args_.seuil_up}
        _down_filter = {"seuil_pos_atr": args_.seuil_down_atr} if getattr(args_, "seuil_down_atr", None) is not None else {"seuil_pos": args_.seuil_down}
        models_for_take_profit = get_models_from_parameters(all_models_["seuil_up"],   **{"st1": args_.st1, "st2": args_.st2, "et1": args_.et1, "et2": args_.et2, **_up_filter,   "et_gt_open": 1})  # "MaxHigh"
        models_for_stop_loss   = get_models_from_parameters(all_models_["seuil_down"], **{"st1": args_.st1, "st2": args_.st2, "et1": args_.et1, "et2": args_.et2, **_down_filter, "et_gt_open": 0})  # "MinLow"
    elif args_.go_short:
        assert False
    else:
        assert False
    if 0 == len(models_for_take_profit): raise Exception(f"Aucun modèle pour le TAKE PROFIT dans {getattr(args_, 'models_dir', None)}. Revoir les paramètres utilisés.")
    if 0 == len(models_for_stop_loss): raise Exception(f"Aucun modèle pour le STOP LOSS dans {getattr(args_, 'models_dir', None)}. "
                                                       f"Len(all_models_[seuil_down])={len(all_models_['seuil_down'])}. "
                                                       f"Revoir les paramètres utilisés: "
                                                       f"{({"st1": args_.st1, "st2": args_.st2, "et1": args_.et1, "et2": args_.et2, "seuil_pos": args_.seuil_down, "et_gt_open": 0})}.")
    best_model_take_profit, file_model_take_profit = get_best_model(models=models_for_take_profit)
    best_model_stop_loss, file_model_stop_loss     = get_best_model(models=models_for_stop_loss)
    result_take_profit = entry_quant_morning_alpha_miner(args=Namespace(modelfile=file_model_take_profit, realtime=True, daily_df_precomputed=df_.copy(), verbose=getattr(args_, "verbose", False)))
    result_stop_loss   = entry_quant_morning_alpha_miner(args=Namespace(modelfile=file_model_stop_loss, realtime=True, daily_df_precomputed=df_.copy(), verbose=getattr(args_, "verbose", False)))
    return {'result_take_profit': result_take_profit, 'best_model_take_profit': best_model_take_profit, 'file_model_take_profit': file_model_take_profit,
            'result_stop_loss': result_stop_loss,     'best_model_stop_loss': best_model_stop_loss,     'file_model_stop_loss': file_model_stop_loss, }


def _read_models__credit_spread_style(st1, st2, et1, et2, seuil_pos, models_dir, seuil_pos_atr=None):
    restrict_model = None
    all_models = []
    file_paths = [Path(root) / file for root, _, files in os.walk(models_dir) for file in files if file.endswith(".joblib")]
    # Mode ATR : le token du nom de fichier est {mult}atr1min (cf. experience_str_desc du miner), pas un float.
    seuil_token = f"{seuil_pos_atr}atr1min" if seuil_pos_atr is not None else seuil_pos
    key_to_look_for = f"_ensemble_model__{seuil_token}__{st1}-{st2}__{et1}00-{et2}00".replace(':', '')
    if isinstance(seuil_pos, (list, tuple)):
        _token0 = f"{seuil_pos_atr[0]}atr1min" if seuil_pos_atr is not None else seuil_pos[0]
        key_to_look_for = f"_ensemble_model__{_token0}__{st1[0]}-{st2[0]}__{et1[0]}00-{et2[0]}00".replace(':', '')
    for ensemble_filename in file_paths:
        ensemble_filename = str(ensemble_filename)
        if key_to_look_for in ensemble_filename:
            if restrict_model is not None:
                if restrict_model not in ensemble_filename:
                    continue
            try:
                model = TopNEnsembleModel.load(ensemble_filename)
                if model is not None: all_models.append((model, ensemble_filename))
            except Exception as eeee:
                print(eeee)
                traceback.print_exc()
                pass  # Pour l'instant.
    return all_models


def _read_models__trader_style(st1, st2, et1, et2, seuil_up, seuil_down, models_dir, seuil_up_atr=None, seuil_down_atr=None):
    restrict_model = None
    all_models = {"seuil_up": [], "seuil_down": []}
    file_paths = [Path(root) / file for root, _, files in os.walk(models_dir) for file in files if file.endswith(".joblib")]
    for _seuil, _key, _atr in zip([seuil_up, seuil_down], ["seuil_up", "seuil_down"], [seuil_up_atr, seuil_down_atr]):
        # Mode ATR : token du nom de fichier = {mult}atr1min (cf. experience_str_desc du miner trader_style).
        _token = f"{_atr}atr1min" if _atr is not None else _seuil
        key_to_look_for = f"_ensemble_model__{_token}__{st1}-{st2}__{et1}00-{et2}00".replace(':', '')
        if isinstance(_seuil, (list, tuple)):
            _token0 = f"{_atr[0]}atr1min" if _atr is not None else _seuil[0]
            key_to_look_for = f"_ensemble_model__{_token0}__{st1[0]}-{st2[0]}__{et1[0]}00-{et2[0]}00".replace(':', '')
        for ensemble_filename in file_paths:
            ensemble_filename = str(ensemble_filename)
            if key_to_look_for in ensemble_filename:
                if restrict_model is not None:
                    if restrict_model not in ensemble_filename:
                        continue
                try:
                    model = TopNEnsembleModel.load(ensemble_filename)
                    if model is not None: all_models[_key].append((model, ensemble_filename))
                except Exception:
                    pass  # Pour l'instant.
    return all_models


def _get_key_from_parameters__credit_spread_style(st1, st2, et1, et2, seuil_pos, seuil_pos_atr=None):
    if isinstance(st1, (list, tuple)):
        _seuil = f"{seuil_pos_atr[0]}atr1min" if seuil_pos_atr is not None else seuil_pos[0]
        return f"{st1[0]} :: {st2[0]} | {et1[0]} :: {et2[0]} | {_seuil}"
    _seuil = f"{seuil_pos_atr}atr1min" if seuil_pos_atr is not None else seuil_pos
    return f"{st1} :: {st2} | {et1} :: {et2} | {_seuil}"


def _get_key_from_parameters__trader_style(st1, st2, et1, et2, seuil_up, seuil_down, seuil_up_atr=None, seuil_down_atr=None):
    if isinstance(st1, (list, tuple)):
        _up = f"{seuil_up_atr[0]}atr1min" if seuil_up_atr is not None else seuil_up[0]
        _down = f"{seuil_down_atr[0]}atr1min" if seuil_down_atr is not None else seuil_down[0]
        return f"{st1[0]} :: {st2[0]} | {et1[0]} :: {et2[0]} | {_up} :: {_down}"
    _up = f"{seuil_up_atr}atr1min" if seuil_up_atr is not None else seuil_up
    _down = f"{seuil_down_atr}atr1min" if seuil_down_atr is not None else seuil_down
    return f"{st1} :: {st2} | {et1} :: {et2} | {_up} :: {_down}"


def _arrondir_sup_025(valeur):
    return math.ceil(valeur * 4) / 4


def _arrondir_inf_025(valeur):
    return math.floor(valeur * 4) / 4


def _compute_last_morning_vwap(df_jour, st1, st2):
    """
    Dernier VWAP de la fenêtre d'analyse matinale [st1, st2] pour UNE journée.
    Reproduit exactement le calcul fait dans build_df() de quant_morning_alpha_miner.py :
        typical_price = (High + Low + Close) / 3
        cum_tp_vol    = cumsum(typical_price * Volume)
        cum_vol       = cumsum(Volume)
        vwap          = cum_tp_vol / cum_vol          (NaN si cum_vol <= 0)
        valeur retenue = dernière valeur valide du VWAP  (== groupby['vwap'].last())
    Retourne None si le VWAP n'est pas calculable (fenêtre vide / volume nul).
    """
    df_morning = df_jour.between_time(st1, st2)
    if df_morning.empty: return None
    typical_price = (df_morning["High"] + df_morning["Low"] + df_morning["Close"]) / 3.0
    cum_tp_vol = (typical_price * df_morning["Volume"]).cumsum()
    cum_vol = df_morning["Volume"].cumsum()
    vwap = (cum_tp_vol / cum_vol.where(cum_vol > 0, np.nan)).dropna()
    if vwap.empty: return None
    return float(vwap.iloc[-1])


def _compute_last_morning_close(df_jour, st1, st2):
    """
    Dernier Close de la fenêtre d'analyse matinale [st1, st2] pour UNE journée.
    Reproduit le calcul fait dans build_df() de quant_morning_alpha_miner.py :
        valeur retenue = dernière valeur valide du Close  (== groupby['close'].last())
    Même bornage que _compute_last_morning_vwap : between_time(st1, st2) est inclusif
    aux deux extrémités (la barre de st2 est donc comprise).
    Retourne None si le Close n'est pas calculable (fenêtre vide / Close NaN).
    """
    df_morning = df_jour.between_time(st1, st2)
    if df_morning.empty: return None
    closes = df_morning["Close"].dropna()
    if closes.empty: return None
    return float(closes.iloc[-1])


def _compute_morning_atr14(df_jour, st1, st2):
    """
    ATR-14 (Wilder) des bougies 1-minute de la fenêtre matinale [st1, st2] pour UNE journée,
    figé à st2. Reproduit exactement _atr14_last() de build_df() dans quant_morning_alpha_miner.py :
        TR = max(High-Low, |High-prevClose|, |Low-prevClose|)   (prevClose = bougie 1-min précédente)
        ATR = ewm(alpha=1/14, min_periods=14, adjust=False).mean()  -> dernière valeur (st2)
    Retourne None si la fenêtre est vide / contient moins de 14 bougies / ATR non fini.
    """
    df_morning = df_jour.between_time(st1, st2)
    if len(df_morning) < 14: return None
    prev_c = df_morning["Close"].shift(1)
    tr = pd.concat([
        df_morning["High"] - df_morning["Low"],
        (df_morning["High"] - prev_c).abs(),
        (df_morning["Low"] - prev_c).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    val = atr.iloc[-1]
    return float(val) if np.isfinite(val) else None


def _worker_processor__credit_spread_style(use_cases__shared, master_cmd__shared, out__shared):
    # Attendre le Go du master
    while True:
        with master_cmd__shared.get_lock():
            if 0 != master_cmd__shared.value:
                break
        time.sleep(0.333)

    # Traitement des requêtes
    resultats_dct, test_date_t1 = {}, None
    while True:
        t1 = time.time()
        _use_case = None
        try:
            item = use_cases__shared.get(timeout=2)
            _use_case = item
        except:
            break  # Queue is empty or no more items within timeout
        st1, st2, et1, et2, seuil_pos, seuil_pos_atr, df_1minute, models_dir, lookback_jours, verbose = _use_case
        t2 = time.time()

        groupes_par_jour = list(df_1minute.groupby(df_1minute.index.date))
        total_jours = len(groupes_par_jour)

        # On sélectionne uniquement les jours restants (on exclut les 'lookback_jours' derniers jours)
        jours_restants = groupes_par_jour if 0 == lookback_jours else groupes_par_jour[:-lookback_jours]
        if 0 == len(jours_restants): continue
        date_derniere_journee, df_dernier_jour = jours_restants[-1]

        df_filtre = pd.concat([df_jour for _, df_jour in jours_restants])
        if test_date_t1 is not None:
            if df_filtre.index[-1].tz_localize(None) < test_date_t1: continue  # On utilise seulement les données de test

        key_dict = _get_key_from_parameters__credit_spread_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_pos=seuil_pos, seuil_pos_atr=seuil_pos_atr)
        all_models = _read_models__credit_spread_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_pos=seuil_pos, models_dir=models_dir, seuil_pos_atr=seuil_pos_atr)
        t3 = time.time()
        if 0 == len(all_models): raise Exception(f"Aucun modèle! pour st1={st1}, st2={st2}, et1={et1}, et2={et2}, seuil_pos={seuil_pos}, models_dir={models_dir}, seuil_pos_atr={seuil_pos_atr}")
        if test_date_t1 is None:  # C'est toujours la même date pour une meme famille d'expérience
            test_date_t1 = pd.to_datetime(sorted(list(set([am[0].train_test_dates['test_dates'][0] for am in all_models])))[-1])
        else: assert test_date_t1 == pd.to_datetime(sorted(list(set([am[0].train_test_dates['test_dates'][0] for am in all_models])))[-1])
        # 2. Valeur de l'Open de la dernière journée (première ligne du jour)
        open_derniere_journee = df_dernier_jour["Open"].iloc[0]
        #print(f"Open du {date_derniere_journee} : {open_derniere_journee}")

        # Affichage des infos globales pour ce lookback
        date_debut = jours_restants[0][0]
        date_fin = jours_restants[-1][0]
        if verbose: print(f"[{os.getpid()}] >>> {date_debut}::{date_fin} --> {len(jours_restants)} jours restants")
        if verbose: print(f"[{os.getpid()}]  \t >>> {df_filtre.index[0]} --> {df_filtre.index[-1]}")
        if lookback_jours > total_jours: continue
        t4 = time.time()
        pred_results = _compute_prediction__credit_spread_style(df_=df_filtre, all_models_=all_models, args_=Namespace(et1=et1, et2=et2, st1=st1, st2=st2, seuil_pos=seuil_pos, seuil_pos_atr=seuil_pos_atr, models_dir=models_dir))
        result_pcs, result_ccs, best_model_ccs, best_model_pcs = pred_results['result_pcs'], pred_results['result_ccs'], pred_results['best_model_ccs'], pred_results['best_model_pcs']
        t5 = time.time()

        #######################################################################
        # Niveau de référence du strike : selon target_definition du modèle
        #   - open_as_level               : Daily Open (comportement historique)
        #   - last_morning_vwap_as_level  : dernier VWAP de la fenêtre st1->st2
        #   - last_morning_close_as_level : dernier Close de la fenêtre st1->st2
        #######################################################################
        target_definition = getattr(best_model_pcs.args, "target_definition", "open_as_level")
        assert getattr(best_model_ccs.args, "target_definition", "open_as_level") == target_definition
        assert target_definition in ["open_as_level", "last_morning_vwap_as_level", "last_morning_close_as_level"], f"target_definition non supporté: {target_definition}"
        if "last_morning_vwap_as_level" == target_definition:
            st1_morning, st2_morning = best_model_pcs.get_st1_st2()
            assert best_model_ccs.get_st1_st2() == (st1_morning, st2_morning)
            prix_reference = _compute_last_morning_vwap(df_dernier_jour, st1_morning, st2_morning)
            if prix_reference is None or not np.isfinite(prix_reference): continue  # VWAP non calculable pour cette journée
            #print(f"Last Morning VWAP du {date_derniere_journee} ({st1_morning}->{st2_morning}) : {prix_reference}")
        elif "last_morning_close_as_level" == target_definition:
            st1_morning, st2_morning = best_model_pcs.get_st1_st2()
            assert best_model_ccs.get_st1_st2() == (st1_morning, st2_morning)
            prix_reference = _compute_last_morning_close(df_dernier_jour, st1_morning, st2_morning)
            if prix_reference is None or not np.isfinite(prix_reference): continue  # Close matinal non calculable pour cette journée
            #print(f"Last Morning Close du {date_derniere_journee} ({st1_morning}->{st2_morning}) : {prix_reference}")
        else:
            prix_reference = open_derniere_journee
        # Mode ATR : strike = niveau + mult * ATR-14 matinal (bougies 1-min [st1,st2], figé st2) du jour testé.
        atr14 = None
        if getattr(best_model_pcs.args, "seuil_pos_atr", None) is not None:
            st1_morning, st2_morning = best_model_pcs.get_st1_st2()
            assert best_model_ccs.get_st1_st2() == (st1_morning, st2_morning)
            atr14 = _compute_morning_atr14(df_dernier_jour, st1_morning, st2_morning)
            if atr14 is None: continue  # ATR matinal non calculable pour cette journée (<14 bougies)
        assert best_model_ccs.get_adjusted_strike_price(prix_reference, atr14=atr14) == best_model_pcs.get_adjusted_strike_price(prix_reference, atr14=atr14)
        strike_price = best_model_pcs.get_adjusted_strike_price(prix_reference, atr14=atr14)
        # 3. Valeurs entre 15h.. et 16h00 de la dernière journée
        et1, et2         = best_model_ccs.get_et1_et2()
        df_fin_journee   = df_dernier_jour.between_time(et1, et2)
        # Affichage des valeurs (par exemple la colonne 'Open' ou 'Close' selon vos besoins)
        # print(f"[{os.getpid()}]  \t >>>\nValeurs entre {et1} et {et2} pour le {date_derniere_journee} :")
        # print(f"[{os.getpid()}]  \t >>> {df_fin_journee['Close']}")
        # 2. On extrait le minimum et le maximum (Exemple basé sur les colonnes High et Low)
        future_price_min = df_fin_journee["Low"].min()
        future_price_max = df_fin_journee["High"].max()
        # print(f"[{os.getpid()}]  \t >>>Entre {et1} et {et2} le {date_derniere_journee} :")
        # print(f"[{os.getpid()}]  \t >>> - Prix Minimum (Low) : {prix_min}")
        # print(f"[{os.getpid()}]  \t >>> - Prix Maximum (High) : {prix_max}")

        win_dict = _compute_win_situation_from_computed_predictions__credit_spread_style(result_pcs=result_pcs, result_ccs=result_ccs, future_price_max=future_price_max, future_price_min=future_price_min, strike_price=strike_price)

        if lookback_jours not in resultats_dct: resultats_dct.update({lookback_jours: {}})
        if key_dict not in resultats_dct[lookback_jours]: resultats_dct[lookback_jours].update({key_dict: []})
        resultats_dct[lookback_jours][key_dict].append({date_derniere_journee: win_dict["win"]})

        t6 = time.time()
        if verbose: print(f"[{os.getpid()}]  \t >>> {format_execution_time(t2 - t1)} / Read Models:{format_execution_time(t3 - t2)} / {format_execution_time(t4 - t3)} "
                          f"/ Compute Prediction:{format_execution_time(t5 - t4)} / {format_execution_time(t6 - t5)}")
    out__shared.put(resultats_dct)


def _worker_processor__trader_style(use_cases__shared, master_cmd__shared, out__shared):
    # Attendre le Go du master
    while True:
        with master_cmd__shared.get_lock():
            if 0 != master_cmd__shared.value:
                break
        time.sleep(0.333)

    # Traitement des requêtes
    resultats_dct, test_date_t1 = {}, None
    while True:
        t1 = time.time()
        _use_case = None
        try:
            item = use_cases__shared.get(timeout=2)
            _use_case = item
        except:
            break  # Queue is empty or no more items within timeout
        st1, st2, et1, et2, seuil_up, seuil_down, seuil_up_atr, seuil_down_atr, go_long, go_short, df_1minute, models_dir, lookback_jours, verbose = _use_case
        t2 = time.time()

        groupes_par_jour = list(df_1minute.groupby(df_1minute.index.date))
        total_jours = len(groupes_par_jour)

        # On sélectionne uniquement les jours restants (on exclut les 'lookback_jours' derniers jours)
        jours_restants = groupes_par_jour if 0 == lookback_jours else groupes_par_jour[:-lookback_jours]
        if 0 == len(jours_restants): continue
        date_derniere_journee, df_dernier_jour = jours_restants[-1]

        df_filtre = pd.concat([df_jour for _, df_jour in jours_restants])
        if test_date_t1 is not None:
            if df_filtre.index[-1].tz_localize(None) < test_date_t1: continue  # On utilise seulement les données de test

        key_dict = _get_key_from_parameters__trader_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_up=seuil_up, seuil_down=seuil_down, seuil_up_atr=seuil_up_atr, seuil_down_atr=seuil_down_atr)
        all_models = _read_models__trader_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_up=seuil_up, seuil_down=seuil_down, models_dir=models_dir, seuil_up_atr=seuil_up_atr, seuil_down_atr=seuil_down_atr)
        t3 = time.time()

        if test_date_t1 is None:  # C'est toujours la même date pour une meme famille d'expérience (seuil_up/seuil_down)
            test_date_t1 = pd.to_datetime(sorted(list(set([am[0].train_test_dates['test_dates'][0] for am in all_models["seuil_up"]])))[-1])

        #print(f"Open du {date_derniere_journee} : {open_derniere_journee}")

        # Affichage des infos globales pour ce lookback
        date_debut = jours_restants[0][0]
        date_fin = jours_restants[-1][0]
        if verbose: print(f"[{os.getpid()}] >>> {date_debut}::{date_fin} --> {len(jours_restants)} jours restants")
        if verbose: print(f"[{os.getpid()}]  \t >>> {df_filtre.index[0]} --> {df_filtre.index[-1]}")
        if lookback_jours > total_jours: continue
        t4 = time.time()
        pred_results = _compute_prediction__trader_style(df_=df_filtre, all_models_=all_models, args_=Namespace(et1=et1, et2=et2, st1=st1, st2=st2, seuil_up=seuil_up, seuil_down=seuil_down,
                                                                                                                seuil_up_atr=seuil_up_atr, seuil_down_atr=seuil_down_atr,
                                                                                                                go_long=go_long, go_short=go_short, models_dir=models_dir))
        result_tp, result_sl, best_model_tp, best_model_sl = pred_results['result_take_profit'], pred_results['result_stop_loss'], pred_results['best_model_take_profit'], pred_results['best_model_stop_loss']
        t5 = time.time()

        assert best_model_tp.get_st1_st2() == best_model_sl.get_st1_st2()
        st1, st2           = best_model_tp.get_st1_st2()
        df_periode_analyse = df_dernier_jour.between_time(st1, st2)

        assert best_model_tp.get_et1_et2() == best_model_sl.get_et1_et2()
        et1, et2          = best_model_tp.get_et1_et2()
        df_periode_future = df_dernier_jour.between_time(et1, et2)

        assert go_long
        entry_price = _arrondir_sup_025(df_periode_analyse['Close'].iloc[-1])
        if getattr(best_model_tp.args, "seuil_pos_atr", None) is not None:
            # Mode ATR : TP/SL = entry +/- mult * ATR-14 matinal (bougies 1-min [st1,st2], figé st2).
            sl_mult = getattr(best_model_sl.args, "seuil_pos_atr", None)
            assert sl_mult is not None, "Le modèle STOP LOSS doit aussi être en mode ATR (même famille d'expérience)."
            atr14 = _compute_morning_atr14(df_dernier_jour, st1, st2)
            if atr14 is None: continue  # ATR matinal non calculable pour cette journée (<14 bougies)
            take_profit_price = _arrondir_inf_025(entry_price + best_model_tp.args.seuil_pos_atr * atr14)
            stop_loss_price   = _arrondir_sup_025(entry_price + sl_mult * atr14)
        else:
            take_profit_price = _arrondir_inf_025(entry_price * (1+best_model_tp.args.seuil_pos))
            stop_loss_price   = _arrondir_sup_025(entry_price * (1+best_model_sl.args.seuil_pos))
        assert stop_loss_price < entry_price < take_profit_price

        win_dict = _compute_win_situation_from_computed_predictions__trader_style(result_tp=result_tp, result_sl=result_sl, entry_price=entry_price,
                                                                                  df_periode_future=df_periode_future, go_long=go_long, go_short=go_short,
                                                                                  take_profit_price=take_profit_price, stop_loss_price=stop_loss_price)

        if lookback_jours not in resultats_dct: resultats_dct.update({lookback_jours: {}})
        if key_dict not in resultats_dct[lookback_jours]: resultats_dct[lookback_jours].update({key_dict: []})
        resultats_dct[lookback_jours][key_dict].append({date_derniere_journee: win_dict["win"]})

        t6 = time.time()
        if verbose: print(f"[{os.getpid()}]  \t >>> {format_execution_time(t2 - t1)} / Read Models:{format_execution_time(t3 - t2)} / {format_execution_time(t4 - t3)} "
                          f"/ Compute Prediction:{format_execution_time(t5 - t4)} / {format_execution_time(t6 - t5)}")
    out__shared.put(resultats_dct)


def _compute_win_situation_from_computed_predictions__credit_spread_style(result_pcs, result_ccs, future_price_max, future_price_min, strike_price):
    pcs__predicted_class    = result_pcs["result"]["predicted_class"].values[0]
    pcs__median_probability = result_pcs["result"]["median_probability"].values[0]
    pcs__std_probability    = result_pcs["result"]["std_probability"].values[0]
    ccs__predicted_class    = result_ccs["result"]["predicted_class"].values[0]
    ccs__median_probability = result_ccs["result"]["median_probability"].values[0]
    ccs__std_probability    = result_ccs["result"]["std_probability"].values[0]

    #######################################################################
    #######################################################################
    # Si PCS==1 et CCS==0 --> valeur à la fin de la journée devrait être supérieure à strike_price
    if ((1 == pcs__predicted_class and pcs__median_probability > 0.65 and pcs__std_probability < 0.1) and
            (0 == ccs__predicted_class and ccs__median_probability < 0.35 and ccs__std_probability < 0.1)):
        action = "PUT_CREDIT_SPREAD"
        if future_price_max is not None:
            win = 1 if future_price_max >= strike_price else 0
        else:
            win = 1
    #######################################################################
    # Si PCS==0 et CCS==1 --> valeur à la fin de la journée devrait être inférieure à strike_price
    elif ((0 == pcs__predicted_class and pcs__median_probability < 0.35 and pcs__std_probability < 0.1) and
          (1 == ccs__predicted_class and ccs__median_probability > 0.65 and ccs__std_probability < 0.1)):
        action = "CALL_CREDIT_SPREAD"
        if future_price_max is not None:
            win = 1 if future_price_min <= strike_price else 0
        else:
            win = 1
    else:
        action = "PASS"
        win = -1
    #######################################################################
    #######################################################################

    return {"win": win, "action": action}


def _compute_win_situation_from_computed_predictions__trader_style(result_tp, result_sl, entry_price, df_periode_future, take_profit_price, stop_loss_price, go_long, go_short):
    tp__predicted_class    = result_tp["result"]["predicted_class"].values[0]
    tp__median_probability = result_tp["result"]["median_probability"].values[0]
    tp__std_probability    = result_tp["result"]["std_probability"].values[0]
    sl__predicted_class    = result_sl["result"]["predicted_class"].values[0]
    sl__median_probability = result_sl["result"]["median_probability"].values[0]
    sl__std_probability    = result_sl["result"]["std_probability"].values[0]
    assert go_long and not go_short
    #######################################################################
    #######################################################################
    win, action = None, None
    if ((1 == tp__predicted_class and tp__median_probability > 0.65 and tp__std_probability < 0.1) and
            (0 == sl__predicted_class and sl__median_probability < 0.35 and sl__std_probability < 0.1)):
        action = "ENTER_TRADE"
        if df_periode_future is not None and not df_periode_future.empty:
            if go_long:
                # 1. Trouver tous les moments où le SL ou le TP sont touchés
                ordres_sl = df_periode_future[df_periode_future["Low"] <= stop_loss_price]
                ordres_tp = df_periode_future[df_periode_future["High"] >= take_profit_price]

                # 2. Récupérer le premier timestamp pour chacun
                first_sl_time = ordres_sl.index[0] if not ordres_sl.empty else None
                first_tp_time = ordres_tp.index[0] if not ordres_tp.empty else None

                # 3. Comparer les timestamps
                if first_sl_time is None and first_tp_time is None:
                    # Fin de période atteinte sans toucher les bornes
                    prix_final = df_periode_future["Close"].iloc[-1]
                    premier_evenement = "Fin de période (Clôture manuelle)"
                    # Gain si le prix de clôture est supérieur au prix d'entrée (à adapter selon ta logique)
                    # Ici, on assume que win=1 si on sort en profit par rapport au prix d'entrée (entry_price)
                    win = 1 if prix_final > entry_price else 0

                elif first_sl_time is not None and first_tp_time is None:
                    premier_evenement = "Stop Loss"
                    win = 0

                elif first_tp_time is not None and first_sl_time is None:
                    premier_evenement = "Take Profit"
                    win = 1

                else:
                    # Les deux sont touchés durant la période globale
                    if first_sl_time < first_tp_time:
                        premier_evenement = "Stop Loss"
                        win = 0
                    elif first_tp_time < first_sl_time:
                        premier_evenement = "Take Profit"
                        win = 1
                    else:
                        # Cas critique : touchés exactement sur la MÊME bougie
                        # Règle de backtesting prudente : on considère que c'est un Stop Loss (pire scénario)
                        premier_evenement = "Stop Loss (Même bougie)"
                        win = 0

    else:
        action = "PASS"
        win = -1
    assert win is not None and action is not None
    return {"win": win, "action": action}


def entry(args):
    style_execution = getattr(args, "style_execution", "option_credit_spread_style")
    assert style_execution in ["option_credit_spread_style", "trader_style"]

    if getattr(args, "realtime", False):
        if style_execution == "option_credit_spread_style":
            return _realtime(ticker=args.ticker, st1=args.st1, st2=args.st2, et1=args.et1, et2=args.et2, seuil_pos=args.seuil_pos, models_dir=args.models_dir, verbose=getattr(args, "verbose", False), seuil_pos_atr=getattr(args, "seuil_pos_atr", None))
        if style_execution == "trader_style":
            return None

    ###########################################################################
    # Lecture des données
    ###########################################################################
    df_1minute = factory_load_data(_dataset_id="intraday-1min", _ticker=args.ticker, _args={"ibkr_hist": getattr(args, "ibkr", False)})
    if isinstance(df_1minute.columns, pd.MultiIndex): df_1minute.columns = df_1minute.columns.get_level_values(0)
    df_1minute = df_1minute.sort_index()
    go_long, go_short = True, False
    assert (go_long and not go_short) or (not go_long and go_short)
    nb_worker = getattr(args, "nb_worker", 6)
    experiences_directory = getattr(args, "extract_experiences_configuration", None)
    if experiences_directory is not None:
        if os.path.exists(experiences_directory) and os.path.isdir(experiences_directory):
            def _extraire_quant_parameters_from_filename(_output_directory, _execution_style, _go_long=None, _go_short=None):
                if _execution_style == "option_credit_spread_style":
                    list_et1, list_et2, list_st1, list_st2, list_seuil_pos, list_seuil_pos_atr = [], [], [], [], [], []
                    for a_file in [r for r in os.listdir(_output_directory) if r.endswith(".joblib")]:
                        _tokens = a_file.split("_ensemble_model__")[1].split("__")
                        seuil_token = _tokens[0]
                        _idx = 1
                        if _tokens[_idx] == "noround": _idx += 1  # marqueur --round-strike false
                        st1st2 = _tokens[_idx]
                        et1et2 = _tokens[_idx + 1].split("_")[0]

                        st1 = st1st2.split("-")[0]
                        st1 = f"{st1[:2]}:{st1[2:]}"
                        st2 = st1st2.split("-")[1]
                        st2 = f"{st2[:2]}:{st2[2:]}"
                        et1 = et1et2.split("-")[0][:4]
                        et1 = f"{et1[:2]}:{et1[2:]}"
                        et2 = et1et2.split("-")[1][:4]
                        et2 = f"{et2[:2]}:{et2[2:]}"

                        list_et1.append(et1)
                        list_et2.append(et2)
                        list_st1.append(st1)
                        list_st2.append(st2)
                        if seuil_token.endswith("atr1min"):
                            list_seuil_pos.append(1.0)  # placeholder, inutilisé en mode ATR
                            list_seuil_pos_atr.append(float(seuil_token[:-len("atr1min")]))
                        else:
                            list_seuil_pos.append(float(seuil_token))
                            list_seuil_pos_atr.append(None)
                    return list_st1, list_st2, list_et1, list_et2, list_seuil_pos, list_seuil_pos_atr
                if _execution_style == "trader_style":
                    list_et1, list_et2, list_st1, list_st2, list_seuil_pos = [], [], [], [], []
                    et1et2st1st2__2__seuils = {}
                    for a_file in [r for r in os.listdir(_output_directory) if r.endswith(".joblib")]:
                        seuil_token = a_file.split("_ensemble_model__")[1].split("__")[0]
                        if seuil_token.endswith("atr1min"):
                            seuil_val = float(seuil_token[:-len("atr1min")]); _up_key, _down_key = "up_atr", "down_atr"
                        else:
                            seuil_val = float(seuil_token); _up_key, _down_key = "up", "down"
                        assert seuil_val != 0
                        st1st2 = a_file.split("_ensemble_model__")[1].split("__")[1]
                        et1et2 = a_file.split("_ensemble_model__")[1].split("__")[2].split("_")[0]

                        st1 = st1st2.split("-")[0]
                        st1 = f"{st1[:2]}:{st1[2:]}"
                        st2 = st1st2.split("-")[1]
                        st2 = f"{st2[:2]}:{st2[2:]}"
                        et1 = et1et2.split("-")[0][:4]
                        et1 = f"{et1[:2]}:{et1[2:]}"
                        et2 = et1et2.split("-")[1][:4]
                        et2 = f"{et2[:2]}:{et2[2:]}"

                        list_et1.append(et1)
                        list_et2.append(et2)
                        list_st1.append(st1)
                        list_st2.append(st2)

                        _key = f"{st1}::{st2}__{et1}::{et2}"
                        if _key not in et1et2st1st2__2__seuils: et1et2st1st2__2__seuils[_key] = {}
                        _k = _up_key if seuil_val > 0 else _down_key
                        if _k in et1et2st1st2__2__seuils[_key]: assert et1et2st1st2__2__seuils[_key][_k] == seuil_val
                        et1et2st1st2__2__seuils[_key].update({_k: seuil_val})
                    return list_st1, list_st2, list_et1, list_et2, et1et2st1st2__2__seuils
                assert False
            if style_execution == "option_credit_spread_style":
                list_st1, list_st2, list_et1, list_et2, list_seuil_pos, list_seuil_pos_atr = _extraire_quant_parameters_from_filename(experiences_directory, "option_credit_spread_style")
                print(f"Overriding args from analysed models ({experiences_directory})...")
                args.st1, args.st2, args.et1, args.et2, args.seuil_pos, args.seuil_pos_atr = list_st1, list_st2, list_et1, list_et2, list_seuil_pos, list_seuil_pos_atr
                args.models_dir = experiences_directory
            if style_execution == "trader_style":
                list_st1, list_st2, list_et1, list_et2, et1et2st1st2__2__seuils = _extraire_quant_parameters_from_filename(experiences_directory, "trader_style", go_long, go_short)
                print(f"Overriding args from analysed models ({experiences_directory})...")
                args.st1, args.st2, args.et1, args.et2 = list_st1, list_st2, list_et1, list_et2
                args.seuil_up, args.seuil_down, args.seuil_up_atr, args.seuil_down_atr = [], [], [], []
                assert isinstance(args.st1, list) and isinstance(args.st2, list) and isinstance(args.et1, list) and isinstance(args.et2, list)
                for _st1, _st2, _et1, _et2 in zip(args.st1, args.st2, args.et1, args.et2):
                    _key = f"{_st1}::{_st2}__{_et1}::{_et2}"
                    _d = et1et2st1st2__2__seuils[_key]
                    assert 2 == len(_d)
                    if "up_atr" in _d:  # fenêtre en mode ATR
                        args.seuil_up.append(0.0005); args.seuil_down.append(-0.00015)  # placeholders inutilisés
                        args.seuil_up_atr.append(_d["up_atr"]); args.seuil_down_atr.append(_d["down_atr"])
                    else:
                        args.seuil_up.append(_d["up"]); args.seuil_down.append(_d["down"])
                        args.seuil_up_atr.append(None); args.seuil_down_atr.append(None)
                args.models_dir = experiences_directory

    ###########################################################################
    # Boucle pour effectuer le backtest
    ###########################################################################
    total_jours_backtesting = 365
    if style_execution == "option_credit_spread_style":
        _n = len(args.st1)
        assert len(args.st2) == len(args.et1) == len(args.et2) == _n
        # Aligne seuil_pos / seuil_pos_atr sur les fenêtres. Mode ATR (explicite ou extract) : seuil_pos_atr[i] != None.
        _spa = getattr(args, "seuil_pos_atr", None)
        if _spa is None:
            assert len(args.seuil_pos) == _n
            _spa = [None] * _n
        else:
            assert len(_spa) == _n
            if len(args.seuil_pos) != _n: args.seuil_pos = [1.0] * _n  # --seuil-pos resté au défaut en mode ATR explicite
        use_cases, tmp_lst = [], []
        for st1, st2, et1, et2, seuil_pos, seuil_pos_atr in tqdm(zip(args.st1, args.st2, args.et1, args.et2, args.seuil_pos, _spa)):
            key_dict = _get_key_from_parameters__credit_spread_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_pos=seuil_pos, seuil_pos_atr=seuil_pos_atr)
            if key_dict in tmp_lst: continue  # Pass it. Already computed (because generated cases for et-gt-open==0 and ==1)
            for lookback_jours in range(0, total_jours_backtesting - 3):
                use_cases.append((st1, st2, et1, et2, seuil_pos, seuil_pos_atr, df_1minute, args.models_dir, lookback_jours, getattr(args, "verbose", False)))
            tmp_lst.append(key_dict)
        if getattr(args, "verbose", False): print(f"Got {len(use_cases)} use cases to process with {nb_worker} workers... (a lot will be discarded because we handle only those "
                                                  f"that has a date that is in the range of test; now we use a window of {total_jours_backtesting} days. To be increased in 2027.)")
        data_from_workers = []
        use_cases__shared, master_cmd__shared = Queue(), Value("i", 0)
        out__shared = [Queue(1) for k in range(0, nb_worker)]
        # Lancement des workers
        for k in range(0, nb_worker):
            p = Process(target=_worker_processor__credit_spread_style, args=(use_cases__shared, master_cmd__shared, out__shared[k],))
            p.start()
        # Envoie les informations aux workers pour traitement
        for use_case in use_cases:
            use_cases__shared.put(use_case)
        # Autoriser les workers à traiter
        with master_cmd__shared.get_lock():
            master_cmd__shared.value = 1
        # Récupération des résultats
        for k in range(0, nb_worker):
            data_from_workers.append(out__shared[k].get())
        filtered_data = [d for d in data_from_workers if d]
        key_dict__2__results, key_dict__2__win_rate, key_dict__2__stats = {}, {}, {}
        for _fd in filtered_data:
            for lookback_jours, _tmp_dict in _fd.items():
                for key_dict, _pv in _tmp_dict.items():
                    assert 1 == len(_pv)
                    assert 1 == len(_pv[0])
                    date_derniere_journee, win = next(iter(_pv[0].items()))
                    if key_dict not in key_dict__2__results: key_dict__2__results.update({key_dict: []})
                    key_dict__2__results[key_dict].append(win)
        for k, v in key_dict__2__results.items():
            stats = (lambda d: {"total": len(d), "wins": d.count(1), "losses": d.count(0), "passes": d.count(-1),
                                "test_density": round((d.count(1) + d.count(0)) / (d.count(1) + d.count(0) + d.count(-1)), 4) if (d.count(1) + d.count(0)) else 0})(v)
            stats["test_win_rate"] = stats['wins'] / (stats['total'] - stats['passes']) if 0 != stats['total'] - stats['passes'] else 0.
            print(f"{k=}   {stats=}")
            key_dict__2__stats.update({k: stats})
            key_dict__2__win_rate.update({k: stats["test_win_rate"]})
        with open(os.path.join(args.models_dir, "win_rate.json"), "w", encoding="utf-8") as f:
            json.dump(key_dict__2__win_rate, f, indent=4)
        with open(os.path.join(args.models_dir, "stats.json"), "w", encoding="utf-8") as f:
            json.dump(key_dict__2__stats, f, indent=4)

    if style_execution == "trader_style":
        _n = len(args.st1)
        assert len(args.st2) == len(args.et1) == len(args.et2) == _n
        # Aligne seuil_up/down et seuil_up/down_atr sur les fenêtres. Mode ATR (explicite ou extract) : seuil_up_atr[i] != None.
        _sua = getattr(args, "seuil_up_atr", None)
        _sda = getattr(args, "seuil_down_atr", None)
        if _sua is None and _sda is None:
            assert len(args.seuil_up) == len(args.seuil_down) == _n
            _sua, _sda = [None] * _n, [None] * _n
        else:
            assert _sua is not None and _sda is not None and len(_sua) == len(_sda) == _n
            if len(args.seuil_up) != _n: args.seuil_up = [0.0005] * _n
            if len(args.seuil_down) != _n: args.seuil_down = [-0.00015] * _n
        use_cases, tmp_lst = [], []
        for st1, st2, et1, et2, seuil_up, seuil_down, seuil_up_atr, seuil_down_atr in tqdm(zip(args.st1, args.st2, args.et1, args.et2, args.seuil_up, args.seuil_down, _sua, _sda)):
            key_dict = _get_key_from_parameters__trader_style(st1=st1, st2=st2, et1=et1, et2=et2, seuil_up=seuil_up, seuil_down=seuil_down, seuil_up_atr=seuil_up_atr, seuil_down_atr=seuil_down_atr)
            if key_dict in tmp_lst: continue  # Pass it. Already computed
            for lookback_jours in range(0, total_jours_backtesting - 3):
                use_cases.append((st1, st2, et1, et2, seuil_up, seuil_down, seuil_up_atr, seuil_down_atr, go_long, go_short, df_1minute, args.models_dir, lookback_jours, args.verbose))
            tmp_lst.append(key_dict)
        if getattr(args, "verbose", False): print(f"Got {len(use_cases)} use cases to process with {nb_worker} workers... (a lot will be discarded because we handle only those "
                                                  f"that has a date that is in the range of test; now we use a window of {total_jours_backtesting} days. To be increased in 2027.)")
        data_from_workers = []
        use_cases__shared, master_cmd__shared = Queue(), Value("i", 0)
        out__shared = [Queue(1) for k in range(0, nb_worker)]
        # Lancement des workers
        for k in range(0, nb_worker):
            p = Process(target=_worker_processor__trader_style, args=(use_cases__shared, master_cmd__shared, out__shared[k],))
            p.start()
        # Envoie les informations aux workers pour traitement
        for use_case in use_cases:
            use_cases__shared.put(use_case)
        # Autoriser les workers à traiter
        with master_cmd__shared.get_lock():
            master_cmd__shared.value = 1
        # Récupération des résultats
        for k in range(0, nb_worker):
            data_from_workers.append(out__shared[k].get())
        filtered_data = [d for d in data_from_workers if d]
        key_dict__2__results, key_dict__2__win_rate, key_dict__2__stats = {}, {}, {}
        for _fd in filtered_data:
            for lookback_jours, _tmp_dict in _fd.items():
                for key_dict, _pv in _tmp_dict.items():
                    assert 1 == len(_pv)
                    assert 1 == len(_pv[0])
                    date_derniere_journee, win = next(iter(_pv[0].items()))
                    if key_dict not in key_dict__2__results: key_dict__2__results.update({key_dict: []})
                    key_dict__2__results[key_dict].append(win)
        assert 1 == len(key_dict__2__results)
        returned_data = {}
        for k, v in key_dict__2__results.items():
            stats = (lambda d: {"total": len(d), "wins": d.count(1), "losses": d.count(0), "passes": d.count(-1),
                                "test_density": round((d.count(1) + d.count(0)) / (d.count(1) + d.count(0) + d.count(-1)), 4) if (d.count(1) + d.count(0)) else 0})(v)
            stats["test_win_rate"] = 0 if 0 == (stats['total'] - stats['passes']) else stats['wins'] / (stats['total'] - stats['passes'])
            if getattr(args, "verbose", False): print(f"{k=}   {stats=}")
            key_dict__2__stats.update({k: stats})
            key_dict__2__win_rate.update({k: stats["test_win_rate"]})
            returned_data.update({k: stats})
        with open(os.path.join(args.models_dir, f"{style_execution}__win_rate.json"), "w", encoding="utf-8") as f:
            json.dump(key_dict__2__win_rate, f, indent=4)
        with open(os.path.join(args.models_dir, f"{style_execution}__stats.json"), "w", encoding="utf-8") as f:
            json.dump(key_dict__2__stats, f, indent=4)
        return returned_data

    return None


if __name__ == "__main__":
    freeze_support()
    args = _parse_arguments()
    entry(args=args)