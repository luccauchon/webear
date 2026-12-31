try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version
from sklearn.linear_model import LogisticRegression, SGDClassifier
import time
import random
from utils import str2bool, format_duration, round_price_for_put_credit_spread, round_price_for_call_credit_spread
from fetchers.data_factory import factory_load_data
import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import f1_score, fbeta_score, make_scorer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit, cross_val_score, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from itertools import combinations
from math import comb
from datetime import datetime
import pickle
import io
from multiprocessing import Process, Queue, freeze_support, Value
import warnings
import argparse
from argparse import Namespace
import joblib
from operator import itemgetter
from pathlib import Path
import numpy as np
import traceback
# Ignore cet avertissement spécifique lié à sklearn parallel
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.utils.parallel")
warnings.filterwarnings("ignore", message="The least populated class in y has only")
from sklearn.exceptions import FitFailedWarning
warnings.filterwarnings("ignore", category=FitFailedWarning)


# Classe définie dans utils (module importable stable) pour que les modèles picklés
# référencent 'utils.SingleClassSafeClassifier', résolvable par tout chargeur (beta, gamma,
# argus, player_cdd...) même quand le miner est lancé en script (__main__).
from utils import SingleClassSafeClassifier


class TopNEnsembleModel:
    """
    Agrège les meilleurs modèles sélectionnés, par exemple le top 50.

    Logique:
    - Chaque modèle du top est réentraîné sur les données fournies dans fit().
    - La prédiction agrégée est la médiane des probabilités de la classe positive.
    - La marge d'erreur est l'écart-type des probabilités des modèles membres.

    Remarque:
    - Ce modèle est prévu pour une classification binaire.
    - Pour les SVM, il est conseillé d'utiliser une factory avec probability=True.
    """
    def __init__(self, threshold=0.5, command_line="", args=Namespace(), test_f1_score=0., train_test_dates=None):
        self.threshold = threshold
        self.is_fitted_ = False
        self.models_ = []
        self.classes_ = None
        self.positive_class_ = None
        self.n_models_ = 0
        self.metadata_ = {}
        self.command_line = command_line
        self.args = args
        self.test_f1_score_ = test_f1_score
        self.train_test_dates = train_test_dates

    def __repr__(self):
        return (
            f"TopNEnsembleModel(n_models={self.n_models_}, "
            f"fitted={self.is_fitted_}, threshold={self.threshold})"
            f"  Command Line: {self.command_line}"
        )

    def get_mean_std_cv_f1_score(self):
        result = []
        for a_model_ in self.models_: result.append(a_model_['cv_f1_score'])
        return np.mean(result), np.std(result)

    def get_test_f1_score(self):
        try:
            return self.test_f1_score_
        except AttributeError:
            return self.test_f1_score  # Backward compatibility

    def get_n_models(self):
        return self.n_models_

    def get_adjusted_strike_price(self, a_price, atr14=None):
        assert getattr(self.args, "style_execution", "option_credit_spread_style") == "option_credit_spread_style"
        # reprise de la méthode build_df
        seuil_pos_atr = getattr(self.args, "seuil_pos_atr", None)
        round_strike = bool(getattr(self.args, "round_strike", True))
        round_method = lambda x: x
        if seuil_pos_atr is not None:
            if atr14 is None:
                raise ValueError("Modèle entraîné avec --seuil-pos-atr: atr14 (ATR-14 Wilder des bougies 1-minute de la fenêtre matinale, figé à st2) est requis pour calculer le strike.")
            if round_strike:
                if seuil_pos_atr > 0:
                    round_method = round_price_for_call_credit_spread
                elif seuil_pos_atr < 0:
                    round_method = round_price_for_put_credit_spread
            return int(round_method(float(a_price) + float(seuil_pos_atr) * float(atr14)))
        if round_strike:
            if self.args.seuil_pos > 1:
                round_method = round_price_for_call_credit_spread
            elif self.args.seuil_pos < 1:
                round_method = round_price_for_put_credit_spread
        return int(round_method(float(self.args.seuil_pos) * a_price))

    def get_et1_et2(self):
        return self.args.et1, self.args.et2

    def get_st1_st2(self):
        return self.args.st1, self.args.st2

    def get_target_day_offset(self):
        # Nombre de séances dans le futur utilisées pour le Close de la cible (1 = demain).
        return int(getattr(self.args, "target_day_offset", 1))

    def fit(self, X, y, top_models_df, model_factory):
        """
        Entraîne tous les modèles du top sur les données fournies.

        Parameters
        ----------
        X : pd.DataFrame
            Données complètes contenant toutes les features possibles.
        y : array-like
            Target binaire.
        top_models_df : pd.DataFrame
            DataFrame contenant au minimum:
            - 'Model'
            - 'Features_str' ou 'Features'
            - éventuellement 'CV_F1_Score'
        model_factory : callable ou dict
            Une fonction qui retourne un dict comme get_models(), ou directement un dict.
            Ce dict doit mapper nom de modèle -> (type, estimateur).
        """
        if len(top_models_df) == 0:
            raise ValueError("top_models_df est vide, impossible de créer un agrégat.")

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        y_arr = np.asarray(y)
        self.classes_ = np.unique(y_arr)

        #if len(self.classes_) != 2:
        #    raise ValueError("TopNEnsembleModel est conçu pour une classification binaire.")

        # Par convention, la classe positive est la dernière classe (ex: 1 si classes=[0, 1])
        self.positive_class_ = self.classes_[-1]

        self.models_ = []
        self.n_models_ = int(len(top_models_df))

        for _, row in top_models_df.iterrows():
            if isinstance(row.get('Features_str', None), str):
                features = row['Features_str'].split('|')
            elif 'Features' in row:
                features = list(row['Features'])
            else:
                raise KeyError("top_models_df doit contenir 'Features_str' ou 'Features'.")

            model_name = row['Model']

            missing_features = [f for f in features if f not in X.columns]
            if missing_features:
                raise KeyError(f"Features manquantes dans X: {missing_features}")

            factory_output = model_factory() if callable(model_factory) else model_factory
            data_type, estimator = factory_output[model_name]

            if data_type == 'scaled':
                pipe = Pipeline([
                    ('scaler', StandardScaler()),
                    ('model', estimator)
                ])
            else:
                pipe = Pipeline([
                    ('model', estimator)
                ])

            pipe.fit(X[features], y_arr)

            self.models_.append({
                'model_name': model_name,
                'features': features,
                'cv_f1_score': row.get('CV_F1_Score', np.nan),
                'pipeline': pipe
            })

        self.is_fitted_ = True
        self.metadata_ = {
            'n_models': self.n_models_,
            'threshold': self.threshold,
            'classes': self.classes_.tolist(),
            'positive_class': self.positive_class_.item() if hasattr(self.positive_class_, 'item') else self.positive_class_,
            'description': "Median of member probabilities; std as margin of error."
        }

        return self

    def _check_is_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("Le modèle n'est pas entraîné. Appelle fit(...) avant.")

    def _member_positive_probabilities(self, X):
        """
        Retourne une matrice (n_samples, n_models) contenant la probabilité
        de la classe positive pour chaque modèle membre.
        """
        self._check_is_fitted()

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        n_samples = X.shape[0]
        member_probas = []

        for info in self.models_:
            features = info['features']
            X_sub = X[features]
            pipe = info['pipeline']

            if hasattr(pipe, 'predict_proba'):
                proba = pipe.predict_proba(X_sub)

                if hasattr(pipe, 'classes_'):
                    model_classes = np.asarray(pipe.classes_)
                else:
                    final_estimator = pipe.steps[-1][1]
                    model_classes = np.asarray(getattr(final_estimator, 'classes_', []))

                if len(model_classes) == 0:
                    raise ValueError("Impossible de récupérer les classes d'un modèle membre.")

                if self.positive_class_ in model_classes:
                    pos_idx = int(np.where(model_classes == self.positive_class_)[0][0])
                    member_probas.append(np.asarray(proba[:, pos_idx], dtype=float))
                else:
                    # Cas très improbable si tous les modèles sont entraînés sur les mêmes classes.
                    member_probas.append(np.zeros(n_samples, dtype=float))
            else:
                # Fallback si un modèle n'a pas predict_proba.
                # Dans ce cas, on transforme la prédiction en probabilité 0/1.
                preds = np.asarray(pipe.predict(X_sub))
                member_probas.append((preds == self.positive_class_).astype(float))

        if len(member_probas) == 0:
            return np.empty((n_samples, 0), dtype=float)

        return np.column_stack(member_probas)

    def predict_aggregated(self, X):
        """
        Retourne un DataFrame contenant:
        - median_probability : médiane des probabilités de la classe positive
        - std_probability : écart-type des probabilités de la classe positive
        - margin_error : copie de std_probability
        - lower / upper : médiane +/- std, borné dans [0, 1]
        - predicted_class : classe prédite avec seuil
        - n_member_models : nombre de modèles membres utilisés
        """
        self._check_is_fitted()

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)

        member_probas = self._member_positive_probabilities(X)

        if member_probas.shape[1] == 0:
            raise RuntimeError("Aucun modèle membre disponible pour prédire.")

        median_probability = np.median(member_probas, axis=1)
        std_probability = np.std(member_probas, axis=1, ddof=0)

        lower = np.clip(median_probability - std_probability, 0.0, 1.0)
        upper = np.clip(median_probability + std_probability, 0.0, 1.0)

        predicted_class = np.where(
            median_probability >= self.threshold,
            self.positive_class_,
            self.classes_[0]
        )

        return pd.DataFrame(
            {
                'median_probability': median_probability,
                'std_probability': std_probability,
                'margin_error': std_probability,
                'lower_median_minus_std': lower,
                'upper_median_plus_std': upper,
                'predicted_class': predicted_class,
                'n_member_models': member_probas.shape[1]
            },
            index=X.index
        )

    def predict(self, X):
        """
        Retourne la classe prédite via la seuil sur la médiane des probabilités.
        """
        return self.predict_aggregated(X)['predicted_class'].to_numpy()

    def predict_proba(self, X):
        """
        Retourne une approximation binaire de predict_proba:
        colonne 0 = 1 - médiane positive
        colonne 1 = médiane positive
        """
        self._check_is_fitted()

        if len(self.classes_) != 2:
            raise NotImplementedError("predict_proba n'est disponible que pour le cas binaire.")

        p_positive = self.predict_aggregated(X)['median_probability'].to_numpy()
        return np.column_stack([1.0 - p_positive, p_positive])

    def save(self, filepath):
        """
        Sauvegarde le modèle agrégé sur disque avec pickle.
        """
        directory = os.path.dirname(os.path.abspath(filepath))
        if directory:
            os.makedirs(directory, exist_ok=True)

        try:
            with open(filepath, 'wb') as f:
                joblib.dump(self, f, compress=3)
            return True
        except:
            return False

    @staticmethod
    def load(filepath):
        """
        Charge un modèle agrégé depuis le disque.
        """
        # Compat ascendante : d'anciens modèles ont été picklés alors que SingleClassSafeClassifier
        # vivait dans le script miner lancé en __main__ (référence '__main__.SingleClassSafeClassifier').
        # On expose la classe dans __main__/__mp_main__ pour que pickle la résolve, quel que soit le
        # chargeur (y compris les workers multiprocessing spawn du beta/gamma).
        for _mod_name in ("__main__", "__mp_main__"):
            _mod = sys.modules.get(_mod_name)
            if _mod is not None and not hasattr(_mod, "SingleClassSafeClassifier"):
                setattr(_mod, "SingleClassSafeClassifier", SingleClassSafeClassifier)
        try:
            model = joblib.load(filepath)
            return model
        except Exception as eeee:
            print(eeee)
            traceback.print_exc()
            pass


def _resolve_beta(args):
    beta = getattr(args, "beta", None)
    if beta is None:
        beta = {"balanced": 1.0, "precision": 0.5, "recall": 2.0}[getattr(args, "favor", "balanced")]
    beta = float(beta)
    assert beta >= 0, "--beta doit être >= 0 (0 = précision pure)."
    return beta


def _scoring_spec(beta):
    # ('fbeta', beta) est résolu en make_scorer côté worker ; 'f1_weighted' = comportement historique.
    return "f1_weighted" if beta == 1.0 else ("fbeta", beta)


def _weighted_score(y_true, y_pred, beta):
    if beta == 1.0:
        return f1_score(y_true, y_pred, average="weighted", zero_division=0)
    return fbeta_score(y_true, y_pred, beta=beta, average="weighted", zero_division=0)


def _worker_processor(use_cases__shared, master_cmd__shared, out__shared, k):
    # Attendre le Go du master
    while True:
        with master_cmd__shared.get_lock():
            if 0 != master_cmd__shared.value:
                break
        time.sleep(0.333)
    # for cle, valeur in os.environ.items(): print(f"{cle}: {valeur}")
    # Traitement des requêtes
    all_results_computed, best_mean_cv_f1, times = [], 0., [0]
    while True:
        t1 = time.time()
        try:
            tmp = use_cases__shared.get(timeout=0.033)
        except:
            time.sleep(3.033)
            try:
                tmp = use_cases__shared.get(timeout=0.033)
            except:
                time.sleep(9.033)
                try:
                    tmp = use_cases__shared.get(timeout=0.033)
                except:
                    break
        try:
            with io.BytesIO(tmp) as memoire:
                # On recharge le tuple et on réaffecte chaque variable dans le même ordre
                pipe, X_train_sub, y_train, tscv, scoring, features_str, model_name, combo_list, alpha = pickle.load(memoire)

            # for i, (tr, te) in enumerate(tscv.split(X_train_sub)):
            #     y_tr = y_train.iloc[tr] if hasattr(y_train, "iloc") else y_train[tr]
            #     classes, counts = np.unique(y_tr, return_counts=True)
            #     print(f"Fold {i}: n={len(y_tr)} classes={classes} counts={counts}")

            if isinstance(scoring, tuple):
                scoring = make_scorer(fbeta_score, beta=scoring[1], average="weighted", zero_division=0)
            cv_scores = cross_val_score(pipe, X_train_sub, y_train, cv=tscv, scoring=scoring, n_jobs=1, error_score=np.nan)
            # Calculate mean/std ignoring NaNs from failed folds
            if np.isnan(cv_scores).all():
                # If all folds failed (e.g., target is completely uniform in this timespan)
                mean_cv_f1 = 0.0
                std_cv_f1 = 0.0
            else:
                mean_cv_f1 = np.nanmean(cv_scores)
                std_cv_f1 = np.nanstd(cv_scores)

            adjusted_score = mean_cv_f1 - (alpha * std_cv_f1)

            # On s'assure que le score ne devienne pas négatif par accident
            adjusted_score = max(0.0, adjusted_score)
            all_results_computed.append({
                'Model': model_name,
                'Num_Features': len(combo_list),
                'Features_str': features_str,
                'CV_F1_Score': adjusted_score,  # Utilisation du score pénalisé
                'Raw_Mean_F1': mean_cv_f1,  # Optionnel : pour garder une trace du vrai score
                'Std_F1': std_cv_f1  # Optionnel : pour analyse
            })

            if adjusted_score > best_mean_cv_f1:
                best_mean_cv_f1 = adjusted_score

            if 0 == len(all_results_computed) % int(os.environ.get("Q__DISPLAY_RATE", 100000)):
                mean_total_score = [result['CV_F1_Score'] for result in all_results_computed]
                mean_total_score = sum(mean_total_score) / len(mean_total_score)
                print(
                    f"[{str(os.getpid()):<6}:{str(k):<4}] {best_mean_cv_f1:8.8f} :: {mean_total_score:8.8f}  "
                    f"| {len(all_results_computed):6d} cases computed  "
                    f"| Mean time per pass: {format_duration(np.mean(times))}"
                )
        except Exception as e:
            print(e)

        t2 = time.time()
        times.append(t2 - t1)

    out__shared.put(all_results_computed)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Entraînement et évaluation de modèles de classification sur données intraday.")

    # Ticker de l'actif financier (ex: ^GSPC)
    parser.add_argument('--ticker', type=str, default="^GSPC", help="Ticker de l'actif à analyser.")

    # Identifiant du dataset à charger
    parser.add_argument('--dataset-id', type=str, default="intraday_1min", help="ID du dataset à charger.")
    parser.add_argument('--ibkr', action="store_true", default=False, help="Utilisation des données historiques de IBKR pour créer le dataset.")

    # Nombre de workers pour le multiprocessing
    parser.add_argument('--nb-worker', type=int, default=12, help="Nombre de workers pour l'évaluation parallèle.")

    # Périodes des indicateurs techniques
    parser.add_argument('--ema9', type=int, default=9, help="Période de la première EMA.")
    parser.add_argument('--ema21', type=int, default=21, help="Période de la deuxième EMA.")
    parser.add_argument('--rsi14', type=int, default=14, help="Période du RSI.")
    parser.add_argument('--macd5', type=int, default=5, help="Période du signal MACD.")

    # Fenêtre d'analyse matinale (calcul des features)
    parser.add_argument('--st1', type=str, default="09:30", help="Heure de début de la fenêtre d'analyse (HH:MM).")
    parser.add_argument('--st2', type=str, default="10:00", help="Heure de fin de la fenêtre d'analyse (HH:MM).")

    # Fenêtre cible après-midi (calcul du MaxHigh/MinLow pour la target)
    parser.add_argument('--et1', type=str, default="15:55", help="Heure de début de la fenêtre cible (HH:MM).")
    parser.add_argument('--et2', type=str, default="16:00", help="Heure de fin de la fenêtre cible (HH:MM).")

    # Définition de la cible (target)
    parser.add_argument('--target-day-offset', '--target-days-ahead', type=int, default=1,
                        help="Nombre de SÉANCES dans le futur pour le Close utilisé comme cible. "
                             "1 (défaut) = close de demain, 0 = close du jour même, 2 = close de dans 2 séances, etc. "
                             "Le décalage suit le calendrier de bourse du dataset (jours disponibles), pas le calendrier civil.")
    parser.add_argument('--seuil-pos', type=float, default=1., help="Seuil multiplicateur du Daily Open pour la cible. Si >1, arrondi au 5 supérieur et si <1, arrondi au 5 inférieur (voir --round-strike)")
    parser.add_argument('--seuil-pos-atr', type=float, default=None, help="Si != None, a préséance sur --seuil-pos. Seuil = Niveau (--target-definition) + mult signé * ATR-14 (Wilder, bougies 1-minute de la fenêtre matinale st1->st2, figé à st2). + au-dessus du niveau, - en dessous.")
    parser.add_argument('--round-strike', type=str2bool, default=True, help="Arrondir le seuil au multiple de 5 (call: supérieur, put: inférieur) pour <option_credit_spread_style>. Defaut: true.")
    parser.add_argument('--use-build-df-close', action="store_true", default=False, help="Utilise la fonction `build_df_future_close_target`, qui utilse un close future.")
    parser.add_argument('--et-gt-open', type=int, default=1,
                        help="1 si la cible est: MinLow  > (Open * seuil)  pour <option_credit_spread_style>"
                             "0 si la cible est: MaxHigh < (Open * seuil)  pour <option_credit_spread_style>"
                             "1 si la cible est: Close(t+N) > (Niveau * seuil)  pour <option_credit_spread_style>"
                             "0 si la cible est: Close(t+N) < (Niveau * seuil)  pour <option_credit_spread_style>"
                        )
    parser.add_argument('--target-definition', type=str, default="open_as_level", choices=["open_as_level", "last_morning_close_as_level", "last_morning_vwap_as_level"], help="Définition de la cible à utiliser")
    parser.add_argument('--style-execution', type=str, default="option_credit_spread_style", choices=["option_credit_spread_style", "trader_style"], help="Définition du mode d'exécution à utiliser")
    parser.add_argument("--n-split", "--train-ratio", type=float, default=0.85, help="Train/Test split ratio (default: 0.85).")
    parser.add_argument("--embargo-days", type=int, default=0,
                        help="Optionnel: retire les N dernières journées du TRAIN (purge). Utile avec --target-day-offset > 0 "
                             "car la cible de ces journées chevauche la période de TEST. 0 (défaut) = split inchangé.")

    # Sélection des features
    parser.add_argument('--limit-feature-dim', type=int, default=20, help="Nombre min de features à utiliser. Plus petit == plus de combinaisons à évaluer.")
    parser.add_argument('--random-feature-dim', type=int, nargs=2, default=None, metavar=('N', 'M'),
                        help="Tire M combinaisons aléatoires d'au moins N features, sans doublons (remplace l'énumération "
                             "exhaustive de --limit-feature-dim). M est plafonné à la taille de l'espace des combinaisons. Ex: --random-feature-dim 5 2000.")

    #
    parser.add_argument("--realtime", action="store_true", default=False, help="Run in real-time mode to check for live signals using a saved model.")
    parser.add_argument("--modelfile", type=str, default=None, help="Specific model filename to load in real-time mode. If not provided, loads the latest model.")
    parser.add_argument("--output-dir", type=str, default="quant", help="Model save directory")

    # Optimisation
    parser.add_argument("--n-splits-tscv", type=int, default=6, help="")
    parser.add_argument("--alpha", type=float, default=1., help="")
    parser.add_argument("--favor", type=str, default="balanced", choices=["balanced", "precision", "recall"],
                        help="Favorise la précision ou le rappel dans l'optimisation CV via un score F-beta pondéré: "
                             "precision => beta=0.5, recall => beta=2. balanced (défaut) => beta=1 = F1, comportement historique.")
    parser.add_argument("--beta", type=float, default=None,
                        help="Beta explicite du score F-beta, a préséance sur --favor. <1 favorise la précision, >1 le rappel, 1 = F1, 0 = précision pure.")

    return parser.parse_args()


def run_realtime(modelfile, verbose, daily_df_precomputed):
    # Load model
    model = TopNEnsembleModel.load(modelfile)
    if model is None: return {"result": None, "model_args": None}
    # Load data
    daily_df = daily_df_precomputed
    if daily_df is None:
        daily_df = factory_load_data(_dataset_id=model.args.dataset_id, _ticker=model.args.ticker, _args={"realtime": True})
        if isinstance(daily_df.columns, pd.MultiIndex): daily_df.columns = daily_df.columns.get_level_values(0)
        daily_df = daily_df.sort_index()
    if verbose: print(f"Dataset :: {daily_df.index[0]} --> {daily_df.index[-1]}")

    # Build dataset
    X_new = build_df(df=daily_df, args=Namespace(st1=model.args.st1, st2=model.args.st2, ema9=model.args.ema9, ema21=model.args.ema21, rsi14=model.args.rsi14,
                                                 macd5=model.args.macd5, seuil_pos=model.args.seuil_pos, et1=model.args.et1, et2=model.args.et2, verbose=verbose,
                                                 n_split=getattr(model.args, "n_split", 0.9), # Backward compatibility
                                                 target_definition=getattr(model.args, "target_definition", "open_as_level"),),
                     generate_for_realtime=True)
    if verbose: print(f"Journée de la prédiction: {X_new.index[-1:]}")
    agg = model.predict_aggregated(X_new.iloc[-1:])
    if verbose: print(f"Prédiction: {agg[['median_probability', 'std_probability', 'predicted_class']]}")
    return {"result": agg[['median_probability', 'std_probability', 'predicted_class']], "model_args": model.args}


def build_df(df, args, generate_for_realtime=False):
    # Récupérer les variables du shell
    heure_debut_str = str(args.st1)
    heure_fin_str = str(args.st2)

    time_debut = datetime.strptime(heure_debut_str, "%H:%M").time()
    time_fin = datetime.strptime(heure_fin_str, "%H:%M").time()

    assert time_debut < time_fin and time_debut >= datetime.strptime("09:30", "%H:%M").time()
    assert time_fin >=  datetime.strptime("09:45", "%H:%M").time()
    assert (df.index[1] - df.index[0]).seconds == 60, f"{df.index[1]} - {df.index[0]}"

    ema_9 = int(getattr(args, "ema9", 9))
    ema_21 = int(getattr(args, "ema21", 21))
    rsi_14 = int(getattr(args, "rsi14", 14))
    macd_5 = int(getattr(args, "macd5", 5))
    fenetre_analysee = (time_debut, time_fin)
    seuil_pos = float(args.seuil_pos)

    # ---------------------------------------------------------
    # 1.5 NOUVELLE LOGIQUE DE CIBLE (TARGET)
    # ---------------------------------------------------------
    # 1. Récupérer le prix d'ouverture quotidien (Daily Open)
    daily_open = df.groupby(df.index.date)['Open'].first()

    # 2. Filtrer les données pour la fenêtre cible
    time_15ish = datetime.strptime(str(args.et1), "%H:%M").time()
    time_16ish = datetime.strptime(str(args.et2), "%H:%M").time()

    afternoon_mask = (df.index.time >= time_15ish) & (df.index.time <= time_16ish)
    df_afternoon = df[afternoon_mask]

    assert time_15ish < time_16ish <= datetime.strptime("16:00", "%H:%M").time()

    # 3. Récupérer le "MaxHigh" (plus haut) de cette fenêtre et son équivalent "MinLow".
    max_high_15ish_16ish = df_afternoon.groupby(df_afternoon.index.date)['High'].max()
    min_low_15ish_16ish  = df_afternoon.groupby(df_afternoon.index.date)['Low'].min()

    # ---------------------------------------------------------
    # 2. Analyse de la fenêtre et Feature Engineering
    # ---------------------------------------------------------
    morning_mask = (df.index.time >= fenetre_analysee[0]) & (df.index.time <= fenetre_analysee[1])
    df_morning = df[morning_mask].copy()
    df_morning['typical_price'] = (df_morning['High'] + df_morning['Low'] + df_morning['Close']) / 3.0
    df_morning['tp_vol'] = df_morning['typical_price'] * df_morning['Volume']
    df_morning['up_volume'] = np.where(df_morning['Close'] > df_morning['Open'], df_morning['Volume'], 0)

    daily_morning_groups = df_morning.groupby(df_morning.index.date)

    df_morning['cum_tp_vol'] = daily_morning_groups['tp_vol'].cumsum()
    df_morning['cum_vol'] = daily_morning_groups['Volume'].cumsum()
    df_morning['cum_up_vol'] = daily_morning_groups['up_volume'].cumsum()
    df_morning['vwap'] = np.where(df_morning['cum_vol'] > 0, df_morning['cum_tp_vol'] / df_morning['cum_vol'], np.nan)
    df_morning['vwap_slope'] = daily_morning_groups['vwap'].diff()
    df_morning['vwap_deriv'] = daily_morning_groups['vwap_slope'].diff()

    morning_groups = df_morning.groupby(df_morning.index.date)

    def calc_rsi(series, period=14):
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    df_morning['ema_9'] = morning_groups['Close'].transform(lambda x: x.ewm(span=ema_9, adjust=False).mean())
    df_morning['ema_21'] = morning_groups['Close'].transform(lambda x: x.ewm(span=ema_21, adjust=False).mean())
    df_morning['rsi_14'] = morning_groups['Close'].transform(lambda x: calc_rsi(x, period=rsi_14))
    df_morning['macd_line'] = df_morning['ema_9'] - df_morning['ema_21']
    df_morning['macd_signal'] = morning_groups['macd_line'].transform(lambda x: x.ewm(span=macd_5, adjust=False).mean())
    df_morning['macd_hist'] = df_morning['macd_line'] - df_morning['macd_signal']
    df_morning['ema_diff'] = df_morning['ema_9'] - df_morning['ema_21']

    df_morning__last_close_value = morning_groups['Close'].last()
    df_morning__last_vwap_value  = morning_groups['vwap'].last()

    # Agrégation journalière
    df_morning['is_above_vwap'] = df_morning['Close'] > df_morning['vwap']
    pct_above_vwap_series = morning_groups['is_above_vwap'].mean()
    # En % du VWAP de fin de matinée : invariant à l'échelle des prix sur long historique
    last_slope_series = morning_groups['vwap_slope'].last() / df_morning__last_vwap_value * 100
    last_deriv_series = morning_groups['vwap_deriv'].last() / df_morning__last_vwap_value * 100

    morning_high = morning_groups['High'].max()
    morning_low = morning_groups['Low'].min()
    morning_open = morning_groups['Open'].first()
    morning_close_hhmm = morning_groups['Close'].last()
    morning_range_pct = ((morning_high - morning_low) / morning_open) * 100

    morning_high_ref = morning_groups.apply(lambda g: g['High'].iloc[:-1].max(), include_groups=False)
    morning_low_ref = morning_groups.apply(lambda g: g['Low'].iloc[:-1].min(), include_groups=False)

    breakout_signal = pd.Series(0, index=morning_close_hhmm.index, dtype=int)
    breakout_signal[morning_close_hhmm > morning_high_ref] = 1
    breakout_signal[morning_close_hhmm < morning_low_ref] = -1

    total_morning_vol = morning_groups['Volume'].sum()
    total_morning_up_vol = morning_groups['up_volume'].sum()
    up_volume_ratio = total_morning_up_vol / total_morning_vol

    vwap_1030 = morning_groups['vwap'].last()
    vwap_distance_pct = ((morning_close_hhmm - vwap_1030) / vwap_1030) * 100

    df_morning['cross_vwap'] = (df_morning['Close'] > df_morning['vwap']).astype(int)
    vwap_crossings = morning_groups['cross_vwap'].apply(lambda x: x.diff().abs().sum() / 2)

    rsi_last = morning_groups['rsi_14'].last()
    rsi_first = morning_groups['rsi_14'].first()
    rsi_delta = rsi_last - rsi_first

    ema9_last = morning_groups['ema_9'].last()
    close_ema9_dist_pct = ((morning_close_hhmm - ema9_last) / ema9_last) * 100
    ema_cross_direction = np.sign(morning_groups['ema_diff'].last())

    # En % du close de fin de matinée : invariant à l'échelle des prix sur long historique
    macd_hist_last = morning_groups['macd_hist'].last() / morning_close_hhmm * 100
    macd_hist_first = morning_groups['macd_hist'].first() / morning_close_hhmm * 100
    macd_hist_delta = macd_hist_last - macd_hist_first

    daily_morning_open = daily_morning_groups['Open'].first()
    daily_morning_close = daily_morning_groups['Close'].last()
    prev_daily_morning_close = daily_morning_close.shift(1)

    daily_df = pd.DataFrame({
        'pct_above_vwap_morning': pct_above_vwap_series,
        'last_vwap_slope': last_slope_series,
        'last_vwap_deriv': last_deriv_series,
        'morning_range_pct': morning_range_pct,
        'breakout_signal': breakout_signal,
        'up_volume_ratio': up_volume_ratio,
        'vwap_distance_pct': vwap_distance_pct,
        'vwap_crossings': vwap_crossings,
        'rsi_last': rsi_last,
        'rsi_delta': rsi_delta,
        'close_ema9_dist_pct': close_ema9_dist_pct,
        'ema_cross_direction': ema_cross_direction,
        'macd_hist_last': macd_hist_last,
        'macd_hist_delta': macd_hist_delta,
        'Morning_Open': daily_morning_open,
        'Morning_Close': daily_morning_close,
        'Morning_VWAP': df_morning__last_vwap_value,
        'gap_pct': ((daily_morning_open - prev_daily_morning_close) / prev_daily_morning_close) * 100,
        # Rendements CUMULÉS 1..4 jours se terminant AUJOURD'HUI (close matin connu à st2).
        # Nom 'prev_day_return' conservé tel quel pour compatibilité avec les modèles sauvegardés.
        'prev_day_return_t1': ((daily_morning_close - prev_daily_morning_close) / prev_daily_morning_close) * 100,
        'prev_day_return_t2': ((daily_morning_close - prev_daily_morning_close.shift(1)) / prev_daily_morning_close.shift(1)) * 100,
        'prev_day_return_t3': ((daily_morning_close - prev_daily_morning_close.shift(2)) / prev_daily_morning_close.shift(2)) * 100,
        'prev_day_return_t4': ((daily_morning_close - prev_daily_morning_close.shift(3)) / prev_daily_morning_close.shift(3)) * 100,
        # Rendements JOUR PAR JOUR des jours précédents : lag1 = veille, lag2 = avant-hier, lag3 = j-3, lag4 = j-4
        'day_return_lag1': ((prev_daily_morning_close - prev_daily_morning_close.shift(1)) / prev_daily_morning_close.shift(1)) * 100,
        'day_return_lag2': ((prev_daily_morning_close.shift(1) - prev_daily_morning_close.shift(2)) / prev_daily_morning_close.shift(2)) * 100,
        'day_return_lag3': ((prev_daily_morning_close.shift(2) - prev_daily_morning_close.shift(3)) / prev_daily_morning_close.shift(3)) * 100,
        'day_return_lag4': ((prev_daily_morning_close.shift(3) - prev_daily_morning_close.shift(4)) / prev_daily_morning_close.shift(4)) * 100,
    })

    feature_cols = [
        'pct_above_vwap_morning',
        'last_vwap_slope',
        'last_vwap_deriv',
        'morning_range_pct',
        'breakout_signal',
        'up_volume_ratio',
        'vwap_distance_pct',
        'vwap_crossings',
        'rsi_last',
        'rsi_delta',
        'close_ema9_dist_pct',
        'ema_cross_direction',
        'macd_hist_last',
        'macd_hist_delta',
        'gap_pct',
        'prev_day_return_t1',
        #'prev_day_return_t2',
        #'prev_day_return_t3',
        #'prev_day_return_t4',
        'day_return_lag1',
        #'day_return_lag2',
        #'day_return_lag3',
        #'day_return_lag4',
        # 'Morning_Open',
        # 'Morning_Close',
        # 'Morning_VWAP',
    ]
    style_execution = getattr(args, "style_execution", "option_credit_spread_style")
    target_definition, str_target_def = getattr(args, "target_definition", "open_as_level"), ""
    if getattr(args, "verbose", True): print(f"Execution Style: {style_execution}   Target Definition: {target_definition}")
    if getattr(args, "verbose", True): print(f"X is: Features computed from {heure_debut_str} and {heure_fin_str} and from previous days")
    if generate_for_realtime:
        X = daily_df[feature_cols].copy()
        if getattr(args, "verbose", True): print(f"[REALTIME] [{len(X):5d}]  {X.index[0].strftime('%Y-%m-%d')} --> {X.index[-1].strftime('%Y-%m-%d')}")
        if getattr(args, "verbose", True): print(f"[REALTIME] Fenetre analyse: {fenetre_analysee}")
        if getattr(args, "verbose", True): print(f"[REALTIME] Fenetre cible  : {(time_15ish, time_16ish)}")
        return X

    # ---------------------------------------------------------
    # 2.5 APPLICATION DE LA NOUVELLE CIBLE
    # ---------------------------------------------------------
    strict_sup = int(args.et_gt_open)
    assert strict_sup in [0, 1]
    seuil_pos_atr = getattr(args, "seuil_pos_atr", None)
    round_strike = bool(getattr(args, "round_strike", True))
    round_method = lambda x: x
    if round_strike:
        if seuil_pos_atr is not None:
            if seuil_pos_atr > 0:   round_method = round_price_for_call_credit_spread
            elif seuil_pos_atr < 0: round_method = round_price_for_put_credit_spread
        elif seuil_pos > 1:    round_method = round_price_for_call_credit_spread
        elif seuil_pos < 1:    round_method = round_price_for_put_credit_spread

    atr14_morning = None
    if seuil_pos_atr is not None:
        # ATR-14 Wilder sur les bougies 1-minute de la fenêtre matinale (st1->st2), figé à st2.
        # >=14 bougies requises ; la fenêtre en fournit au moins 16 (assert st2 >= 09:45).
        def _atr14_last(g):
            prev_c = g['Close'].shift(1)
            tr = pd.concat([
                g['High'] - g['Low'],
                (g['High'] - prev_c).abs(),
                (g['Low'] - prev_c).abs(),
            ], axis=1).max(axis=1)
            return tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
        atr14_morning = df_morning.groupby(df_morning.index.date).apply(_atr14_last, include_groups=False)
        # Les jours sans ATR valide (<14 bougies matinales) sont exclus du dataset, pas étiquetés 0
        daily_df = daily_df.loc[atr14_morning.reindex(daily_df.index).notna()].copy()

    if "open_as_level" == target_definition:
        str_target_def = "Daily Open"
        niveau = daily_open.reindex(daily_df.index)
    elif "last_morning_close_as_level" == target_definition:
        str_target_def = "Daily Morning Close"
        niveau = df_morning__last_close_value.reindex(daily_df.index)
    elif "last_morning_vwap_as_level" == target_definition:
        str_target_def = "Daily Morning VWAP Close"
        niveau = df_morning__last_vwap_value.reindex(daily_df.index)
    else: assert False

    if style_execution == "option_credit_spread_style":
        if seuil_pos_atr is not None:
            seuil_calcule = (niveau + seuil_pos_atr * atr14_morning.reindex(daily_df.index)).apply(round_method)
            str_seuil = f"{str_target_def} + {seuil_pos_atr}*ATR14(morning)"
        else:
            assert 0.9 < seuil_pos < 1.1
            seuil_calcule = (niveau * seuil_pos).apply(round_method)
            str_seuil = f"{str_target_def} * {seuil_pos}"
        if 1 == strict_sup:
            daily_df['target'] = (min_low_15ish_16ish.reindex(daily_df.index) > seuil_calcule).astype(int)
            if getattr(args, "verbose", True): print(f"Y is: There is a MIN-LOW value between {time_15ish} and {time_16ish} that is '>' than {str_seuil}")
        else:
            daily_df['target'] = (max_high_15ish_16ish.reindex(daily_df.index) < seuil_calcule).astype(int)
            if getattr(args, "verbose", True): print(f"Y is: There is a MAX-HIGH value between {time_15ish} and {time_16ish} that is '<' than {str_seuil}")
    if style_execution == "trader_style":
        assert target_definition in ("last_morning_close_as_level", "last_morning_vwap_as_level")
        if seuil_pos_atr is not None:
            seuil_calcule = niveau + seuil_pos_atr * atr14_morning.reindex(daily_df.index)
            str_seuil = f"{str_target_def} + {seuil_pos_atr}*ATR14(morning)"
            seuil_sign = seuil_pos_atr
        else:
            assert -.1 < seuil_pos < .1
            seuil_calcule = niveau + (niveau * seuil_pos)
            str_seuil = f"{str_target_def} + {seuil_pos}*{str_target_def}"
            seuil_sign = seuil_pos
        if 1 == strict_sup:
            assert seuil_sign > 0.
            daily_df['target'] = (max_high_15ish_16ish.reindex(daily_df.index) > seuil_calcule).astype(int)
            if getattr(args, "verbose", True): print(f"Y is: There is a value between {time_15ish} and {time_16ish} that is '>' than {str_seuil}")
        else:
            assert seuil_sign < 0.
            daily_df['target'] = (min_low_15ish_16ish.reindex(daily_df.index) < seuil_calcule).astype(int)
            if getattr(args, "verbose", True): print(f"Y is: There is a value between {time_15ish} and {time_16ish} that is '<' than {str_seuil}")
    daily_df = daily_df.dropna(subset=feature_cols + ['target'])

    experience_str_desc = ""
    seuil_str = f"{seuil_pos}" if seuil_pos_atr is None else f"{seuil_pos_atr:.1f}atr1min"
    if style_execution == "option_credit_spread_style":
        round_str = "" if round_strike else "noround__"
        experience_str_desc = (f"{seuil_str}__{round_str}{heure_debut_str}-{heure_fin_str}__{time_15ish}-{time_16ish}_High_{strict_sup}_Open__"
            f"{ema_9}{ema_21}{rsi_14}{macd_5}__").replace('datetime.time', '').replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace(':', '')
    if style_execution == "trader_style":
        _str_2 = f"MaxHigh" if 1 == strict_sup else "MinLow"
        experience_str_desc = (f"{seuil_str}__{heure_debut_str}-{heure_fin_str}__{time_15ish}-{time_16ish}__{_str_2}__"
            f"{ema_9}{ema_21}{rsi_14}{macd_5}__").replace('datetime.time', '').replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace(':', '')

    # ---------------------------------------------------------
    # 3. Préparation des données et Split Temporel
    # ---------------------------------------------------------
    X = daily_df[feature_cols].copy()
    y = daily_df['target'].copy()

    # Split temporel strict
    split_idx = int(len(daily_df) * float(getattr(args, "n_split", 0.9)))

    X_train, X_test = X.iloc[:split_idx].copy(), X.iloc[split_idx:].copy()
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    if getattr(args, "verbose", True):
        print(f"[TRAIN] [{len(X_train):5d}]  {X_train.index[0].strftime('%Y-%m-%d')} --> {X_train.index[-1].strftime('%Y-%m-%d')}")
        print(f"[TEST]  [{len(X_test):5d}]  {X_test.index[0].strftime('%Y-%m-%d')} --> {X_test.index[-1].strftime('%Y-%m-%d')}\n")
    assert len(X>0) and len(X)==len(y)
    return {
        "full_df": daily_df.copy(),
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_cols": ["target"],
        "experience_str_desc": experience_str_desc
    }


def build_df_future_close_target(df, args, generate_for_realtime=False):
    verbose = bool(getattr(args, "verbose", True))

    # Récupérer les variables du shell
    heure_debut_str = str(args.st1)
    heure_fin_str = str(args.st2)

    time_debut = datetime.strptime(heure_debut_str, "%H:%M").time()
    time_fin = datetime.strptime(heure_fin_str, "%H:%M").time()

    assert time_debut < time_fin and time_debut >= datetime.strptime("09:30", "%H:%M").time()
    assert time_fin >=  datetime.strptime("09:45", "%H:%M").time()
    assert (df.index[1] - df.index[0]).seconds == 60, f"{df.index[1]} - {df.index[0]}"

    ema_9 = int(getattr(args, "ema9", 9))
    ema_21 = int(getattr(args, "ema21", 21))
    rsi_14 = int(getattr(args, "rsi14", 14))
    macd_5 = int(getattr(args, "macd5", 5))
    fenetre_analysee = (time_debut, time_fin)
    seuil_pos = float(args.seuil_pos)

    # ---------------------------------------------------------
    # 1.5 NOUVELLE LOGIQUE DE CIBLE (TARGET)
    #     La cible n'utilise plus le MaxHigh/MinLow de la fenêtre après-midi:
    #     elle utilise le CLOSE de la séance t+N (N = --target-day-offset, défaut 1 = demain).
    #     Le niveau de référence (Daily Open / Morning Close / Morning VWAP) et le seuil
    #     (--seuil-pos / --seuil-pos-atr / --round-strike) restent calculés exactement pareil.
    # ---------------------------------------------------------
    target_day_offset = int(getattr(args, "target_day_offset", 1))
    assert target_day_offset >= 0, "--target-day-offset doit être >= 0 (0 = close du jour même, 1 = close de demain)."

    # 1. Prix d'ouverture quotidien (Daily Open) + Close quotidien (dernière bougie 1-min de la séance).
    daily_open = df.groupby(df.index.date)['Open'].first()
    daily_close = df.groupby(df.index.date)['Close'].last()

    # 2. Close FUTUR: décalage de N séances sur le calendrier de bourse du dataset.
    #    IMPORTANT: le shift est fait AVANT tout filtre (ATR, dropna, ...) pour que "+N jours"
    #    reste "+N séances de bourse" et non "+N lignes retenues".
    daily_dates = pd.Series(daily_close.index, index=daily_close.index)
    future_close_by_date = daily_close.shift(-target_day_offset)
    future_date_by_date = daily_dates.shift(-target_day_offset)

    # 3. Ancienne fenêtre après-midi: conservée uniquement pour validation des arguments
    #    et compatibilité des métadonnées du modèle (get_et1_et2).
    time_15ish = datetime.strptime(str(args.et1), "%H:%M").time()
    time_16ish = datetime.strptime(str(args.et2), "%H:%M").time()
    assert time_15ish < time_16ish <= datetime.strptime("16:00", "%H:%M").time()

    # ---------------------------------------------------------
    # 2. Analyse de la fenêtre et Feature Engineering
    # ---------------------------------------------------------
    morning_mask = (df.index.time >= fenetre_analysee[0]) & (df.index.time <= fenetre_analysee[1])
    df_morning = df[morning_mask].copy()
    df_morning['typical_price'] = (df_morning['High'] + df_morning['Low'] + df_morning['Close']) / 3.0
    df_morning['tp_vol'] = df_morning['typical_price'] * df_morning['Volume']
    df_morning['up_volume'] = np.where(df_morning['Close'] > df_morning['Open'], df_morning['Volume'], 0)

    daily_morning_groups = df_morning.groupby(df_morning.index.date)

    df_morning['cum_tp_vol'] = daily_morning_groups['tp_vol'].cumsum()
    df_morning['cum_vol'] = daily_morning_groups['Volume'].cumsum()
    df_morning['cum_up_vol'] = daily_morning_groups['up_volume'].cumsum()
    df_morning['vwap'] = np.where(df_morning['cum_vol'] > 0, df_morning['cum_tp_vol'] / df_morning['cum_vol'], np.nan)
    df_morning['vwap_slope'] = daily_morning_groups['vwap'].diff()
    df_morning['vwap_deriv'] = daily_morning_groups['vwap_slope'].diff()

    morning_groups = df_morning.groupby(df_morning.index.date)

    def calc_rsi(series, period=14):
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))

    df_morning['ema_9'] = morning_groups['Close'].transform(lambda x: x.ewm(span=ema_9, adjust=False).mean())
    df_morning['ema_21'] = morning_groups['Close'].transform(lambda x: x.ewm(span=ema_21, adjust=False).mean())
    df_morning['rsi_14'] = morning_groups['Close'].transform(lambda x: calc_rsi(x, period=rsi_14))
    df_morning['macd_line'] = df_morning['ema_9'] - df_morning['ema_21']
    df_morning['macd_signal'] = morning_groups['macd_line'].transform(lambda x: x.ewm(span=macd_5, adjust=False).mean())
    df_morning['macd_hist'] = df_morning['macd_line'] - df_morning['macd_signal']
    df_morning['ema_diff'] = df_morning['ema_9'] - df_morning['ema_21']

    df_morning__last_close_value = morning_groups['Close'].last()
    df_morning__last_vwap_value  = morning_groups['vwap'].last()

    # Agrégation journalière
    df_morning['is_above_vwap'] = df_morning['Close'] > df_morning['vwap']
    pct_above_vwap_series = morning_groups['is_above_vwap'].mean()
    # En % du VWAP de fin de matinée : invariant à l'échelle des prix sur long historique
    last_slope_series = morning_groups['vwap_slope'].last() / df_morning__last_vwap_value * 100
    last_deriv_series = morning_groups['vwap_deriv'].last() / df_morning__last_vwap_value * 100

    morning_high = morning_groups['High'].max()
    morning_low = morning_groups['Low'].min()
    morning_open = morning_groups['Open'].first()
    morning_close_hhmm = morning_groups['Close'].last()
    morning_range_pct = ((morning_high - morning_low) / morning_open) * 100

    morning_high_ref = morning_groups.apply(lambda g: g['High'].iloc[:-1].max(), include_groups=False)
    morning_low_ref = morning_groups.apply(lambda g: g['Low'].iloc[:-1].min(), include_groups=False)

    breakout_signal = pd.Series(0, index=morning_close_hhmm.index, dtype=int)
    breakout_signal[morning_close_hhmm > morning_high_ref] = 1
    breakout_signal[morning_close_hhmm < morning_low_ref] = -1

    total_morning_vol = morning_groups['Volume'].sum()
    total_morning_up_vol = morning_groups['up_volume'].sum()
    up_volume_ratio = total_morning_up_vol / total_morning_vol

    vwap_1030 = morning_groups['vwap'].last()
    vwap_distance_pct = ((morning_close_hhmm - vwap_1030) / vwap_1030) * 100

    df_morning['cross_vwap'] = (df_morning['Close'] > df_morning['vwap']).astype(int)
    vwap_crossings = morning_groups['cross_vwap'].apply(lambda x: x.diff().abs().sum() / 2)

    rsi_last = morning_groups['rsi_14'].last()
    rsi_first = morning_groups['rsi_14'].first()
    rsi_delta = rsi_last - rsi_first

    ema9_last = morning_groups['ema_9'].last()
    close_ema9_dist_pct = ((morning_close_hhmm - ema9_last) / ema9_last) * 100
    ema_cross_direction = np.sign(morning_groups['ema_diff'].last())

    # En % du close de fin de matinée : invariant à l'échelle des prix sur long historique
    macd_hist_last = morning_groups['macd_hist'].last() / morning_close_hhmm * 100
    macd_hist_first = morning_groups['macd_hist'].first() / morning_close_hhmm * 100
    macd_hist_delta = macd_hist_last - macd_hist_first

    daily_morning_open = daily_morning_groups['Open'].first()
    daily_morning_close = daily_morning_groups['Close'].last()
    prev_daily_morning_close = daily_morning_close.shift(1)

    daily_df = pd.DataFrame({
        'pct_above_vwap_morning': pct_above_vwap_series,
        'last_vwap_slope': last_slope_series,
        'last_vwap_deriv': last_deriv_series,
        'morning_range_pct': morning_range_pct,
        'breakout_signal': breakout_signal,
        'up_volume_ratio': up_volume_ratio,
        'vwap_distance_pct': vwap_distance_pct,
        'vwap_crossings': vwap_crossings,
        'rsi_last': rsi_last,
        'rsi_delta': rsi_delta,
        'close_ema9_dist_pct': close_ema9_dist_pct,
        'ema_cross_direction': ema_cross_direction,
        'macd_hist_last': macd_hist_last,
        'macd_hist_delta': macd_hist_delta,
        'Morning_Open': daily_morning_open,
        'Morning_Close': daily_morning_close,
        'Morning_VWAP': df_morning__last_vwap_value,
        'gap_pct': ((daily_morning_open - prev_daily_morning_close) / prev_daily_morning_close) * 100,
        # Rendements CUMULÉS 1..4 jours se terminant AUJOURD'HUI (close matin connu à st2).
        # Nom 'prev_day_return' conservé tel quel pour compatibilité avec les modèles sauvegardés.
        'prev_day_return_t1': ((daily_morning_close - prev_daily_morning_close) / prev_daily_morning_close) * 100,
        'prev_day_return_t2': ((daily_morning_close - prev_daily_morning_close.shift(1)) / prev_daily_morning_close.shift(1)) * 100,
        'prev_day_return_t3': ((daily_morning_close - prev_daily_morning_close.shift(2)) / prev_daily_morning_close.shift(2)) * 100,
        'prev_day_return_t4': ((daily_morning_close - prev_daily_morning_close.shift(3)) / prev_daily_morning_close.shift(3)) * 100,
        # Rendements JOUR PAR JOUR des jours précédents : lag1 = veille, lag2 = avant-hier, lag3 = j-3, lag4 = j-4
        'day_return_lag1': ((prev_daily_morning_close - prev_daily_morning_close.shift(1)) / prev_daily_morning_close.shift(1)) * 100,
        'day_return_lag2': ((prev_daily_morning_close.shift(1) - prev_daily_morning_close.shift(2)) / prev_daily_morning_close.shift(2)) * 100,
        'day_return_lag3': ((prev_daily_morning_close.shift(2) - prev_daily_morning_close.shift(3)) / prev_daily_morning_close.shift(3)) * 100,
        'day_return_lag4': ((prev_daily_morning_close.shift(3) - prev_daily_morning_close.shift(4)) / prev_daily_morning_close.shift(4)) * 100,
    })

    feature_cols = [
        'pct_above_vwap_morning',
        'last_vwap_slope',
        'last_vwap_deriv',
        'morning_range_pct',
        'breakout_signal',
        'up_volume_ratio',
        'vwap_distance_pct',
        'vwap_crossings',
        'rsi_last',
        'rsi_delta',
        'close_ema9_dist_pct',
        'ema_cross_direction',
        'macd_hist_last',
        'macd_hist_delta',
        'gap_pct',
        'prev_day_return_t1',
        'prev_day_return_t2',
        'prev_day_return_t3',
        'prev_day_return_t4',
        'day_return_lag1',
        'day_return_lag2',
        'day_return_lag3',
        'day_return_lag4',
        # 'Morning_Open',
        # 'Morning_Close',
        # 'Morning_VWAP',
    ]
    style_execution = getattr(args, "style_execution", "option_credit_spread_style")
    target_definition, str_target_def = getattr(args, "target_definition", "open_as_level"), ""
    if verbose: print(f"Execution Style: {style_execution}   Target Definition: {target_definition}")
    if verbose: print(f"Target: CLOSE de la séance t+{target_day_offset} (décalage en séances de bourse disponibles dans le dataset)")
    if verbose: print(f"X is: Features computed from {heure_debut_str} and {heure_fin_str} and from previous days")
    if generate_for_realtime:
        X = daily_df[feature_cols].copy()
        if verbose: print(f"[REALTIME] [{len(X):5d}]  {X.index[0].strftime('%Y-%m-%d')} --> {X.index[-1].strftime('%Y-%m-%d')}")
        if verbose: print(f"[REALTIME] Fenetre analyse: {fenetre_analysee}")
        if verbose: print(f"[REALTIME] Cible (non calculée en realtime): CLOSE t+{target_day_offset}")
        return X

    # ---------------------------------------------------------
    # 2.5 APPLICATION DE LA NOUVELLE CIBLE (CLOSE de t+N)
    # ---------------------------------------------------------
    strict_sup = int(args.et_gt_open)
    assert strict_sup in [0, 1]
    seuil_pos_atr = getattr(args, "seuil_pos_atr", None)
    round_strike = bool(getattr(args, "round_strike", True))
    round_method = lambda x: x
    if round_strike:
        if seuil_pos_atr is not None:
            if seuil_pos_atr > 0:   round_method = round_price_for_call_credit_spread
            elif seuil_pos_atr < 0: round_method = round_price_for_put_credit_spread
        elif seuil_pos > 1:    round_method = round_price_for_call_credit_spread
        elif seuil_pos < 1:    round_method = round_price_for_put_credit_spread

    atr14_morning = None
    if seuil_pos_atr is not None:
        # ATR-14 Wilder sur les bougies 1-minute de la fenêtre matinale (st1->st2), figé à st2.
        # >=14 bougies requises ; la fenêtre en fournit au moins 16 (assert st2 >= 09:45).
        def _atr14_last(g):
            prev_c = g['Close'].shift(1)
            tr = pd.concat([
                g['High'] - g['Low'],
                (g['High'] - prev_c).abs(),
                (g['Low'] - prev_c).abs(),
            ], axis=1).max(axis=1)
            return tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean().iloc[-1]
        atr14_morning = df_morning.groupby(df_morning.index.date).apply(_atr14_last, include_groups=False)
        # Les jours sans ATR valide (<14 bougies matinales) sont exclus du dataset, pas étiquetés 0
        daily_df = daily_df.loc[atr14_morning.reindex(daily_df.index).notna()].copy()

    if "open_as_level" == target_definition:
        str_target_def = "Daily Open"
        niveau = daily_open.reindex(daily_df.index)
    elif "last_morning_close_as_level" == target_definition:
        str_target_def = "Daily Morning Close"
        niveau = df_morning__last_close_value.reindex(daily_df.index)
    elif "last_morning_vwap_as_level" == target_definition:
        str_target_def = "Daily Morning VWAP Close"
        niveau = df_morning__last_vwap_value.reindex(daily_df.index)
    else: assert False

    # Close futur aligné sur les journées retenues (NaN pour les N dernières séances du dataset).
    future_close = future_close_by_date.reindex(daily_df.index)
    future_close_date = future_date_by_date.reindex(daily_df.index)
    daily_df['Future_Close'] = future_close
    daily_df['Future_Close_Date'] = future_close_date
    daily_df['Target_Day_Offset'] = target_day_offset

    str_horizon = f"CLOSE of t+{target_day_offset}"
    if style_execution == "option_credit_spread_style":
        if seuil_pos_atr is not None:
            seuil_calcule = (niveau + seuil_pos_atr * atr14_morning.reindex(daily_df.index)).apply(round_method)
            str_seuil = f"{str_target_def} + {seuil_pos_atr}*ATR14(morning)"
        else:
            assert 0.9 < seuil_pos < 1.1
            seuil_calcule = (niveau * seuil_pos).apply(round_method)
            str_seuil = f"{str_target_def} * {seuil_pos}"
        if 1 == strict_sup:
            target_condition = future_close > seuil_calcule
            if verbose: print(f"Y is: {str_horizon} is '>' than {str_seuil}")
        else:
            target_condition = future_close < seuil_calcule
            if verbose: print(f"Y is: {str_horizon} is '<' than {str_seuil}")
    if style_execution == "trader_style":
        assert target_definition in ("last_morning_close_as_level", "last_morning_vwap_as_level")
        if seuil_pos_atr is not None:
            seuil_calcule = niveau + seuil_pos_atr * atr14_morning.reindex(daily_df.index)
            str_seuil = f"{str_target_def} + {seuil_pos_atr}*ATR14(morning)"
            seuil_sign = seuil_pos_atr
        else:
            assert -.1 < seuil_pos < .1
            seuil_calcule = niveau + (niveau * seuil_pos)
            str_seuil = f"{str_target_def} + {seuil_pos}*{str_target_def}"
            seuil_sign = seuil_pos
        if 1 == strict_sup:
            assert seuil_sign > 0.
            target_condition = future_close > seuil_calcule
            if verbose: print(f"Y is: {str_horizon} is '>' than {str_seuil}")
        else:
            assert seuil_sign < 0.
            target_condition = future_close < seuil_calcule
            if verbose: print(f"Y is: {str_horizon} is '<' than {str_seuil}")

    daily_df['Seuil'] = seuil_calcule

    # Les journées sans close futur (les N dernières séances) ne doivent JAMAIS être étiquetées 0:
    # on les met à NaN puis on les exclut via le dropna final.
    target_valid = future_close.notna() & seuil_calcule.notna()
    daily_df['target'] = target_condition.astype(float).where(target_valid)
    nb_sans_close_futur = int((~target_valid).sum())
    if verbose and nb_sans_close_futur:
        print(f"[TARGET] {nb_sans_close_futur} journée(s) sans close futur disponible (t+{target_day_offset}) -> exclues du dataset")

    daily_df = daily_df.dropna(subset=feature_cols + ['target'])
    if len(daily_df) == 0:
        raise ValueError(f"Aucune journée exploitable: vérifie --target-day-offset ({target_day_offset}) et l'historique chargé.")
    daily_df['target'] = daily_df['target'].astype(int)

    experience_str_desc = ""
    seuil_str = f"{seuil_pos}" if seuil_pos_atr is None else f"{seuil_pos_atr:.1f}atr1min"
    horizon_str = f"closeT{target_day_offset:+d}"
    if style_execution == "option_credit_spread_style":
        round_str = "" if round_strike else "noround__"
        experience_str_desc = (f"{seuil_str}__{round_str}{heure_debut_str}-{heure_fin_str}__{horizon_str}_Close_{strict_sup}_Open__"
            f"{ema_9}{ema_21}{rsi_14}{macd_5}__").replace('datetime.time', '').replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace(':', '')
    if style_execution == "trader_style":
        _str_2 = "CloseAbove" if 1 == strict_sup else "CloseBelow"
        experience_str_desc = (f"{seuil_str}__{heure_debut_str}-{heure_fin_str}__{horizon_str}__{_str_2}__"
            f"{ema_9}{ema_21}{rsi_14}{macd_5}__").replace('datetime.time', '').replace('(', '').replace(')', '').replace(',', '').replace(' ', '_').replace(':', '')

    # ---------------------------------------------------------
    # 3. Préparation des données et Split Temporel
    # ---------------------------------------------------------
    X = daily_df[feature_cols].copy()
    y = daily_df['target'].copy()

    # Split temporel strict
    split_idx = int(len(daily_df) * float(getattr(args, "n_split", 0.9)))

    # Purge optionnelle (embargo) des dernières journées du TRAIN: leur cible t+N tombe dans le TEST.
    embargo_days = max(0, int(getattr(args, "embargo_days", 0) or 0))
    train_end = max(0, split_idx - embargo_days)

    X_train, X_test = X.iloc[:train_end].copy(), X.iloc[split_idx:].copy()
    y_train, y_test = y.iloc[:train_end], y.iloc[split_idx:]
    if verbose:
        print(f"[TRAIN] [{len(X_train):5d}]  {X_train.index[0].strftime('%Y-%m-%d')} --> {X_train.index[-1].strftime('%Y-%m-%d')}")
        print(f"[TEST]  [{len(X_test):5d}]  {X_test.index[0].strftime('%Y-%m-%d')} --> {X_test.index[-1].strftime('%Y-%m-%d')}\n")
        if target_day_offset > 0 and embargo_days == 0:
            print(f"[WARN] Cible à t+{target_day_offset}: les {target_day_offset} dernière(s) journée(s) du TRAIN ont une cible qui tombe dans le TEST. "
                  f"Utilise --embargo-days {target_day_offset} pour les purger.\n")
    assert len(X_train) > 0 and len(X_test) > 0, "Split vide: vérifie --n-split / --embargo-days / --target-day-offset."
    assert len(X>0) and len(X)==len(y)
    return {
        "full_df": daily_df.copy(),
        "X": X,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_cols": feature_cols,
        "target_cols": ["target"],
        "experience_str_desc": experience_str_desc
    }


def entry(args):
    # ---------------------------------------------------------
    # 1. Chargement et préparation des données
    # ---------------------------------------------------------
    # 1. Capturer les variables d'environnement commençant par Q__
    quant_env_vars = {k: v for k, v in os.environ.items() if k.startswith("Q__")}
    # 2. Construire la string des variables au format PowerShell ($env:VAR=valeur;)
    env_string = "".join([f"$env:{k}={v}; " for k, v in quant_env_vars.items()])
    # 3. Combiner le tout avec la commande Python
    command_line = f"{env_string}python " + " ".join(sys.argv)

    # ---------------------------------------------------------
    #
    # ---------------------------------------------------------
    if getattr(args, "realtime", False):
        return run_realtime(modelfile=args.modelfile, verbose=getattr(args, "verbose", True), daily_df_precomputed=getattr(args, "daily_df_precomputed", None))

    print(f"Command Line: {command_line}")
    df = factory_load_data(_dataset_id=args.dataset_id, _ticker=args.ticker, _args={"realtime": getattr(args, "realtime", False), "ibkr_hist": getattr(args, "ibkr", False)})

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.sort_index()
    print(f"{len(df)} :: {df.index[0]} --> {df.index[-1]}")

    nb_worker = int(args.nb_worker)
    # ---------------------------------------------------------
    #
    # ---------------------------------------------------------
    if getattr(args, "use_build_df_close"):
        data = build_df_future_close_target(df=df, args=args, generate_for_realtime=False)
    else:
        data = build_df(df=df, args=args, generate_for_realtime=False)
    X, y, X_train, X_test, y_train, y_test, feature_cols, experience_str_desc = itemgetter(
        "X", "y", "X_train", "X_test", "y_train", "y_test", "feature_cols", "experience_str_desc"
    )(data)

    beta = _resolve_beta(args)
    scoring_spec = _scoring_spec(beta)
    scoring_label = "F1-weighted" if beta == 1.0 else f"F{beta:g}-weighted"
    if beta != 1.0:
        experience_str_desc += f"fbeta{beta:g}__"
    print(f"Optimisation: score {scoring_label} (beta={beta:g})")

    # Si l'expérience existe, on quitte.
    if os.path.exists(args.output_dir):
        for a_file in os.listdir(args.output_dir):
            if experience_str_desc in a_file:
                print(f"Expérience {a_file} déjà présente. On quitte.")
                return None

    train_t1, train_t2 = X_train.index[0].strftime('%Y-%m-%d'), X_train.index[-1].strftime('%Y-%m-%d')
    test_t1, test_t2   = X_test.index[0].strftime('%Y-%m-%d'), X_test.index[-1].strftime('%Y-%m-%d')
    print(f"Features ({len(feature_cols)}): {str(feature_cols)[1:-2]}\n")
    # ---------------------------------------------------------
    # 4. Configuration de la Cross-Validation et des Modèles
    # ---------------------------------------------------------
    tscv = TimeSeriesSplit(n_splits=getattr(args, "n_splits_tscv", 6))

    def _get_models():
        """
        Retourne une instance fraîche de chaque modèle et son type de prétraitement.

        probability=False est utilisé pour la CV afin de ne pas ralentir les SVM.
        probability=True est utilisé pour l'agrégat final pour pouvoir
        récupérer les probabilités et calculer médiane / std.
        """
        return {
            'LogisticRegression': ('scaled', SingleClassSafeClassifier(LogisticRegression(random_state=42, max_iter=1000, C=0.1, class_weight='balanced'))),
            'RandomForest': ('raw', SingleClassSafeClassifier(RandomForestClassifier(n_estimators=150, max_depth=5, random_state=42, n_jobs=1, min_samples_leaf=8))),
            # 'SVM': ('scaled', SingleClassSafeClassifier(CalibratedClassifierCV(estimator=SVC(kernel='rbf', C=1.0, random_state=42, class_weight="balanced"), ensemble=False))),
            # 'GradientBoosting': ('raw', SingleClassSafeClassifier(GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, subsample=0.8, min_samples_leaf=8, random_state=42))),
            # 'ExtraTrees': ("raw", SingleClassSafeClassifier(ExtraTreesClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=1))),
            'GaussianNB': ("raw", SingleClassSafeClassifier(GaussianNB())),
            'HistGradientBoosting': ("raw", SingleClassSafeClassifier(HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=3, random_state=42, l2_regularization=1.0, early_stopping=False))),
            'SGDClassifier': ('scaled', SingleClassSafeClassifier(SGDClassifier(loss='log_loss',penalty='l2',alpha=1e-3,max_iter=2000,tol=1e-4,class_weight='balanced',average=True,random_state=42,))),
            #'SGD_elasticnet': ('scaled', SingleClassSafeClassifier(SGDClassifier(loss='log_loss', penalty='elasticnet', l1_ratio=0.15, alpha=1e-3,max_iter=2000, tol=1e-4, class_weight='balanced', average=True, random_state=42))),
            #'SGD_modified_huber': ('scaled', SingleClassSafeClassifier(SGDClassifier(loss='modified_huber', penalty='l2', alpha=1e-3,max_iter=2000, tol=1e-4, class_weight='balanced', average=True, random_state=42))),
            #'KNN': ("scaled", SingleClassSafeClassifier(KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=1))),
            #'MLP': ("scaled", SingleClassSafeClassifier(MLPClassifier(hidden_layer_sizes=(32,), activation="relu", solver="adam", alpha=1e-3, max_iter=9999, random_state=42, early_stopping=False))),
        }

    def _get_models_for_ensemble():
        """
        Factory utilisée pour l'agrégat final.
        On active probability=True pour les SVM afin de pouvoir calculer
        la médiane et l'écart-type des probabilités.
        """
        return _get_models()

    # ---------------------------------------------------------
    # 5. Évaluation de toutes les combinaisons via Cross-Validation
    # ---------------------------------------------------------
    data_from_workers = []
    random_feature_dim = getattr(args, "random_feature_dim", None)
    if random_feature_dim is not None:
        n_min, m_cases = random_feature_dim
        assert 1 <= n_min <= len(feature_cols), f"--random-feature-dim: N doit être entre 1 et {len(feature_cols)}."
        assert m_cases >= 1, "--random-feature-dim: M doit être >= 1."
        space = sum(comb(len(feature_cols), r) for r in range(n_min, len(feature_cols) + 1))
        m_cases = min(m_cases, space)
        seen = set()
        combo_to_be_processed = []
        while len(combo_to_be_processed) < m_cases:
            r = random.randint(n_min, len(feature_cols))
            combo = tuple(sorted(random.sample(feature_cols, r)))
            if combo not in seen:
                seen.add(combo)
                combo_to_be_processed.append(list(combo))
        print(f"Random feature dim: {m_cases} cas tirés au hasard (>= {n_min} features, espace={space}).")
    else:
        combo_to_be_processed = []
        for r in range(int(args.limit_feature_dim), len(feature_cols) + 1):
            combo_to_be_processed.extend([list(c) for c in combinations(feature_cols, r)])

    use_cases__shared, master_cmd__shared = Queue(), Value("i", 0)
    out__shared = [Queue(1) for k in range(0, nb_worker)]

    print(f"Lancement des evaluations en CV")
    for k in range(0, nb_worker):
        p = Process(
            target=_worker_processor,
            args=(use_cases__shared, master_cmd__shared, out__shared[k], k,)
        )
        p.start()

    print(f"Evaluation CV de {len(combo_to_be_processed) * len(_get_models())} combinaisons avec {nb_worker} workers...")
    print(f"Starting training now...")
    with master_cmd__shared.get_lock():
        master_cmd__shared.value = 1

    pbar = tqdm(combo_to_be_processed, desc="Submitting training with CV")
    for combo_list in pbar:
        X_train_sub = X_train[combo_list]
        features_str = "|".join(combo_list)
        for model_name, (data_type, model) in _get_models().items():
            if data_type == 'scaled':
                pipe = Pipeline([('scaler', StandardScaler()), ('model', model)])
            else:
                pipe = Pipeline([('model', model)])

            with io.BytesIO() as memoire:
                pickle.dump(
                    (
                        pipe,
                        X_train_sub,
                        y_train,
                        tscv,
                        scoring_spec,
                        features_str,
                        model_name,
                        combo_list,
                        getattr(args,"alpha", 1.0),
                    ),
                    memoire
                )
                bytes_donnees = memoire.getvalue()

            use_cases__shared.put(bytes_donnees)

    for k in range(0, nb_worker):
        data_from_workers.extend(out__shared[k].get())

    results = data_from_workers

    print("Évaluation CV terminée")

    # ---------------------------------------------------------
    # 6. Sélection des meilleurs et pires modèles
    # ---------------------------------------------------------
    df_sorted_results = pd.DataFrame(results).sort_values(by='CV_F1_Score', ascending=False).reset_index(drop=True)

    top_50 = df_sorted_results.head(50).copy()
    bottom_10 = df_sorted_results.tail(10).copy()
    models_to_test = pd.concat([top_50, bottom_10]).reset_index(drop=True)

    print("=" * 90)
    print(f"SÉLECTION : {len(top_50)} meilleurs modèles et {len(bottom_10)} pires modèles pour le test final.")
    print("=" * 90 + "\n")

    # ---------------------------------------------------------
    # 7. Évaluation finale sur le jeu de Test (Hold-out set)
    # ---------------------------------------------------------
    test_results = []
    print("Évaluation des modèles sélectionnés sur le jeu de TEST (données jamais utilisées)\n")

    for idx, row in tqdm(models_to_test.iterrows(), total=len(models_to_test), desc="Test Final"):
        combo_list = row['Features_str'].split("|")
        model_name = row['Model']

        X_train_sub = X_train[combo_list]
        X_test_sub = X_test[combo_list]

        data_type, model = _get_models()[model_name]

        if data_type == 'scaled':
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_train_sub)
            X_te = scaler.transform(X_test_sub)
        else:
            X_tr = X_train_sub
            X_te = X_test_sub

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        test_f1 = _weighted_score(y_test, preds, beta)

        test_results.append({
            'Model': model_name,
            'Num_Features': len(combo_list),
            'Features': combo_list,
            'CV_F1_Score': row['CV_F1_Score'],
            'Test_F1_Score': test_f1
        })

    df_test_results = pd.DataFrame(test_results)

    # ---------------------------------------------------------
    # 8. Affichage des résultats finaux
    # ---------------------------------------------------------
    df_test_top = df_test_results.head(10).sort_values(by='CV_F1_Score', ascending=False)
    df_test_bottom = df_test_results.tail(3).sort_values(by='CV_F1_Score', ascending=True)

    str_info_dataset = f"Classés par {scoring_label} :: Entraînement sur TRAIN+VAL et Évaluation sur TEST"

    print("=" * 90)
    print(f"TOP 10 MODÈLES ({str_info_dataset})")
    print("=" * 90)

    for i, row in df_test_top.iterrows():
        print(
            f"[{row['Model']:<24}] CV: {row['CV_F1_Score']:.8f} | "
            f"TEST: {row['Test_F1_Score']:.8f} | Features: {', '.join(row['Features'])}"
        )

    print("\n" + "=" * 90)
    print(f"BOTTOM 3 MODÈLES ({str_info_dataset})")
    print("=" * 90)

    for i, row in df_test_bottom.iterrows():
        print(
            f"[{row['Model']:<24}] CV: {row['CV_F1_Score']:.8f} | "
            f"TEST: {row['Test_F1_Score']:.8f} | Features: {', '.join(row['Features'])}"
        )

    best_model = df_test_top.iloc[0]

    print("\n" + "=" * 90)
    print(f"🏆 MEILLEUR MODÈLE ABSOLU ({str_info_dataset}) 🏆")
    print("=" * 90)
    print(f"Modèle       : {best_model['Model']}")
    print(f"Nb Features  : {best_model['Num_Features']}")
    print(f"CV {scoring_label}  : {best_model['CV_F1_Score']:.8%}")
    print(f"TEST {scoring_label}: {best_model['Test_F1_Score']:.8%}")
    print(f"Features     : {', '.join(best_model['Features'])}")

    # ---------------------------------------------------------
    # 9. Création du répertoire des modèles
    # ---------------------------------------------------------
    os.makedirs(args.output_dir, exist_ok=True)

    # ---------------------------------------------------------
    # 10. Création du modèle agrégé TOP
    # ---------------------------------------------------------
    top_5   = df_sorted_results.head(5).copy()
    top_10  = df_sorted_results.head(10).copy()
    top_50  = df_sorted_results.head(50).copy()
    top_100 = df_sorted_results.head(100).copy()
    top_250 = df_sorted_results.head(250).copy()
    for name_top, top_n in zip(["top_5", "top_10", "top_50", "top_100", "top_250", ], [top_5, top_10, top_50, top_100, top_250, ]):
        if len(top_n) == 0:
            print(f"[WARN] Aucun modèle disponible pour construire l'agrégat {name_top}.")
            continue

        print("=" * 90)
        print(f"CRÉATION DU MODÈLE AGRÉGÉ {name_top}")
        print("=" * 90)
        agg_test_f1 = 0.
        # -----------------------------------------------------
        # 10.1 Optionnel: évaluation honnête de l'agrégat sur TEST
        #      avec un modèle agrégé entraîné uniquement sur TRAIN.
        #      Cela donne une idée de la performance avant le fit final
        #      sur toutes les données.
        # -----------------------------------------------------
        try:
            eval_top_n_model = TopNEnsembleModel(threshold=0.5)
            eval_top_n_model.fit(
                X=X_train,
                y=y_train,
                top_models_df=top_n,
                model_factory=_get_models_for_ensemble
            )

            agg_test = eval_top_n_model.predict_aggregated(X_test)
            agg_test_preds = agg_test['predicted_class'].to_numpy()
            agg_test_f1 = _weighted_score(y_test, agg_test_preds, beta)

            print(f"[INFO] Agrégat {name_top} (entraîné sur TRAIN seulement) | TEST {scoring_label}: {agg_test_f1:.8f}")
            print(
                f"[INFO] Moyenne médiane proba test: {agg_test['median_probability'].mean():.6f} | "
                f"Moyenne std proba test: {agg_test['std_probability'].mean():.6f}"
            )

            del eval_top_n_model
        except Exception as e:
            print(f"[WARN] Impossible d'évaluer l'agrégat {name_top} sur le test: {e}")

        # -----------------------------------------------------
        # 10.2 Modèle agrégé final entraîné sur TOUTES les données
        # -----------------------------------------------------
        final_top_n_model = TopNEnsembleModel(threshold=0.5, command_line=command_line, args=args, test_f1_score=float(agg_test_f1),
                                              train_test_dates={"train_dates":(train_t1, train_t2), "test_dates":(test_t1, test_t2)})

        try:
            final_top_n_model.fit(
                X=X,
                y=y,
                top_models_df=top_n,
                model_factory=_get_models_for_ensemble
            )
        except ValueError as ee:
            print(ee)
            print("Espérons que les autres modèles fonctionneront")
            continue

        ensemble_filename = os.path.join(
            args.output_dir,
            f'_{name_top}_ensemble_model__{experience_str_desc}__tf1_{agg_test_f1:.8f}.joblib'
        )

        while not final_top_n_model.save(ensemble_filename):
            final_top_n_model.save(ensemble_filename)

        print(f"✅ Modèle agrégé {name_top} sauvegardé: {ensemble_filename}")
        print("Réutilisation:")
        print(f"    model = TopNEnsembleModel.load({ensemble_filename!r})")
        print("    agg = model.predict_aggregated(X_new)")
        print("    # agg[['median_probability', 'std_probability', 'predicted_class']]")
    return None


if __name__ == "__main__":
    freeze_support()
    args = parse_arguments()
    entry(args=args)