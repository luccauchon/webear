import os
import random
import math
import numpy as np

# ─────────────────────────────────────────────────────────────────────────
# 🔒 DETERMINISM SETUP
# ─────────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# Force single-threaded BLAS/OMP to guarantee identical floating-point accumulation
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from version import sys__name, sys__version
except ImportError:
    import sys
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version

import argparse
import itertools
import pickle
from datetime import datetime
import time
from pathlib import Path
import pandas as pd
import warnings

from sklearn.exceptions import ConvergenceWarning, EfficiencyWarning
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    f1_score,
    make_scorer,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from tqdm import tqdm

from utils import (
    get_next_step,
    round_price_for_call_credit_spread,
    round_price_for_put_credit_spread,
)
from constants import WEBEARStyle

import sys
from sklearn.exceptions import InconsistentVersionWarning

# Ignore l'avertissement de version de scikit-learn
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)


# ─────────────────────────────────────────────────────────────────────────
# 🧠 META MODEL
# ─────────────────────────────────────────────────────────────────────────
class MetaModele:
    """
    Meta-modèle contenant N modèles entraînés.

    Le meta-modèle prédit une probabilité agrégée ainsi que l'écart type
    des probabilités produites par les modèles internes.

    Chaque modèle interne est représenté par un dictionnaire contenant au minimum :
        - 'model'
        - 'scaler'
        - 'features'
    """

    def __init__(self, setups, threshold=0.5):
        self.setups = list(setups)
        self.threshold = float(threshold)

    @staticmethod
    def _sigmoid(x):
        x = np.asarray(x, dtype=float)
        x = np.clip(x, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-x))

    @classmethod
    def _positive_probability(cls, model, X_scaled):
        """
        Retourne la probabilité estimée de la classe positive (1).

        Si le modèle possède predict_proba(), on l'utilise.
        Sinon, s'il possède decision_function(), on transforme la distance
        en pseudo-probabilité via une fonction sigmoïde.
        """
        if hasattr(model, "predict_proba"):
            probas = model.predict_proba(X_scaled)
            probas = np.asarray(probas, dtype=float)

            if probas.ndim == 1:
                return float(probas[0])

            classes = list(getattr(model, "classes_", []))

            if classes:
                if 1 in classes:
                    return float(probas[0, classes.index(1)])

                if len(classes) == 1:
                    return float(probas[0, 0]) if classes[0] == 1 else 0.0

            if probas.shape[1] >= 2:
                return float(probas[0, -1])

            return float(probas[0, 0])

        if hasattr(model, "decision_function"):
            d = model.decision_function(X_scaled)
            d = np.asarray(d, dtype=float)

            if d.ndim > 1:
                d = d[:, -1]

            return float(cls._sigmoid(d)[0])

        # Fallback très simple : prédiction dure convertie en probabilité 0/1.
        pred = model.predict(X_scaled)
        pred = np.asarray(pred).ravel()[0]
        return float(pred)

    def predict(self, X_row):
        """
        X_row doit être un DataFrame contenant une seule ligne
        et toutes les features nécessaires aux modèles internes.
        """
        probabilities = []
        details = []

        for idx, setup in enumerate(self.setups):
            features = list(setup.get("features", []))
            missing = [f for f in features if f not in X_row.columns]

            if missing:
                raise ValueError(
                    f"Le modèle interne #{idx} exige des features absentes : {missing}"
                )

            model = setup.get("model")
            scaler = setup.get("scaler")

            if model is None or scaler is None:
                raise ValueError(
                    f"Le modèle interne #{idx} est incomplet : 'model' ou 'scaler' manquant."
                )

            X_sub = X_row[features].copy()
            X_scaled = scaler.transform(X_sub)

            p = self._positive_probability(model, X_scaled)
            p = float(np.clip(p, 0.0, 1.0))

            probabilities.append(p)

            details.append(
                {
                    "model_index": idx,
                    "probability": p,
                    "cv_score": setup.get("cv_score"),
                    "test_score": setup.get("test_score"),
                    "scorer": setup.get("scorer"),
                    "features": features,
                    "train_t1": setup.get("train_t1"),
                    "train_t2": setup.get("train_t2"),
                    "test_t1": setup.get("test_t1"),
                    "test_t2": setup.get("test_t2"),
                }
            )

        if not probabilities:
            return {
                "prediction": 0,
                "probability": np.nan,
                "std": np.nan,
                "vote_std": np.nan,
                "probabilities": [],
                "details": [],
                "n_models": 0,
            }

        probas = np.asarray(probabilities, dtype=float)
        mean_probability = float(np.mean(probas))

        ddof = 1 if probas.size > 1 else 0
        std_probability = float(np.std(probas, ddof=ddof))

        binary_votes = (probas >= self.threshold).astype(float)
        vote_std = float(np.std(binary_votes, ddof=ddof))

        prediction = int(mean_probability >= self.threshold)

        return {
            "prediction": prediction,
            "probability": mean_probability,
            "std": std_probability,
            "vote_std": vote_std,
            "probabilities": probas.tolist(),
            "details": details,
            "n_models": int(probas.size),
            "threshold": self.threshold,
        }


# ─────────────────────────────────────────────────────────────────────────
# 🧰 HELPERS
# ─────────────────────────────────────────────────────────────────────────
def _format_score(value):
    if isinstance(value, (int, float, np.floating)):
        return f"{float(value):.2%}"
    return str(value)


def _count_feature_combinations(n_features, minimum_features):
    n_features = int(n_features)
    minimum_features = int(minimum_features)

    if n_features <= 0:
        return 0

    minimum_features = max(1, min(minimum_features, n_features))

    total = 0
    for r in range(minimum_features, n_features + 1):
        total += math.comb(n_features, r)

    return total


def _score_tuple(setup):
    """
    Clé de tri pour classer les modèles.

    Ordre de priorité :
        1. meilleur CV score
        2. meilleur test score
        3. moins de features
    """
    cv = setup.get("cv_score", -np.inf)
    test = setup.get("test_score", -np.inf)

    try:
        cv = float(cv)
    except Exception:
        cv = -np.inf

    try:
        test = float(test)
    except Exception:
        test = -np.inf

    if not np.isfinite(cv):
        cv = -np.inf

    if not np.isfinite(test):
        test = -np.inf

    n_features = len(setup.get("features", []))

    return cv, test, -n_features


def _is_better(candidate, existing):
    return _score_tuple(candidate) > _score_tuple(existing)


def _setup_signature(setup):
    return _score_tuple(setup), tuple(sorted(setup.get("features", [])))


def _add_to_top_n(top_list, candidate, n):
    """
    Maintient une liste des N meilleurs setups.

    - Évite les doublons sur le même ensemble de features.
    - Trie par CV score, puis test score, puis nombre de features.
    """
    n = max(1, int(n))
    candidate_key = tuple(sorted(candidate.get("features", [])))

    replaced_existing = False

    for i, existing in enumerate(top_list):
        existing_key = tuple(sorted(existing.get("features", [])))

        if existing_key == candidate_key:
            if _is_better(candidate, existing):
                top_list[i] = candidate
                replaced_existing = True
            else:
                return False

            break

    if not replaced_existing:
        if len(top_list) < n:
            top_list.append(candidate)
        else:
            if not top_list:
                top_list.append(candidate)
            else:
                worst = min(top_list, key=_score_tuple)

                if _is_better(candidate, worst):
                    top_list[top_list.index(worst)] = candidate
                else:
                    return False

    top_list.sort(key=_score_tuple, reverse=True)
    return True


_HEAVY_SETUP_KEYS = {
    "X",
    "y",
    "X_train_full__before_scaled",
    "X_train_scaled",
    "y_train_full",
    "X_test_final__before_scaled",
    "X_test_scaled",
}


def _slim_setup(setup, keep_report=True):
    """
    Allège un setup avant sauvegarde.

    On garde uniquement ce qui est nécessaire pour prédire en real-time,
    ainsi que quelques métriques utiles pour l'audit.
    """
    slim = {k: v for k, v in setup.items() if k not in _HEAVY_SETUP_KEYS}

    if "estimator" in slim:
        slim["estimator_name"] = getattr(
            slim["estimator"],
            "__name__",
            str(slim["estimator"]),
        )
        del slim["estimator"]

    if not keep_report:
        for k in ("y_test_final", "y_hat_test_final"):
            slim.pop(k, None)

    return slim


# ─────────────────────────────────────────────────────────────────────────
# ⚙️ ARGUMENTS
# ─────────────────────────────────────────────────────────────────────────
def _parse_arguments():
    """
    Parse command-line arguments for the market/macro prediction script.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate time-series classifiers on combined market & macro data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="""        
        """,
    )

    # ─────────────────────────────────────────────────────────────────────────
    # DATA & TARGET CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    data_grp = parser.add_argument_group("Data & Target Configuration")
    data_grp.add_argument(
        "--dataset",
        "-d",
        type=str,
        default="combined_month_macro.data",
        help="Path to the pickled dataset containing 'market_data' and 'macro_data'.",
    )
    data_grp.add_argument(
        "--n-test",
        "-nt",
        type=int,
        default=24,
        help="Number of final time steps to reserve for out-of-sample testing.",
    )
    data_grp.add_argument(
        "--target-type",
        "-tt",
        type=str,
        default="soft_higher",
        choices=["higher", "soft_higher", "lower", "soft_lower", "in_between"],
        help="Logic used to generate the binary prediction target.",
    )
    data_grp.add_argument(
        "--target-percentage",
        "-tp",
        type=float,
        default=0.01,
        help="Threshold fraction for 'soft' or 'in_between' target types (e.g., 0.01 = 1pct).",
    )
    data_grp.add_argument(
        "--override-target-percentage",
        "-ortp",
        type=float,
        default=None,
        help="In realtime, override the target pourcentage from the model.",
    )
    data_grp.add_argument(
        "--look-ahead",
        "-la",
        type=float,
        default=1.0,
        help="Number of periods to shift forward for target generation. Must be > 0.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # FEATURES & TECHNICAL INDICATORS
    # ─────────────────────────────────────────────────────────────────────────
    feat_grp = parser.add_argument_group("Features & Technical Indicators")
    feat_grp.add_argument(
        "--features",
        "-f",
        nargs="+",
        default=[
            "VIX_Ratio",
            "RSI",
            "Price_to_MA",
            "VIX",
            "MA_Short",
            "MA_Long",
            "Shifted_MA_Short",
            "Shifted_MA_Long",
            "Shifted_Price_to_MA",
            "VIX_Lag1",
            "RSI_Lag1",
            "Fed_Rate_Diff",
            "Unrate_Diff",
            "Inflation_Rate",
            "Spread_10Y2Y",
            "Log_Close",
            "Dist_from_ATH",
            "PCE_Inflation_YoY",
            "WALCL_YoY",
            "DGS10_Level",
            "DGS10_MoM_Chg",
        ],
        help="List of column names to use as model features.",
    )
    feat_grp.add_argument(
        "--vix-lag",
        "-vl",
        type=int,
        default=1,
        help="Lag period applied to the VIX feature.",
    )
    feat_grp.add_argument(
        "--rsi-lag",
        "-rl",
        type=int,
        default=1,
        help="Lag period applied to the RSI feature.",
    )
    feat_grp.add_argument(
        "--rsi-window",
        "-rw",
        type=int,
        default=14,
        help="Rolling window size for RSI calculation.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL & TRAINING CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    model_grp = parser.add_argument_group("Model & Training Configuration")
    model_grp.add_argument(
        "--scaler",
        "-s",
        type=str,
        default="FunctionTransformer",
        choices=["RobustScaler", "StandardScaler", "FunctionTransformer"],
        help="Feature scaling method applied before model training.",
    )
    model_grp.add_argument(
        "--estimator",
        "-e",
        type=str,
        default="RandomForestClassifier",
        choices=["RandomForestClassifier", "LinearSVC", "SVC", "SGDClassifier"],
        help="Machine learning classifier to use for prediction.",
    )
    model_grp.add_argument(
        "--scorer",
        "-sc",
        type=str,
        default="F0.5",
        choices=["F0.25", "F0.5", "F", "F2"],
        help="Metric used for hyperparameter optimization and evaluation.",
    )
    model_grp.add_argument(
        "--training-mode",
        "-tm",
        type=str,
        default="random",
        choices=["exhaustive", "random", "manual"],
        help="Strategy for iterating through feature combinations.",
    )
    model_grp.add_argument(
        "--minimum-features",
        "-mfl",
        type=int,
        default=1,
        help="Minimum number of features selected when --training-mode is 'random'.",
    )
    model_grp.add_argument(
        "--max-random-iterations",
        "-mri",
        type=int,
        default=99999,
        help="Maximum number of feature sets to evaluate when --training-mode is 'random'.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # META MODEL CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    meta_grp = parser.add_argument_group("Meta Model Configuration")
    meta_grp.add_argument(
        "--meta-top-n",
        "-mtn",
        type=int,
        default=5,
        help="Number of best models to keep inside the meta model.",
    )
    meta_grp.add_argument(
        "--meta-threshold",
        "-mth",
        type=float,
        default=0.5,
        help="Decision threshold applied on the meta probability.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # EXECUTION & OUTPUT
    # ─────────────────────────────────────────────────────────────────────────
    exec_grp = parser.add_argument_group("Execution & Output")
    exec_grp.add_argument(
        "--time-limit",
        "-tl",
        type=float,
        default=None,
        help="Maximum time in seconds for the search process. None = no limit.",
    )
    exec_grp.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default="./output_models_meta",
        help="Directory to save the best model and training metadata.",
    )
    exec_grp.add_argument(
        "--verbose",
        action="store_false",
        dest="verbose",
        default=True,
        help="Disable detailed console output and progress reports.",
    )
    exec_grp.add_argument(
        "--real-time",
        action="store_true",
        default=False,
        help="Run in real-time prediction mode: loads data, builds features, and predicts the next month using the latest saved model.",
    )
    exec_grp.add_argument(
        "--realtime",
        action="store_true",
        default=False,
        help="Run in real-time prediction mode: loads data, builds features, and predicts the next month using the latest saved model.",
    )
    exec_grp.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="(Optional for --real-time) Path to a specific pickled model. Defaults to the latest model in --output-dir.",
    )
    exec_grp.add_argument(
        "--clip",
        action="store_true",
        help="Exclude incomplete current bar in real-time",
    )
    exec_grp.add_argument(
        "--clip-n",
        type=int,
        default=0,
        help="Do a .iloc[:-n] on the loaded dataset. A value of greater than 0 enable it.",
    )
    exec_grp.add_argument(
        "--nb-worker",
        type=int,
        default=8,
        required=False,
        help="Number of parallel worker processes.",
    )

    args = parser.parse_args()
    args = _adjust_args_params(args=args)
    return args


def _adjust_args_params(args):
    # Map string choices to actual Python classes for downstream use
    scaler_map = {
        "RobustScaler": RobustScaler,
        "StandardScaler": StandardScaler,
        "FunctionTransformer": FunctionTransformer,
    }
    estimator_map = {
        "RandomForestClassifier": RandomForestClassifier,
        "LinearSVC": svm.LinearSVC,
        "SVC": svm.SVC,
        "SGDClassifier": SGDClassifier,
    }
    args.my_scaler = scaler_map[args.scaler]
    args.the_estimator = estimator_map[args.estimator]

    args.meta_top_n = max(1, int(args.meta_top_n))
    args.meta_threshold = float(np.clip(args.meta_threshold, 0.0, 1.0))

    if not np.isfinite(args.meta_threshold):
        args.meta_threshold = 0.5

    args.minimum_features = max(1, min(int(args.minimum_features), len(args.features)))
    return args


# ─────────────────────────────────────────────────────────────────────────
# 🧪 FEATURES & TARGET
# ─────────────────────────────────────────────────────────────────────────
def build_features_and_target(
    _df_market,
    _df_macro,
    _rsi_window,
    _vix_lag,
    _rsi_lag,
    _look_head_for_prediction,
    _percentage_of_type_target,
    _type_of_target,
    _verbose,
    create_target=True,
):
    # 1. Création de Features Macro (Lags et Variations)
    _df_macro["Spread_10Y2Y"] = _df_macro["T10Y2Y"].shift(1)
    _df_macro["Spread_10Y3M"] = _df_macro["T10Y3M"].shift(1)
    _df_macro["Fed_Rate_Diff"] = _df_macro["FEDFUNDS"].diff().shift(1)
    _df_macro["Unrate_Diff"] = _df_macro["UNRATE"].diff().shift(1)
    _df_macro["Inflation_Rate"] = _df_macro["CPIAUCSL"].pct_change(12, fill_method=None).shift(1)

    # PCEPI: YoY PCE Inflation (Fed's preferred inflation gauge)
    _df_macro["PCE_Inflation_YoY"] = _df_macro["PCEPI"].pct_change(12).shift(1)

    # WALCL: Fed Balance Sheet YoY Growth (Liquidity / QE-QT proxy)
    _df_macro["WALCL_YoY"] = _df_macro["WALCL"].pct_change(12).shift(1)

    # DGS10: 10Y Treasury Yield (Level & Monthly Change)
    _df_macro["DGS10_Level"] = _df_macro["DGS10"].shift(1)
    _df_macro["DGS10_MoM_Chg"] = _df_macro["DGS10"].diff().shift(1)

    # 2. Fusion avec les données S&P 500
    macro_features = [
        "Fed_Rate_Diff",
        "Unrate_Diff",
        "Inflation_Rate",
        "Spread_10Y2Y",
        "Spread_10Y3M",
        "PCE_Inflation_YoY",
        "WALCL_YoY",
        "DGS10_Level",
        "DGS10_MoM_Chg",
    ]
    _df_fusionned = _df_market.join(_df_macro[macro_features]).dropna().copy()

    # 3. Ajout de nouvelles Features
    _df_fusionned["VIX_Ratio"] = _df_fusionned["VIX"] / _df_fusionned["VIX"].rolling(12).mean()

    delta = _df_fusionned["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=_rsi_window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=_rsi_window).mean()
    rs = gain / loss
    _df_fusionned["RSI"] = 100 - (100 / (1 + rs))

    _df_fusionned["MA_Short"] = _df_fusionned["Close"].rolling(window=3).mean()
    _df_fusionned["MA_Long"] = _df_fusionned["Close"].rolling(window=12).mean()
    _df_fusionned["Price_to_MA"] = _df_fusionned["Close"] / _df_fusionned["MA_Long"]

    _df_fusionned["Shifted_MA_Short"] = _df_fusionned["MA_Short"].diff()
    _df_fusionned["Shifted_MA_Long"] = _df_fusionned["MA_Long"].pct_change()
    _df_fusionned["Shifted_Price_to_MA"] = _df_fusionned["Price_to_MA"].diff()

    _df_fusionned["VIX_Lag1"] = _df_fusionned["VIX"].shift(_vix_lag)
    _df_fusionned["RSI_Lag1"] = _df_fusionned["RSI"].shift(_rsi_lag)

    _df_fusionned["Log_Close"] = np.log(_df_fusionned["Close"])
    _df_fusionned["Dist_from_ATH"] = (_df_fusionned["Close"] / _df_fusionned["Close"].cummax()) - 1

    if _verbose:
        print(
            f"Dates in DF (before target):  {_df_fusionned.dropna().index[0].strftime('%Y-%m-%d')} :: "
            f"{_df_fusionned.dropna().index[-1].strftime('%Y-%m-%d')}"
        )

    # --- Cible (Target) ---
    if create_target:
        _look_head_for_prediction = int(_look_head_for_prediction)
        assert _look_head_for_prediction > 0
        assert 0 <= _percentage_of_type_target < 1

        # 1. On récupère le prix futur (M + N) pour toutes les comparaisons
        future_close = _df_fusionned["Close"].shift(-_look_head_for_prediction)

        # 2. Calcul des Targets selon le type
        if _type_of_target == "higher":
            _df_fusionned["Target"] = (future_close > _df_fusionned["Close"]).astype(int)
        elif _type_of_target == "lower":
            _df_fusionned["Target"] = (future_close < _df_fusionned["Close"]).astype(int)
        elif _type_of_target == "soft_higher":
            _df_fusionned["Return"] = (future_close / _df_fusionned["Close"]) - 1
            _df_fusionned["Target"] = (_df_fusionned["Return"] > _percentage_of_type_target).astype(int)
        elif _type_of_target == "soft_lower":
            _df_fusionned["Return"] = (future_close / _df_fusionned["Close"]) - 1
            _df_fusionned["Target"] = (_df_fusionned["Return"] < -_percentage_of_type_target).astype(int)
        elif _type_of_target == "in_between":
            lower_bound = _df_fusionned["Close"] * (1 - _percentage_of_type_target)
            upper_bound = _df_fusionned["Close"] * (1 + _percentage_of_type_target)
            _df_fusionned["Target"] = (
                (future_close >= lower_bound) & (future_close <= upper_bound)
            ).astype(int)
        else:
            raise ValueError(f"Type de target inconnu : {_type_of_target}")

        # 3. Nettoyage
        # 🔧 Pandas boolean comparisons with NaN evaluate to False -> 0 after astype(int).
        # We explicitly restore NaNs where future_close is missing so dropna() works as expected.
        _df_fusionned.loc[future_close.isna(), "Target"] = np.nan

        # Drop only rows with invalid targets (like the current row)
        _df_fusionned = _df_fusionned.dropna(subset=["Target"])

        # Drop also the first rows where there might be some missing features.
        _df_fusionned = _df_fusionned.dropna()
    else:
        # Real-time mode: only drop rows with missing features
        _df_fusionned = _df_fusionned.dropna()

    if _verbose:
        print(
            f"Dates in DF (features only):  {_df_fusionned.index[0].strftime('%Y-%m-%d')} :: "
            f"{_df_fusionned.index[-1].strftime('%Y-%m-%d')}"
        )

    return _df_fusionned.copy()


# ─────────────────────────────────────────────────────────────────────────
# 💾 SAVE META MODEL
# ─────────────────────────────────────────────────────────────────────────
def _save_best_model(best_setup, args, output_dir, command_line, top_setups=None, verbose=True):
    """
    Saves the meta model containing the N best setups.
    """
    os.makedirs(output_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    est_name = getattr(args.the_estimator, "__name__", "Model")
    target_name = args.target_type

    filename = f"best_model_{est_name}_{target_name}_{timestamp}.pkl"
    filepath = os.path.join(output_dir, filename)

    requested_top_n = max(1, int(getattr(args, "meta_top_n", 1)))
    meta_threshold = float(getattr(args, "meta_threshold", 0.5))

    source_setups = top_setups if top_setups else []

    if not source_setups and best_setup and best_setup.get("cv"):
        source_setups = [best_setup["cv"]]

    source_setups = source_setups[:requested_top_n]

    if not source_setups:
        raise ValueError("No model available to save.")

    meta_models = []
    for idx, setup in enumerate(source_setups):
        meta_models.append(_slim_setup(setup, keep_report=(idx == 0)))

    save_data = {
        "type": "meta_model_v1",
        "meta_version": 1,
        "best_setup": {"cv": meta_models[0]},
        "meta_models": meta_models,
        "meta_top_n": len(meta_models),
        "saved_at": datetime.now().isoformat(),
        "params": {
            "rsi_window": args.rsi_window,
            "vix_lag": args.vix_lag,
            "rsi_lag": args.rsi_lag,
            "look_ahead": args.look_ahead,
            "target_percentage": args.target_percentage,
            "target_type": args.target_type,
            "dataset_filename": args.dataset,
            "meta_top_n": len(meta_models),
            "meta_requested": requested_top_n,
            "meta_threshold": meta_threshold,
            "scorer": args.scorer,
            "estimator": est_name,
            "scaler": args.scaler,
        },
        "command_line": command_line,
    }

    with open(filepath, "wb") as f:
        pickle.dump(save_data, f)

    if verbose:
        print(f"\n💾 Meta model successfully saved to: {filepath}")
        print(f"   Meta model contains {len(meta_models)} model(s).")

    return filepath


# ─────────────────────────────────────────────────────────────────────────
# 🚀 MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────
def entry_point(args):
    command_line = "python " + " ".join(sys.argv)
    final_dataset_filename = args.dataset
    verbose = args.verbose

    is_realtime = getattr(args, "real_time", False) or getattr(args, "realtime", False)

    # ─────────────────────────────────────────────────────────────────────────
    # 🔄 LOAD SAVED PARAMETERS FIRST IF IN REAL-TIME MODE
    # ─────────────────────────────────────────────────────────────────────────
    if is_realtime:
        model_path = args.model_path
        assert model_path is not None

        if verbose:
            print(f"📦 Loading model and training parameters from: {model_path}")

        with open(model_path, "rb") as f:
            saved_data = pickle.load(f)

        command_line = saved_data.get("command_line", command_line)

        if verbose:
            print(f"Command line used: {command_line}")

        # Override CLI args with saved training parameters
        saved_params = saved_data.get("params", {})

        assert "rsi_window" in saved_params
        rsi_window = saved_params.get("rsi_window")

        assert "vix_lag" in saved_params
        vix_lag = saved_params.get("vix_lag")

        assert "rsi_lag" in saved_params
        rsi_lag = saved_params.get("rsi_lag")

        assert "look_ahead" in saved_params
        look_head_for_prediction = saved_params.get("look_ahead")

        assert "target_percentage" in saved_params
        percentage_of_type_target = saved_params.get("target_percentage")

        assert "target_type" in saved_params
        type_of_target = saved_params.get("target_type")

        meta_threshold = float(saved_params.get("meta_threshold", getattr(args, "meta_threshold", 0.5)))
        meta_top_n_saved = int(saved_params.get("meta_top_n", getattr(args, "meta_top_n", 1)))

        original_dataset_filename = saved_params.get("dataset_filename")
        _is_same_file_str = (
            f"(overriding {original_dataset_filename})"
            if final_dataset_filename != original_dataset_filename
            else ""
        )

        if verbose:
            print(f"📦 Loading dataset from : {final_dataset_filename}  {_is_same_file_str}")
            print("✅ Using saved training parameters for real-time feature engineering.")
    else:
        if isinstance(args.scaler, str):
            args = _adjust_args_params(args=args)
        n_test = args.n_test
        type_of_target = args.target_type
        percentage_of_type_target = args.target_percentage
        look_head_for_prediction = int(args.look_ahead)
        my_scaler = args.my_scaler
        features = args.features
        vix_lag = args.vix_lag
        rsi_lag = args.rsi_lag
        rsi_window = args.rsi_window
        the_estimator = args.the_estimator
        the_scorer = args.scorer
        training_mode = args.training_mode
        max_random_iterations = args.max_random_iterations
        minimum_features = args.minimum_features
        time_limit = args.time_limit
        output_dir = args.output_dir
        meta_top_n = args.meta_top_n
        meta_threshold = args.meta_threshold
        saved_data = None

    if verbose:
        print(f"🔄 Loading data from <<{final_dataset_filename}>>")

    np.set_printoptions(linewidth=np.inf)

    with open(final_dataset_filename, "rb") as f:
        loaded_data = pickle.load(f)

    df_market = loaded_data["market_data"]
    df_macro = loaded_data["macro_data"]

    # Build features & target (uses overridden params if real-time, else CLI args)
    df = build_features_and_target(
        _df_market=df_market,
        _df_macro=df_macro,
        _rsi_window=rsi_window,
        _vix_lag=vix_lag,
        _rsi_lag=rsi_lag,
        _look_head_for_prediction=look_head_for_prediction,
        _percentage_of_type_target=percentage_of_type_target,
        _type_of_target=type_of_target,
        _verbose=verbose,
        create_target=not is_realtime,
    )

    assert 0 == df.isna().any(axis=1).sum()

    # ─────────────────────────────────────────────────────────────────────────
    # 🚀 REAL-TIME PREDICTION MODE
    # ─────────────────────────────────────────────────────────────────────────
    if is_realtime:
        if df.empty:
            print("❌ No valid data points available after feature engineering.")
            return

        if getattr(args, "clip", False):
            df = df.iloc[:-1].copy()
        elif getattr(args, "clip_n", 0):
            df = df.iloc[: -int(args.clip_n)].copy()

        if df.empty:
            print("❌ No valid data points available after clipping.")
            return

        last_date = df.index[-1].strftime("%Y-%m-%d")
        last_value = df.iloc[-1]["Close"]

        best_setup = saved_data.get("best_setup", {})

        meta_models = saved_data.get("meta_models", [])
        meta_models = meta_models[:meta_top_n_saved]

        if not meta_models:
            # Legacy compatibility: old files may contain only one best model.
            setup_to_use = best_setup.get("cv", best_setup.get("test", best_setup.get("train")))
            assert setup_to_use is not None, "No valid model setup found in saved file."
            meta_models = [setup_to_use]
        else:
            setup_to_use = meta_models[0]

        _target_type_used = saved_data["params"]["target_type"]
        _target_pourcentage_used = saved_data["params"]["target_percentage"]

        if getattr(args, "override_target_percentage", None) is not None:
            _target_pourcentage_used = getattr(args, "override_target_percentage")

        _look_ahead_used = int(saved_data["params"]["look_ahead"])
        assert look_head_for_prediction == _look_ahead_used

        _dataset_filename_used = final_dataset_filename

        feat_cols = setup_to_use.get("features", [])

        if verbose:
            print(
                f"Beta    Priorite    Philosophie\n"
                f"0.25    Precision   'Je ne veux pas me tromper quand j\'investis.'\n"
                f"0.5     Precision   'Je ne veux pas me tromper quand j\'investis.'\n"
                f"1.0     Equilibre   'Je veux un bon melange de fiabilite et d\'opportunites.'\n"
                f"2.0     Rappel      'Je ne veux surtout pas rater une hausse du marche.'"
            )

        _tmp_ttu_1 = (
            f"{WEBEARStyle.BOLD}higher{WEBEARStyle.END}"
            if _target_type_used == "higher"
            else "higher"
        )
        _tmp_ttu_2 = (
            f"{WEBEARStyle.BOLD}lower{WEBEARStyle.END}"
            if _target_type_used == "lower"
            else "lower"
        )
        _tmp_ttu_3 = (
            f"{WEBEARStyle.BOLD}soft_higher{WEBEARStyle.END}"
            if _target_type_used == "soft_higher"
            else "soft_higher"
        )
        _tmp_ttu_4 = (
            f"{WEBEARStyle.BOLD}soft_lower{WEBEARStyle.END}"
            if _target_type_used == "soft_lower"
            else "soft_lower"
        )
        _tmp_ttu_5 = (
            f"{WEBEARStyle.BOLD}in_between{WEBEARStyle.END}"
            if _target_type_used == "in_between"
            else "in_between"
        )

        if verbose:
            print(
                f"🔹 {_tmp_ttu_1}\n"
                f"Logic: 1 if future_price > current_price, else 0\n"
                f"Meaning: Predicts any upward movement, no matter how small.\n"
                f"Use case: Pure directional bias. Highly sensitive to market noise.\n"
                f"\n"
                f"🔹 {_tmp_ttu_2}\n"
                f"Logic: 1 if future_price < current_price, else 0\n"
                f"Meaning: Predicts any downward movement.\n"
                f"Use case: Short/bearish directional bias.\n"
                f"\n"
                f"🔹 {_tmp_ttu_3} ⭐ (Recommended for trading)\n"
                f"Logic: 1 if (future_price / current_price) - 1 > threshold, else 0\n"
                f"Meaning: Predicts an upward move greater than your threshold (e.g., > +1%). Moves between 0% and +1% are labeled 0.\n"
                f"Use case: Filters out noise and transaction costs. Only signals when there's meaningful upside potential.\n"
                f"\n"
                f"🔹 {_tmp_ttu_4}\n"
                f"Logic: 1 if (future_price / current_price) - 1 < -threshold, else 0\n"
                f"Meaning: Predicts a downward move greater than your threshold (e.g., < -1%).\n"
                f"Use case: Filters out minor dips. Only signals meaningful downside risk.\n"
                f"\n"
                f"🔹 {_tmp_ttu_5}\n"
                f"Logic: 1 if current_price * (1 - threshold) ≤ future_price ≤ current_price * (1 + threshold), else 0\n"
                f"Meaning: Predicts the market will stay sideways/consolidate within ± your threshold.\n"
                f"Use case: Useful for range-bound strategies, volatility selling, or avoiding false breakout signals.\n"
                f"\n"
            )

        clip_msg = ""
        if getattr(args, "clip", False):
            clip_msg = "(clipping activated)"
        elif int(getattr(args, "clip_n", 0)) > 0:
            clip_msg = f"(clipping activated,{int(getattr(args, 'clip_n', 0))})"

        if verbose:
            print(f"📅 Using last datapoint: {last_date} @ {last_value:.0f} {clip_msg}")

        # Prepare last row for meta model
        X_last = df.iloc[[-1]]

        meta_model = MetaModele(meta_models, threshold=meta_threshold)
        meta_result = meta_model.predict(X_last)

        _realtime_prediction = int(meta_result["prediction"])
        proba = float(meta_result["probability"])
        proba_std = float(meta_result["std"])
        vote_std = float(meta_result["vote_std"])

        dataset_id = "day" if "_day_" in final_dataset_filename else None
        dataset_id = "month" if "_month_" in final_dataset_filename else dataset_id
        dataset_id = (
            "week"
            if "_week_" in final_dataset_filename or "_week" in final_dataset_filename
            else dataset_id
        )
        assert dataset_id is not None, f"{dataset_id=}   {final_dataset_filename=}"

        ff_date = get_next_step(
            the_date=last_date,
            dataset_id=dataset_id,
            nn=int(_look_ahead_used),
        )

        assert 0 < int(_look_ahead_used)

        _now_timestamp = datetime.now().strftime("%Y-%m-%d")

        if verbose:
            print("\n" + "═" * 50)
            print(f"🚀 REAL-TIME PREDICTION FOR +{int(_look_ahead_used)} BAR{'' if 1 == int(_look_ahead_used) else 'S'}")
            print(f"📅 Date/Value used : {last_date} @ {last_value:.0f}")
            print(f"📅 Today's date    : {_now_timestamp}")
            print(
                f"🧠 Meta model      : {meta_result['n_models']} model(s) | threshold={meta_threshold:.2f}"
            )
            print(
                f"🧠 Meta probability: {proba:.2%} ± {proba_std:.2%} | vote dispersion={vote_std:.2%}"
            )

        if _target_type_used in ["lower", "soft_lower"]:
            if verbose:
                print(
                    f"📊 Prediction      : {'DOWN' if _realtime_prediction == 1 else '!DOWN'} "
                    f"@ {proba:.2%} ± {proba_std:.2%} : on {ff_date}, price "
                    f"{'<' if _realtime_prediction == 1 else '>'} "
                    f"{last_value * (1 - _target_pourcentage_used):.0f}"
                )

        if _target_type_used in ["higher", "soft_higher"]:
            strike_price = (
                round_price_for_put_credit_spread(last_value * (1 - _target_pourcentage_used))
                if _realtime_prediction == 1
                else round_price_for_call_credit_spread(last_value * (1 + _target_pourcentage_used))
            )

            if verbose:
                print(
                    f"📊 Prediction      : {'UP' if _realtime_prediction == 1 else 'DOWN'} "
                    f"@ {proba:.2%} ± {proba_std:.2%} : on {ff_date}, price "
                    f"{'>' if _realtime_prediction == 1 else '<'} {strike_price:.0f}"
                )

        if _target_type_used in ["in_between"]:
            _str_left_tmp = (
                f"{round_price_for_put_credit_spread(last_value * (1 - _target_pourcentage_used)):.0f}"
                if _realtime_prediction == 1
                else "?"
            )
            _str_right_tmp = (
                f"{round_price_for_call_credit_spread(last_value * (1 + _target_pourcentage_used)):.0f}"
                if _realtime_prediction == 1
                else "?"
            )

            if verbose:
                print(
                    f"📊 Prediction      : {'RANGE' if _realtime_prediction == 1 else '!RANGE'} "
                    f"@ {proba:.2%} ± {proba_std:.2%} : on {ff_date}, "
                    f"{_str_left_tmp} < price < {_str_right_tmp}"
                )

        if verbose:
            print(
                f"📈 Parameters      : {_target_type_used} @{_target_pourcentage_used:.4%}  "
                f"LA:{_look_ahead_used}  Dataset:{_dataset_filename_used}"
            )
            print("═" * 50)
            print(f"🔑 Top model features: {feat_cols}")
            print(f"   Scorer: {setup_to_use.get('scorer')}")

        cv_score_str = _format_score(setup_to_use.get("cv_score"))
        test_score_str = _format_score(setup_to_use.get("test_score"))

        if verbose:
            print(f"   CV/Test scores: {cv_score_str}/{test_score_str}")
            print(f"   Train : {setup_to_use.get('train_t1')}::{setup_to_use.get('train_t2')}")
            print(f"   Target: {_target_type_used} @{_target_pourcentage_used:.4%}")

        if "y_test_final" in setup_to_use and "y_hat_test_final" in setup_to_use:
            if verbose:
                print(
                    f"   Out of sample (Test) performance ({setup_to_use.get('test_t1')}::{setup_to_use.get('test_t2')}): \n"
                    f"    y    : {setup_to_use['y_test_final'].values}\n"
                    f"    y_hat: {setup_to_use['y_hat_test_final']}"
                )
                print("Test Confusion Matrix:")
                print(confusion_matrix(setup_to_use["y_test_final"], setup_to_use["y_hat_test_final"]))
        else:
            if verbose:
                print("   Historical test predictions are not stored in this meta model file.")

        if verbose:
            print("═" * 50)
            print("🧠 Meta model details:")
            for detail in meta_result["details"]:
                cv_str = _format_score(detail.get("cv_score"))
                test_str = _format_score(detail.get("test_score"))
                print(
                    f"   ↳ model {detail['model_index']}: proba={detail['probability']:.2%} | "
                    f"CV={cv_str} | test={test_str} | features={detail['features']}"
                )
            print("═" * 50)

        return {
            "realtime_prediction": _realtime_prediction,
            "last_date": last_date,
            "last_value": last_value,
            "now": _now_timestamp,
            "target_type": _target_type_used,
            "target_pourcentage_used": _target_pourcentage_used,
            "look_ahead": _look_ahead_used,
            "dataset_id": dataset_id,
            "clip_n": getattr(args, "clip_n", 0),
            "meta_probability": proba,
            "meta_std": proba_std,
            "meta_vote_std": vote_std,
            "meta_threshold": meta_threshold,
            "meta_n_models": meta_result["n_models"],
            "model_probabilities": meta_result["probabilities"],
            "model_details": meta_result["details"],
        }

    # ─────────────────────────────────────────────────────────────────────────
    # 📚 STANDARD TRAINING LOOP
    # ─────────────────────────────────────────────────────────────────────────
    if len(features) == 0:
        print("❌ No features provided. Nothing to train.")
        return

    valid_combinations = _count_feature_combinations(len(features), minimum_features)

    if verbose:
        print(f"Nombre de features disponibles : {len(features)}")
        if training_mode == "random":
            print(f"Nombre de features minimums : {minimum_features}")
        print(
            f"Total des combinaisons de features valides : {valid_combinations:,}\n"
            f"Features: {features}"
        )
        print(
            f"N test: {n_test}   Target: {type_of_target} , {percentage_of_type_target}   "
            f"Look Ahead: {look_head_for_prediction}   Scaler: {my_scaler.__name__}   "
            f"Estimator: {the_estimator.__name__}   Scorer: {the_scorer}   Training: {training_mode}"
        )
        print(f"🧠 Meta model: top {meta_top_n} models | decision threshold={meta_threshold:.4f}")

    if time_limit and verbose:
        print(f"⏱️ Time limit set to: {time_limit} seconds")

    def _get_feature_combinations(_features, _mode, _minimum_features, _max_random_iterations):
        if _mode == "exhaustive":
            min_r = max(1, _minimum_features)
            for r in range(min_r, len(_features) + 1):
                for combo in itertools.combinations(_features, r):
                    yield list(combo)

        elif _mode == "random":
            history = set()
            max_possible = _count_feature_combinations(len(_features), _minimum_features)
            min_feat = max(1, min(_minimum_features, len(_features)))

            if max_possible == 0:
                return

            for _ in range(_max_random_iterations):
                if len(history) >= max_possible:
                    break

                k = random.randint(min_feat, len(_features))
                combo = tuple(sorted(random.sample(_features, k)))

                attempts = 0
                while combo in history:
                    if len(history) >= max_possible or attempts > 10000:
                        break

                    k = random.randint(min_feat, len(_features))
                    combo = tuple(sorted(random.sample(_features, k)))
                    attempts += 1

                if combo in history:
                    if len(history) >= max_possible:
                        break
                    continue

                history.add(combo)
                yield list(combo)

        elif _mode == "manual":
            provided_features = [
                [
                    "Dist_from_ATH",
                    "Fed_Rate_Diff",
                    "Inflation_Rate",
                    "Log_Close",
                    "MA_Long",
                    "MA_Short",
                    "Price_to_MA",
                    "RSI_Lag1",
                    "Shifted_MA_Short",
                    "Spread_10Y2Y",
                    "Unrate_Diff",
                    "VIX",
                    "VIX_Lag1",
                ],
                [
                    "Fed_Rate_Diff",
                    "Inflation_Rate",
                    "MA_Long",
                    "MA_Short",
                    "RSI_Lag1",
                    "VIX_Lag1",
                    "VIX_Ratio",
                ],
                [
                    "DGS10_Level",
                    "DGS10_MoM_Chg",
                    "Fed_Rate_Diff",
                    "Inflation_Rate",
                    "Price_to_MA",
                    "Shifted_MA_Long",
                    "Shifted_Price_to_MA",
                    "Spread_10Y2Y",
                    "VIX",
                    "VIX_Lag1",
                    "VIX_Ratio",
                    "WALCL_YoY",
                ],
            ]

            for a_features_set in provided_features:
                yield a_features_set

        else:
            raise ValueError(f"Unknown training mode: {_mode}")

    feature_iterator = _get_feature_combinations(
        _features=features,
        _mode=training_mode,
        _minimum_features=minimum_features,
        _max_random_iterations=max_random_iterations,
    )

    if training_mode == "exhaustive":
        total_to_process = valid_combinations
    elif training_mode == "random":
        total_to_process = min(max_random_iterations, valid_combinations)
    else:
        total_to_process = 3

    top_setups = []
    displayed_output_once = False
    start_time = time.time()

    for selected_features in tqdm(feature_iterator, total=total_to_process, disable=not verbose):
        # ─────────────────────────────────────────────────────────────────────
        # ⏱️ Time limit check
        # ─────────────────────────────────────────────────────────────────────
        if time_limit and (time.time() - start_time) >= time_limit:
            if verbose:
                print(
                    f"\n⏱️ Time limit of {time_limit} seconds reached. "
                    f"Stopping search gracefully..."
                )
            break

        assert len(selected_features) == len(list(set(selected_features)))

        X = df[selected_features].copy()
        y = df["Target"].copy()

        assert n_test > 0
        assert n_test < len(X)

        X_train_full = X.iloc[:-n_test].copy()
        y_train_full = y.iloc[:-n_test].copy()

        X_test_final = X.iloc[-n_test:].copy()
        y_test_final = y.iloc[-n_test:].copy()

        train_size, test_size = len(X_train_full), len(X_test_final)

        if not displayed_output_once and verbose:
            print(f"\n[STATIC] {train_size=}  {test_size=}")
            print(
                f"[TRAIN]  {X_train_full.index[0].strftime('%Y-%m-%d')} :: "
                f"{X_train_full.index[-1].strftime('%Y-%m-%d')}"
            )
            print(
                f"[TEST]   {X_test_final.index[0].strftime('%Y-%m-%d')} :: "
                f"{X_test_final.index[-1].strftime('%Y-%m-%d')}"
            )

        scaler = my_scaler()
        X_train_scaled = scaler.fit_transform(X_train_full)
        X_test_scaled = scaler.transform(X_test_final)

        if the_estimator == svm.SVC:
            param_dist = {
                "C": [0.1, 1, 10, 100],
                "gamma": ["scale", "auto", 0.001, 0.01, 0.1],
                "kernel": ["rbf", "poly", "sigmoid"],
                "probability": [True],
            }
        elif the_estimator == svm.LinearSVC:
            param_dist = {
                "C": [0.001, 0.01, 0.1, 1, 5, 10, 50, 100, 500, 1000],
                "penalty": ["l2"],
                "loss": ["hinge", "squared_hinge"],
                "tol": [1e-4, 1e-3, 1e-2],
                "max_iter": [2000, 4000],
            }
        elif the_estimator == RandomForestClassifier:
            param_dist = {
                "n_estimators": [200, 500],
                "max_depth": [1, 3, 5, 8, 10, None],
                "min_samples_split": [2, 10, 20, 50],
                "min_samples_leaf": [1, 5, 10, 20],
                "max_features": ["sqrt", "log2", None],
                "bootstrap": [True],
            }
        elif the_estimator == SGDClassifier:
            param_dist = {
                "loss": ["hinge", "log_loss", "modified_huber", "squared_hinge"],
                "penalty": ["l2", "l1", "elasticnet"],
                "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 0.1],
                "learning_rate": ["constant", "optimal", "invscaling", "adaptive"],
                "eta0": [1e-4, 1e-3, 1e-2, 0.1],
                "max_iter": [8000, 16000],
                "tol": [1e-3, 1e-2],
                "class_weight": [None, "balanced"],
            }
        else:
            assert False, f"{the_estimator}"

        tscv = TimeSeriesSplit(n_splits=5)

        scoring_sl1, scoring_sl2 = None, None

        if the_scorer == "F0.25":
            scoring_sl1, scoring_sl2 = make_scorer(fbeta_score, beta=0.25, zero_division=0), fbeta_score
        elif the_scorer == "F0.5":
            scoring_sl1, scoring_sl2 = make_scorer(fbeta_score, beta=0.5, zero_division=0), fbeta_score
        elif the_scorer == "F2":
            scoring_sl1, scoring_sl2 = make_scorer(fbeta_score, beta=2, zero_division=0), fbeta_score
        elif the_scorer == "F":
            scoring_sl1, scoring_sl2 = make_scorer(f1_score, zero_division=0), f1_score

        assert scoring_sl1 is not None and scoring_sl2 is not None

        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        random_search = RandomizedSearchCV(
            estimator=the_estimator(random_state=1),
            param_distributions=param_dist,
            scoring=scoring_sl1,
            n_iter=100,
            cv=tscv,
            n_jobs=args.nb_worker,
            random_state=SEED,
            verbose=0,
            refit=True,
        )

        random_search.fit(X_train_scaled, y_train_full)

        cv_score = random_search.best_score_
        best_model = random_search.best_estimator_

        if not np.isfinite(cv_score):
            continue

        test_preds = best_model.predict(X_test_scaled)

        test_score = -99.0

        if the_scorer == "F0.25":
            test_score = scoring_sl2(y_test_final, test_preds, beta=0.25, zero_division=0)
        elif the_scorer == "F0.5":
            test_score = scoring_sl2(y_test_final, test_preds, beta=0.5, zero_division=0)
        elif the_scorer == "F2":
            test_score = scoring_sl2(y_test_final, test_preds, beta=2, zero_division=0)
        elif the_scorer == "F":
            test_score = scoring_sl2(y_test_final, test_preds, zero_division=0)

        assert test_score != -99.0

        candidate_snapshot = {
            "cv_score": cv_score,
            "test_score": test_score,
            "model": best_model,
            "estimator": the_estimator,
            "type_of_target": type_of_target,
            "features": selected_features,
            "scaler": scaler,
            "scorer": the_scorer,
            "X_train_full__before_scaled": X_train_full,
            "X_train_scaled": X_train_scaled,
            "y_train_full": y_train_full,
            "X_test_final__before_scaled": X_test_final,
            "X_test_scaled": X_test_scaled,
            "y_test_final": y_test_final,
            "y_hat_test_final": test_preds,
            "X": X,
            "y": y,
            "n_test": n_test,
            "train_t1": X_train_full.index[0].strftime("%Y-%m-%d"),
            "train_t2": X_train_full.index[-1].strftime("%Y-%m-%d"),
            "test_t1": X_test_final.index[0].strftime("%Y-%m-%d"),
            "test_t2": X_test_final.index[-1].strftime("%Y-%m-%d"),
        }

        old_best_signature = _setup_signature(top_setups[0]) if top_setups else None

        _add_to_top_n(top_setups, candidate_snapshot, meta_top_n)

        new_best_signature = _setup_signature(top_setups[0]) if top_setups else None
        do_display = new_best_signature != old_best_signature

        if verbose and (not displayed_output_once or do_display):
            if top_setups:
                data = top_setups[0]

                _type_target_str = (
                    f"TARGET:{type_of_target}"
                    if type_of_target in ["higher", "lower"]
                    else f"TARGET:{type_of_target} @{percentage_of_type_target * 100:.2f}%"
                )

                print("\n" + "═" * 128)
                print(
                    f"⭐ BEST SETUP RECORDED FOR META MODEL  |  {_type_target_str}  |  "
                    f"LA:{look_head_for_prediction}  |  DF:{final_dataset_filename} ({train_size}/{test_size}) "
                )
                print("═" * 128)

                print(f"Features         : {data['features']}")
                print(f"Scaler           : {data['scaler']}")
                print(f"Scorer           : {data['scorer']}")

                print("\nScores for this snapshot:")
                print(f"  - CV (Selection Metric) {data['scorer']}: {data['cv_score']:.2%}")
                print(f"  - Test (Unbiased Report){data['scorer']}: {data['test_score']:.2%}")

                saved_preds = data.get("y_hat_test_final")

                print("\nClassification Report (TEST SET):")
                print(classification_report(data["y_test_final"], saved_preds, zero_division=0))

                print(f"\ny    : {data['y_test_final'].values}\ny_hat: {saved_preds}\n")

                print("Confusion Matrix - TEST SET:")
                print(confusion_matrix(data["y_test_final"], saved_preds))

                print(f"\n🧠 Current meta model size: {len(top_setups)} / {meta_top_n}")
                print("═" * 128)

        displayed_output_once = True

    # ─────────────────────────────────────────────────────────────────────────
    # 💾 Save the meta model after loop finishes or breaks
    # ─────────────────────────────────────────────────────────────────────────
    top_setups.sort(key=_score_tuple, reverse=True)
    top_setups = top_setups[:meta_top_n]
    model_filepath = None
    if top_setups:
        if verbose:
            print("\n" + "═" * 128)
            print("🧠 FINAL META MODEL SUMMARY")
            print("═" * 128)

            for idx, setup in enumerate(top_setups):
                print(
                    f"   #{idx} | CV={_format_score(setup.get('cv_score'))} | "
                    f"TEST={_format_score(setup.get('test_score'))} | "
                    f"features={setup.get('features')}"
                )

            print("═" * 128)

        model_filepath = _save_best_model(
            best_setup={"cv": top_setups[0]},
            args=args,
            output_dir=output_dir,
            command_line=command_line,
            top_setups=top_setups,
            verbose=verbose,
        )
    else:
        if verbose:
            print("\n⚠️ No valid model was trained. Nothing to save.")

    print(f"\nScript was executed in {Path.cwd()}")

    return {"filepath": model_filepath}


if __name__ == "__main__":
    parsed_args = _parse_arguments()
    entry_point(parsed_args)