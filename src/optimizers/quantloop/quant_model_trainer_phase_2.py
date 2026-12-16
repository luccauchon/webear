import os
import sys
import random

# ─────────────────────────────────────────────────────────────────────────
# 🔒 DETERMINISM SETUP
# ─────────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

# Force single-threaded BLAS/OMP to reduce floating-point accumulation differences
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

np.random.seed(SEED)

import optuna

try:
    from version import sys__name, sys__version
except ImportError:
    import pathlib

    current_dir = pathlib.Path(__file__).resolve()
    parent_dir = current_dir.parent.parent.parent
    sys.path.insert(0, str(parent_dir))
    from version import sys__name, sys__version

import argparse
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
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    fbeta_score,
    f1_score,
    make_scorer,
)
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler
from optimizers.quantloop.quant_model_trainer import (
    _save_best_model,
    build_features_and_target,
)


# ─────────────────────────────────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────────────────────────────────
def _fail(message):
    print(f"❌ {message}", file=sys.stderr)
    sys.exit(1)


def _safe_date(value):
    try:
        return value.strftime("%Y-%m-%d")
    except Exception:
        return str(value)


def _format_features(features, max_items=12):
    try:
        features = [str(f) for f in features]
    except Exception:
        return str(features)

    if len(features) <= max_items:
        return str(features)

    return str(features[:max_items] + [f"... +{len(features) - max_items} more"])


def _normalize_feature_list(features, origin="feature list"):
    if features is None:
        _fail(f"Empty feature list for {origin}.")

    if isinstance(features, str):
        features = [features]

    if isinstance(features, np.ndarray):
        features = features.tolist()

    if not isinstance(features, (list, tuple, set)):
        try:
            features = list(features)
        except Exception as exc:
            _fail(f"Cannot interpret features for {origin}: {exc}")

    cleaned = []
    for feat in features:
        if feat is None:
            _fail(f"Found None feature in {origin}.")
        cleaned.append(str(feat))

    cleaned = list(dict.fromkeys(cleaned))

    if not cleaned:
        _fail(f"Feature list is empty after cleaning for {origin}.")

    return cleaned


def _try_normalize_feature_list(features, origin="feature list"):
    try:
        return _normalize_feature_list(features, origin)
    except SystemExit:
        return None


def _extract_feature_lists_from_phase1(meta_model):
    """
    Extract one or more feature lists from a Phase-1 model artifact.

    Expected common structure:
        {
            "meta_models": [
                {"features": [...]},
                {"features": [...]},
                ...
            ]
        }

    Also tolerates:
        - meta_model["models"]
        - meta_model["feature_sets"]
        - meta_model["meta_feature_sets"]  (fix #5: nested meta artifacts)
        - meta_model["features"]
        - a raw list of feature lists
    """
    raw_models = None

    if isinstance(meta_model, dict):
        if "meta_models" in meta_model:
            raw_models = meta_model["meta_models"]
        elif "models" in meta_model:
            raw_models = meta_model["models"]
        elif "feature_sets" in meta_model:
            raw_models = meta_model["feature_sets"]
        elif "meta_feature_sets" in meta_model:
            raw_models = meta_model["meta_feature_sets"]
        elif "features" in meta_model:
            features = meta_model["features"]

            # If it is explicitly a list/tuple/array of feature lists, keep as multiple sets.
            if (
                isinstance(features, (list, tuple, np.ndarray))
                and len(features) > 0
                and all(isinstance(x, (list, tuple, np.ndarray)) for x in features)
            ):
                raw_models = features
            else:
                return [_normalize_feature_list(features, "meta_model['features']")]
        else:
            _fail(
                "Phase-1 model file must contain one of: "
                "'meta_models', 'models', 'feature_sets', 'meta_feature_sets', or 'features'."
            )
    elif isinstance(meta_model, (list, tuple)):
        raw_models = meta_model
    else:
        _fail("Unsupported Phase-1 model structure. Expected dict or list.")

    # If we received a flat list of strings, treat it as one feature set.
    if (
        isinstance(raw_models, (list, tuple))
        and raw_models
        and all(isinstance(x, str) for x in raw_models)
    ):
        return [_normalize_feature_list(raw_models, "Phase-1 flat feature list")]

    if not isinstance(raw_models, (list, tuple)) or len(raw_models) == 0:
        _fail("Phase-1 model file contains no feature sets.")

    feature_lists = []

    for idx, item in enumerate(raw_models):
        if isinstance(item, dict):
            if "features" not in item:
                _fail(f"Phase-1 meta_models[{idx}] does not contain a 'features' entry.")

            feats = item["features"]
            origin = f"meta_models[{idx}]['features']"
        else:
            feats = item
            origin = f"meta_models[{idx}]"

        feature_lists.append(_normalize_feature_list(feats, origin))

    if not feature_lists:
        _fail("Phase-1 model file produced an empty feature-set list.")

    return feature_lists


def _deduplicate_feature_sets(feature_sets):
    unique = []
    seen = set()

    for feature_set in feature_sets:
        feature_set = _normalize_feature_list(feature_set, "feature set")
        key = tuple(feature_set)

        if key not in seen:
            seen.add(key)
            unique.append(feature_set)

    return unique


def _validate_feature_sets(_df, feature_sets, context="Feature validation"):
    if _df is None or len(_df) == 0:
        _fail(f"{context}: dataframe is empty.")

    if not feature_sets:
        _fail(f"{context}: no feature sets provided.")

    columns = set(_df.columns)

    for idx, feature_set in enumerate(feature_sets):
        feature_set = _normalize_feature_list(
            feature_set,
            f"{context} feature set {idx}",
        )

        missing = sorted(set(feature_set) - columns)

        if missing:
            available = sorted(columns)
            preview = available[:80]
            suffix = (
                f" (+{len(available) - len(preview)} more)"
                if len(available) > len(preview)
                else ""
            )

            _fail(
                f"{context}: feature set {idx} contains missing columns: {missing}. "
                f"Available columns: {preview}{suffix}"
            )


def _validate_dataframe_for_features(_df, feature_sets, context="Data validation"):
    if _df is None or len(_df) == 0:
        _fail(f"{context}: dataframe is empty.")

    if "Target" not in _df.columns:
        _fail(f"{context}: dataframe does not contain a 'Target' column.")

    _validate_feature_sets(_df, feature_sets, context=context)

    relevant_columns = ["Target"]
    for feature_set in feature_sets:
        relevant_columns.extend(
            _normalize_feature_list(
                feature_set,
                f"{context} relevant features",
            )
        )

    relevant_columns = list(dict.fromkeys(relevant_columns))

    n_nan_rows = int(_df[relevant_columns].isna().any(axis=1).sum())
    if n_nan_rows > 0:
        _fail(
            f"{context}: {n_nan_rows} rows contain NaN values in required "
            f"feature/target columns."
        )


def _validate_cli_args(args):
    if args.n_test <= 0:
        _fail("--n-test must be > 0.")

    if args.look_ahead <= 0:
        _fail("--look-ahead must be > 0.")

    if args.optuna_trials <= 0:
        _fail("--optuna-trials must be > 0.")

    if args.tscv_n_split <= 0:
        _fail("--tscv-n-split must be > 0.")

    if args.optuna_rsi_window_min > args.optuna_rsi_window_max:
        _fail("--optuna-rsi-window-min cannot be greater than --optuna-rsi-window-max.")

    if args.optuna_lag_min > args.optuna_lag_max:
        _fail("--optuna-lag-min cannot be greater than --optuna-lag-max.")

    if getattr(args, "realtime", False) and not getattr(args, "model_path", None):
        _fail("--realtime requires --model-path <trained-model.pkl>.")


def _safe_cv_score(snapshot):
    try:
        score = float(snapshot.get("cv_score", -np.inf))
    except Exception:
        return -np.inf

    return score if np.isfinite(score) else -np.inf


def _to_plain_label(value):
    """
    Convert numpy scalar labels into plain Python objects when possible.
    This makes class-to-index mappings more robust when labels are numpy types.
    """
    if isinstance(value, np.generic):
        try:
            return value.item()
        except Exception:
            return value
    return value


def _score_predictions(the_scorer, y_true, y_pred):
    """
    Compute a score from raw predictions according to the configured scorer.
    """
    if the_scorer == "F0.25":
        return fbeta_score(y_true, y_pred, beta=0.25, zero_division=0)

    if the_scorer == "F0.5":
        return fbeta_score(y_true, y_pred, beta=0.5, zero_division=0)

    if the_scorer == "F2":
        return fbeta_score(y_true, y_pred, beta=2, zero_division=0)

    if the_scorer == "F":
        return f1_score(y_true, y_pred, zero_division=0)

    return 0.0


# ─────────────────────────────────────────────────────────────────────────
# META MODEL CV (FIX #1)
# ─────────────────────────────────────────────────────────────────────────
def _compute_meta_cv_score(
    final_snapshots,
    X_full,
    y_full,
    n_splits,
    scorer,
    aggregation="auto",
    verbose=False,
):
    """
    Compute an honest cross-validated score for the MetaModel.

    The MetaModel is an *ensemble* built from already-fitted base models.
    Evaluating it directly on X_train (used to fit the base models) would
    be optimistic (data leakage). To get an honest estimate we:

      1. Run TimeSeriesSplit on X_full / y_full (typically X_train_meta).
      2. For each fold, clone + refit every base model AND its scaler on
         the fold's training portion only.
      3. Build a temporary MetaModel from those fold-specific snapshots.
      4. Predict on the fold's validation portion and score it.
      5. Return the mean of the per-fold scores.

    The weights used by the temporary MetaModels are the same weights
    stored in ``final_snapshots`` (i.e. base-model inner CV scores),
    which is the natural weighting scheme the production MetaModel uses.

    Parameters
    ----------
    final_snapshots : list[dict]
        Snapshots produced by ``_run_training_pipeline`` for each feature
        set. Each must contain at least: "features", "model", "scaler",
        and ideally "cv_score" / "test_score".
    X_full : pandas.DataFrame
        Feature matrix used for CV. Should be the training portion only
        (i.e. X_train_meta), not the test portion.
    y_full : pandas.Series
        Target vector aligned with X_full.
    n_splits : int
        Number of TimeSeriesSplit folds. If < 2, falls back to the mean
        of the base models' CV scores with a warning.
    scorer : str
        Metric key (``F0.25``, ``F0.5``, ``F2``, ``F``).
    aggregation : str
        Aggregation mode forwarded to ``MetaModel.from_snapshots``.
    verbose : bool
        If True, print per-fold scores.

    Returns
    -------
    (float, list[float])
        mean_score, per_fold_scores
    """
    if not final_snapshots:
        _fail("_compute_meta_cv_score: no snapshots provided.")

    n_samples = len(X_full)

    if n_splits is None or int(n_splits) < 2:
        base_cv = [
            _safe_cv_score(s) for s in final_snapshots
        ]
        finite = [s for s in base_cv if np.isfinite(s)]
        if not finite:
            return -np.inf, []
        fallback = float(np.mean(finite))
        if verbose:
            print(
                "⚠️  n_splits < 2, cannot run honest MetaModel CV. "
                f"Falling back to mean(base CV scores) = {fallback:.4f}."
            )
        return fallback, []

    n_splits = int(n_splits)

    if n_splits >= n_samples:
        _fail(
            f"_compute_meta_cv_score: n_splits={n_splits} must be smaller "
            f"than the number of training samples ({n_samples})."
        )

    tscv = TimeSeriesSplit(n_splits=n_splits)
    per_fold_scores = []

    # Get the weights used by the production MetaModel so fold models
    # are weighted consistently.
    _production_meta = MetaModel.from_snapshots(
        final_snapshots,
        aggregation=aggregation,
    )
    production_weights = _production_meta._get_weights()
    del _production_meta  # we only needed the weights

    for fold_idx, (train_idx, val_idx) in enumerate(tscv.split(X_full)):
        X_fold_train = X_full.iloc[train_idx]
        y_fold_train = y_full.iloc[train_idx]
        X_fold_val = X_full.iloc[val_idx]
        y_fold_val = y_full.iloc[val_idx]

        if len(X_fold_train) == 0 or len(X_fold_val) == 0:
            if verbose:
                print(f"   ⚠️  Fold {fold_idx}: empty train/val split, skipping.")
            continue

        fold_snapshots = []

        for snap_idx, snap in enumerate(final_snapshots):
            feats = _normalize_feature_list(
                snap.get("features"),
                f"snapshot[{snap_idx}]['features']",
            )
            model_proto = snap.get("model")
            if model_proto is None:
                _fail(
                    f"_compute_meta_cv_score: snapshot[{snap_idx}] has no fitted model."
                )

            scaler_proto = snap.get("scaler")

            # ── 1. Refit scaler on fold-train only (avoid leakage) ──────
            fold_scaler = None
            if (
                scaler_proto is not None
                and hasattr(scaler_proto, "fit")
                and hasattr(scaler_proto, "transform")
            ):
                try:
                    fold_scaler = clone(scaler_proto)
                except Exception:
                    # If clone fails (rare), fall back to a fresh instance
                    # of the same class with default params. This is still
                    # leak-free because we fit() it below.
                    try:
                        fold_scaler = type(scaler_proto)()
                    except Exception:
                        fold_scaler = None

                if fold_scaler is not None:
                    fold_scaler.fit(X_fold_train[feats])
                    X_fold_train_scaled = fold_scaler.transform(X_fold_train[feats])
                    X_fold_val_scaled = fold_scaler.transform(X_fold_val[feats])
                else:
                    X_fold_train_scaled = X_fold_train[feats]
                    X_fold_val_scaled = X_fold_val[feats]
            else:
                X_fold_train_scaled = X_fold_train[feats]
                X_fold_val_scaled = X_fold_val[feats]

            # ── 2. Clone + refit base model on fold-train only ──────────
            try:
                fold_model = clone(model_proto)
            except Exception:
                # Last resort: reuse the prototype (still valid, just
                # not perfectly leak-free). We surface a warning.
                fold_model = model_proto
                if verbose:
                    print(
                        f"   ⚠️  Fold {fold_idx}: could not clone "
                        f"snapshot[{snap_idx}] model; reusing prototype."
                    )

            try:
                fold_model.fit(X_fold_train_scaled, y_fold_train)
            except Exception as exc:
                _fail(
                    f"_compute_meta_cv_score: refit failed on fold {fold_idx}, "
                    f"snapshot {snap_idx} ({type(model_proto).__name__}): {exc}"
                )

            fold_snapshots.append(
                {
                    "features": feats,
                    "model": fold_model,
                    "scaler": fold_scaler,
                    "cv_score": _safe_cv_score(snap),
                    "test_score": snap.get("test_score", -np.inf),
                    "y_train_full": y_fold_train,
                }
            )

        # ── 3. Build a temporary MetaModel for this fold ────────────────
        try:
            fold_meta = MetaModel.from_snapshots(
                fold_snapshots,
                aggregation=aggregation,
            )
        except Exception as exc:
            _fail(
                f"_compute_meta_cv_score: could not build MetaModel for "
                f"fold {fold_idx}: {exc}"
            )

        # Propagate the production weights so fold scoring matches prod.
        fold_meta.weights = list(production_weights)

        # ── 4. Predict + score on fold-validation ───────────────────────
        try:
            fold_preds = fold_meta.predict(X_fold_val)
        except Exception as exc:
            _fail(
                f"_compute_meta_cv_score: prediction failed on fold "
                f"{fold_idx}: {exc}"
            )

        fold_score = float(
            _score_predictions(scorer, y_fold_val, fold_preds)
        )
        per_fold_scores.append(fold_score)

        if verbose:
            print(
                f"   • Meta CV fold {fold_idx}: "
                f"train={len(X_fold_train)}, val={len(X_fold_val)}, "
                f"score={fold_score:.4f}"
            )

    if not per_fold_scores:
        return -np.inf, []

    mean_score = float(np.mean(per_fold_scores))
    return mean_score, per_fold_scores


# ─────────────────────────────────────────────────────────────────────────
# META MODEL
# ─────────────────────────────────────────────────────────────────────────
class MetaModel(BaseEstimator, ClassifierMixin):
    """
    Ensemble model built from all final snapshots in meta mode.

    Each base snapshot keeps its own:
        - feature subset
        - fitted scaler
        - fitted estimator

    The MetaModel routes incoming data to each base model using that base
    model's feature subset and scaler, then aggregates predictions.

    Aggregation:
        - "auto": soft probability averaging if every base model supports
                  predict_proba, otherwise weighted majority voting.
        - "prob" / "soft": force soft probability averaging when possible.
        - "vote" / "hard": force weighted majority voting.
    """

    def __init__(
        self,
        base_models=None,
        feature_names=None,
        aggregation="auto",
        weights=None,
    ):
        self.base_models = base_models
        self.feature_names = feature_names
        self.aggregation = aggregation
        self.weights = weights

    @classmethod
    def from_snapshots(cls, snapshots, aggregation="auto"):
        if not snapshots:
            _fail("Cannot build MetaModel from an empty snapshot list.")

        ordered_features = []
        seen_features = set()

        temp_specs = []
        weights = []
        classes_list = []

        for idx, snap in enumerate(snapshots):
            feats = _normalize_feature_list(
                snap.get("features"),
                f"final_snapshots[{idx}]['features']",
            )

            for feat in feats:
                if feat not in seen_features:
                    seen_features.add(feat)
                    ordered_features.append(feat)

            model = snap.get("model")
            if model is None:
                _fail(f"final_snapshots[{idx}] does not contain a fitted model.")

            scaler = snap.get("scaler")

            if hasattr(model, "classes_"):
                model_classes = np.asarray(model.classes_)
            elif snap.get("y_train_full") is not None and len(snap.get("y_train_full")) > 0:
                model_classes = np.unique(np.asarray(snap["y_train_full"]))
            else:
                model_classes = np.array([0, 1])

            if model_classes.size > 0:
                classes_list.append(model_classes)

            cv_score = _safe_cv_score(snap)
            weight = float(cv_score) if np.isfinite(cv_score) else 0.0
            weight = max(weight, 0.0) + 1e-6

            try:
                test_score = float(snap.get("test_score", -np.inf))
            except Exception:
                test_score = -np.inf

            if not np.isfinite(test_score):
                test_score = -np.inf

            temp_specs.append(
                {
                    "features": feats,
                    "scaler": scaler,
                    "model": model,
                    "cv_score": float(cv_score) if np.isfinite(cv_score) else -np.inf,
                    "test_score": float(test_score),
                    "classes": model_classes,
                    "supports_proba": hasattr(model, "predict_proba"),
                }
            )
            weights.append(weight)

        if not ordered_features:
            _fail("Cannot build MetaModel feature union from snapshots.")

        if classes_list:
            classes = np.unique(np.concatenate(classes_list))
        else:
            classes = np.array([0, 1])

        feature_index = {feat: i for i, feat in enumerate(ordered_features)}

        for spec in temp_specs:
            spec["feature_indices"] = [feature_index[f] for f in spec["features"]]

        obj = cls(
            base_models=temp_specs,
            feature_names=ordered_features,
            aggregation=aggregation,
            weights=weights,
        )

        obj.classes_ = classes
        obj.feature_names_in_ = np.asarray(ordered_features)
        obj.n_features_in_ = len(ordered_features)
        obj.feature_index_ = feature_index
        obj._class_to_index_ = {
            _to_plain_label(c): i for i, c in enumerate(classes)
        }
        obj.is_fitted_ = True

        return obj

    def fit(self, X=None, y=None):
        """
        MetaModel is constructed from already fitted snapshots.
        This method exists for sklearn compatibility.
        """
        if getattr(self, "classes_", None) is None:
            self.classes_ = np.array([0, 1])

        if getattr(self, "_class_to_index_", None) is None:
            self._class_to_index_ = {
                _to_plain_label(c): i for i, c in enumerate(self.classes_)
            }

        self.is_fitted_ = True
        return self

    def __sklearn_is_fitted__(self):
        return bool(getattr(self, "base_models", None))

    def _get_weights(self):
        base_models = self.base_models or []
        n = len(base_models)

        if n == 0:
            return []

        if self.weights is None:
            return [1.0] * n

        try:
            weights = np.asarray(self.weights, dtype=float).ravel()
        except Exception:
            weights = np.ones(n, dtype=float)

        if len(weights) != n:
            weights = np.ones(n, dtype=float)

        weights = np.where(np.isfinite(weights), weights, 0.0)
        weights = np.maximum(weights, 0.0) + 1e-6

        return weights.tolist()

    def _ensure_2d(self, X):
        if isinstance(X, pd.DataFrame):
            return X

        X_arr = np.asarray(X)

        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(1, -1)

        if X_arr.ndim != 2:
            raise ValueError("MetaModel expects a 2D input matrix.")

        return X_arr

    def _select_feature_matrix(self, X, spec):
        if isinstance(X, pd.DataFrame):
            missing = [f for f in spec["features"] if f not in X.columns]
            if missing:
                raise ValueError(
                    f"MetaModel is missing required input features: {missing}"
                )
            return X[spec["features"]]

        X_arr = X
        expected_full = len(getattr(self, "feature_names_in_", []))

        if expected_full > 0 and X_arr.shape[1] == expected_full:
            return X_arr[:, spec["feature_indices"]]

        if X_arr.shape[1] == len(spec["features"]):
            return X_arr

        raise ValueError(
            "MetaModel cannot map input columns to base-model features. "
            "Pass either a DataFrame containing all feature names or a matrix "
            "whose columns match the MetaModel union feature order."
        )

    def _transform_spec(self, X, spec):
        X_sub = self._select_feature_matrix(X, spec)

        scaler = spec.get("scaler")
        if scaler is not None and hasattr(scaler, "transform"):
            return scaler.transform(X_sub)

        return X_sub

    def predict_proba(self, X):
        base_models = self.base_models or []
        if not base_models:
            raise RuntimeError("MetaModel has no base models.")

        X = self._ensure_2d(X)

        classes = getattr(self, "classes_", None)
        if classes is None or len(classes) == 0:
            raise RuntimeError("MetaModel has no known classes.")

        n_samples = X.shape[0]
        n_classes = len(classes)

        weights = self._get_weights()

        aggregation = str(getattr(self, "aggregation", "auto")).lower()
        soft_modes = {
            "auto",
            "prob",
            "probability",
            "soft",
            "soft_voting",
            "soft-voting",
        }

        use_soft = (
            aggregation in soft_modes
            and all(spec.get("supports_proba", False) for spec in base_models)
        )

        if use_soft:
            proba_sum = np.zeros((n_samples, n_classes), dtype=float)
            weight_sum = 0.0

            for spec, weight in zip(base_models, weights):
                X_scaled = self._transform_spec(X, spec)
                proba = np.asarray(spec["model"].predict_proba(X_scaled))

                if proba.ndim == 1:
                    proba = proba.reshape(-1, 1)

                aligned = np.zeros((n_samples, n_classes), dtype=float)

                for col, label in enumerate(spec.get("classes", classes)):
                    idx = getattr(self, "_class_to_index_", {}).get(
                        _to_plain_label(label)
                    )
                    if idx is not None and col < proba.shape[1]:
                        aligned[:, idx] = proba[:, col]

                row_sum = aligned.sum(axis=1, keepdims=True)
                aligned = np.divide(
                    aligned,
                    row_sum,
                    out=np.zeros_like(aligned),
                    where=row_sum > 0,
                )

                proba_sum += float(weight) * aligned
                weight_sum += float(weight)

            if weight_sum <= 0:
                return np.full(
                    (n_samples, n_classes),
                    1.0 / float(n_classes),
                    dtype=float,
                )

            return proba_sum / weight_sum

        votes = np.zeros((n_samples, n_classes), dtype=float)

        for spec, weight in zip(base_models, weights):
            X_scaled = self._transform_spec(X, spec)
            preds = np.asarray(spec["model"].predict(X_scaled)).ravel()

            for row_idx, pred in enumerate(preds):
                idx = getattr(self, "_class_to_index_", {}).get(
                    _to_plain_label(pred)
                )
                if idx is not None:
                    votes[row_idx, idx] += float(weight)

        row_sum = votes.sum(axis=1, keepdims=True)
        proba = np.divide(
            votes,
            row_sum,
            out=np.zeros_like(votes),
            where=row_sum > 0,
        )

        zero_rows = row_sum.ravel() == 0
        if np.any(zero_rows):
            proba[zero_rows, :] = 1.0 / float(n_classes)

        return proba

    def predict(self, X):
        classes = getattr(self, "classes_", None)
        if classes is None or len(classes) == 0:
            raise RuntimeError("MetaModel has no known classes.")

        proba = self.predict_proba(X)
        return classes[np.argmax(proba, axis=1)]


# ─────────────────────────────────────────────────────────────────────────
# REALTIME HELPERS
# ─────────────────────────────────────────────────────────────────────────
def _as_optional_float(value):
    if value is None:
        return None

    try:
        out = float(value)
    except Exception:
        return None

    return out if np.isfinite(out) else None


def _as_optional_int(value):
    if value is None:
        return None

    try:
        return int(value)
    except Exception:
        return None


def _realtime_collect_metadata_sources(raw):
    sources = []

    def add(source):
        if source is None:
            return

        for existing in sources:
            if source is existing:
                return

        sources.append(source)

    add(raw)

    if isinstance(raw, dict):
        for key in (
            "best_setup",
            "setup",
            "snapshot",
            "final_snapshot",
            "model_artifact",
            "artifact",
            "data",
            "state",
            "test",
            "train",
            "model",
            "metadata",
            "config",
        ):
            if key in raw:
                add(raw[key])

        for key in ("best_setup", "setup"):
            nested = raw.get(key)
            if isinstance(nested, dict):
                for sub in ("test", "train", "model", "metadata", "config"):
                    if sub in nested:
                        add(nested[sub])

    if hasattr(raw, "__dict__"):
        add(vars(raw))

    for source in list(sources):
        if isinstance(source, dict):
            for key in (
                "realtime",
                "realtime_metadata",
                "best_params",
                "params",
                "optuna_best_params",
                "feature_engineering_params",
                "args",
                "cli_args",
                "training_args",
                "metadata",
                "config",
            ):
                if key in source:
                    add(source[key])

        if hasattr(source, "__dict__"):
            add(vars(source))

    return sources


def _realtime_meta_get(sources, keys, default=None):
    for source in sources:
        if source is None:
            continue

        if isinstance(source, dict):
            for key in keys:
                if key in source:
                    value = source[key]
                    if value is not None:
                        return value
        else:
            for key in keys:
                if hasattr(source, key):
                    value = getattr(source, key)
                    if value is not None:
                        return value

    return default


def _realtime_extract_components(raw, args):
    sources = _realtime_collect_metadata_sources(raw)

    model = None
    scaler = None
    features = None

    # First pass through explicit dict snapshots.
    for source in sources:
        if not isinstance(source, dict):
            continue

        candidate_model = source.get("model")
        if model is None and candidate_model is not None and hasattr(candidate_model, "predict"):
            model = candidate_model

        candidate_scaler = source.get("scaler")
        if scaler is None and candidate_scaler is not None and hasattr(candidate_scaler, "transform"):
            scaler = candidate_scaler

        candidate_features = source.get("features")
        if features is None and candidate_features is not None:
            normalized = _try_normalize_feature_list(
                candidate_features,
                "model artifact features",
            )
            if normalized:
                features = normalized

    # Fallback: raw object itself may be a fitted model/scaler.
    if model is None and hasattr(raw, "predict"):
        model = raw

    if scaler is None and hasattr(raw, "transform") and not hasattr(raw, "predict"):
        scaler = raw

    if model is None:
        _fail(
            "Could not find a fitted model in --model-path artifact. "
            "Expected a snapshot dict with a 'model' key or a pickled fitted model."
        )

    if features is None:
        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is not None:
            features = _try_normalize_feature_list(
                feature_names,
                "model.feature_names_in_",
            )

    if features is None:
        _fail("Could not determine feature list from --model-path artifact.")

    target_type = _realtime_meta_get(
        sources,
        ["type_of_target", "target_type"],
        getattr(args, "target_type", None),
    )

    target_percentage = _as_optional_float(
        _realtime_meta_get(
            sources,
            ["target_percentage", "percentage_of_type_target"],
            getattr(args, "target_percentage", None),
        )
    )

    look_ahead = _as_optional_float(
        _realtime_meta_get(
            sources,
            ["look_ahead", "look_head_for_prediction", "lookahead"],
            getattr(args, "look_ahead", None),
        )
    )

    rsi_window = _as_optional_int(
        _realtime_meta_get(
            sources,
            ["rsi_window", "optuna_rsi_window", "rsi_w"],
            getattr(args, "rsi_window", None),
        )
    )

    vix_lag = _as_optional_int(
        _realtime_meta_get(
            sources,
            ["vix_lag", "optuna_vix_lag", "vix_l"],
            getattr(args, "vix_lag", None),
        )
    )

    rsi_lag = _as_optional_int(
        _realtime_meta_get(
            sources,
            ["rsi_lag", "optuna_rsi_lag", "rsi_l"],
            getattr(args, "rsi_lag", None),
        )
    )

    if rsi_window is None:
        rsi_window = int(getattr(args, "rsi_window", 14))

    if vix_lag is None:
        vix_lag = int(getattr(args, "vix_lag", 1))

    if rsi_lag is None:
        rsi_lag = int(getattr(args, "rsi_lag", 1))

    if target_type is None:
        target_type = getattr(args, "target_type", "soft_higher")

    if target_percentage is None:
        target_percentage = float(getattr(args, "target_percentage", 0.01))

    if look_ahead is None:
        look_ahead = float(getattr(args, "look_ahead", 1.0))

    return {
        "model": model,
        "scaler": scaler,
        "features": features,
        "target_type": target_type,
        "target_percentage": target_percentage,
        "look_ahead": look_ahead,
        "rsi_window": rsi_window,
        "vix_lag": vix_lag,
        "rsi_lag": rsi_lag,
        "metadata_sources": sources,
    }


def _build_realtime_dataframe(
    df_market,
    df_macro,
    rsi_window,
    vix_lag,
    rsi_lag,
    look_ahead,
    target_percentage,
    target_type,
):
    common_kwargs = dict(
        _df_market=df_market,
        _df_macro=df_macro,
        _rsi_window=rsi_window,
        _vix_lag=vix_lag,
        _rsi_lag=rsi_lag,
        _look_head_for_prediction=look_ahead,
        _percentage_of_type_target=target_percentage,
        _type_of_target=target_type,
        _verbose=False,
    )

    try:
        _df = build_features_and_target(create_target=False, **common_kwargs)
    except TypeError:
        try:
            _df = build_features_and_target(create_target=True, **common_kwargs)
        except Exception as exc:
            _fail(f"Realtime feature generation failed: {exc}")
    except Exception as exc:
        _fail(f"Realtime feature generation failed: {exc}")

    if _df is None or len(_df) == 0:
        _fail("Realtime feature generation returned an empty dataframe.")

    return _df


def _realtime_extract_price_and_date(_df, df_market):
    last_date = _df.index[-1]
    last_row = _df.iloc[-1]

    price = None
    price_source = None

    price_columns = (
        "Close",
        "close",
        "Adj Close",
        "Adj_Close",
        "adj_close",
        "Price",
        "price",
        "SPX",
        "Index",
    )

    for col in price_columns:
        if col in _df.columns:
            value = last_row[col]
            if pd.notna(value):
                try:
                    price = float(value)
                    price_source = f"df[{col!r}]"
                    break
                except Exception:
                    pass

    if price is None and df_market is not None and isinstance(df_market, pd.DataFrame):
        candidate_row = None

        try:
            if last_date in df_market.index:
                candidate_row = df_market.loc[last_date]
        except Exception:
            candidate_row = None

        if candidate_row is None and len(df_market) > 0:
            try:
                idx = df_market.index.get_indexer(pd.Index([last_date]), method="ffill")
                if len(idx) > 0 and idx[0] >= 0:
                    candidate_row = df_market.iloc[idx[0]]
            except Exception:
                candidate_row = None

        if candidate_row is None and len(df_market) > 0:
            candidate_row = df_market.iloc[-1]

        if candidate_row is not None:
            for col in price_columns:
                if col in candidate_row.index:
                    value = candidate_row[col]
                    if pd.notna(value):
                        try:
                            price = float(value)
                            price_source = f"market_data[{col!r}]"
                            break
                        except Exception:
                            pass

    if price is None and "Log_Close" in _df.columns and pd.notna(last_row.get("Log_Close")):
        try:
            price = float(np.exp(last_row["Log_Close"]))
            price_source = "exp(df['Log_Close'])"
        except Exception:
            price = None

    return last_date, price, price_source


def _realtime_label_is_positive(label):
    plain = _to_plain_label(label)

    if isinstance(plain, (bool, np.bool_)):
        return bool(plain)

    if isinstance(plain, (int, float, np.integer, np.floating)):
        try:
            return float(plain) > 0.0
        except Exception:
            return False

    txt = str(plain).strip().lower()
    return txt in {
        "1",
        "true",
        "yes",
        "y",
        "up",
        "higher",
        "buy",
        "long",
        "positive",
    }


def _realtime_prediction_meaning(pred_label, target_type, target_percentage, look_ahead):
    t = str(target_type or "").lower()
    positive = _realtime_label_is_positive(pred_label)

    try:
        horizon = f"{float(look_ahead):g} period(s)"
    except Exception:
        horizon = "future period(s)"

    try:
        pct = float(target_percentage) * 100.0
    except Exception:
        pct = None

    if t in {"higher", "soft_higher"}:
        if t == "soft_higher" and pct is not None:
            condition = f"a price increase of at least {pct:.2f}% over the next {horizon}"
        else:
            condition = f"a higher price over the next {horizon}"

        if positive:
            return f"The model predicts the target condition is TRUE: it expects {condition}."

        return f"The model predicts the target condition is FALSE: it does not expect {condition}."

    if t in {"lower", "soft_lower"}:
        if t == "soft_lower" and pct is not None:
            condition = f"a price decline of at least {pct:.2f}% over the next {horizon}"
        else:
            condition = f"a lower price over the next {horizon}"

        if positive:
            return f"The model predicts the target condition is TRUE: it expects {condition}."

        return f"The model predicts the target condition is FALSE: it does not expect {condition}."

    if t == "in_between":
        if pct is not None:
            condition = f"the return staying within +/-{pct:.2f}% over the next {horizon}"
        else:
            condition = f"the return staying in a bounded range over the next {horizon}"

        if positive:
            return f"The model predicts the target condition is TRUE: it expects {condition}."

        return (
            "The model predicts the target condition is FALSE: it expects movement "
            "outside that range."
        )

    return (
        f"The model predicts class {_to_plain_label(pred_label)}. "
        f"The exact meaning of target type '{target_type}' was not fully recognized."
    )


def _run_realtime_prediction(args, df_market, df_macro):
    if not getattr(args, "model_path", None):
        _fail("--realtime requires --model-path <trained-model.pkl>.")

    model_path = Path(args.model_path).expanduser()

    if not model_path.exists():
        _fail(f"Realtime model file not found: {model_path}")

    try:
        with open(model_path, "rb") as f:
            raw_model_artifact = pickle.load(f)
    except Exception as exc:
        _fail(f"Failed to load realtime model '{model_path}': {exc}")

    components = _realtime_extract_components(raw_model_artifact, args)

    model = components["model"]
    scaler = components["scaler"]
    features = components["features"]

    target_type = components["target_type"]
    target_percentage = components["target_percentage"]
    look_ahead = components["look_ahead"]

    rsi_window = components["rsi_window"]
    vix_lag = components["vix_lag"]
    rsi_lag = components["rsi_lag"]

    print("\n" + "═" * 100)
    print("🚀 REALTIME MODE")
    print("═" * 100)
    print(f"Model file : {model_path}")
    print(f"Dataset    : {args.dataset}")
    print(f"Target     : {target_type}")
    print(f"Threshold  : {target_percentage * 100.0:.2f}%")
    print(f"Look-ahead : {look_ahead}")
    print(f"RSI window : {rsi_window}")
    print(f"VIX lag    : {vix_lag}")
    print(f"RSI lag    : {rsi_lag}")
    print("Building realtime features...")

    df = _build_realtime_dataframe(
        df_market=df_market,
        df_macro=df_macro,
        rsi_window=rsi_window,
        vix_lag=vix_lag,
        rsi_lag=rsi_lag,
        look_ahead=look_ahead,
        target_percentage=target_percentage,
        target_type=target_type,
    )

    clip_n = getattr(args, "clip_n", 0)
    if clip_n > 0:
        df = df.iloc[:-clip_n].copy()

    _validate_feature_sets(df, [features], context="Realtime inference")

    last_row = df.iloc[[-1]].copy()

    nan_features = [feat for feat in features if pd.isna(last_row[feat]).any()]
    if nan_features:
        _fail(
            "Realtime inference cannot be performed because the last row contains NaN "
            f"values in these features: {nan_features}"
        )

    is_meta_model = isinstance(model, MetaModel) or type(model).__name__ == "MetaModel"

    X_model = last_row[features].copy()

    if not is_meta_model and scaler is not None and hasattr(scaler, "transform") and not hasattr(model, "steps"):
        try:
            X_model = scaler.transform(X_model)
        except Exception as exc:
            _fail(f"Failed to scale realtime input: {exc}")

    try:
        predictions = model.predict(X_model)
    except Exception as exc:
        _fail(f"Realtime model prediction failed: {exc}")

    predictions = np.asarray(predictions).ravel()

    if predictions.size == 0:
        _fail("Realtime model returned an empty prediction.")

    pred_label = _to_plain_label(predictions[0])

    proba_array = None

    if hasattr(model, "predict_proba"):
        try:
            proba_raw = model.predict_proba(X_model)
            proba_array = np.asarray(proba_raw)[0]
            proba_array = np.asarray(proba_array, dtype=float).ravel()

            if proba_array.size > 1:
                proba_sum = float(np.sum(proba_array))
                if np.isfinite(proba_sum) and proba_sum > 0:
                    proba_array = proba_array / proba_sum
        except Exception:
            proba_array = None

    decision_score = None

    if proba_array is None and hasattr(model, "decision_function"):
        try:
            decision_raw = np.asarray(model.decision_function(X_model)).ravel()
            if decision_raw.size > 0:
                decision_score = float(decision_raw[0])
        except Exception:
            decision_score = None

    classes = getattr(model, "classes_", None)

    if classes is None:
        if proba_array is not None and proba_array.size == 2:
            classes = np.array([0, 1])
        else:
            classes = np.array([0, 1])

    classes = np.asarray(classes)

    pred_class_index = None

    for idx, class_label in enumerate(classes):
        if _to_plain_label(class_label) == _to_plain_label(pred_label):
            pred_class_index = idx
            break

    pred_probability = None

    if proba_array is not None:
        if pred_class_index is not None and pred_class_index < proba_array.size:
            pred_probability = float(proba_array[pred_class_index])
        elif proba_array.size == 1:
            pred_probability = float(proba_array[0])
        elif proba_array.size == 2:
            if _realtime_label_is_positive(pred_label):
                pred_probability = float(proba_array[1])
            else:
                pred_probability = float(proba_array[0])

    last_date, last_price, price_source = _realtime_extract_price_and_date(df, df_market)
    meaning = _realtime_prediction_meaning(
        pred_label=pred_label,
        target_type=target_type,
        target_percentage=target_percentage,
        look_ahead=look_ahead,
    )

    print("\n" + "═" * 100)
    print("🚀 REALTIME PREDICTION")
    print("═" * 100)
    print(f"Model file       : {model_path}")
    print(f"Dataset          : {args.dataset}")
    print(f"Observation date : {_safe_date(last_date)}")

    if last_price is not None:
        print(f"Last price       : {last_price:,.2f}  (source: {price_source})")
    else:
        print("Last price       : not available")

    print(f"Target type      : {target_type}")
    print(f"Target threshold : {target_percentage * 100.0:.2f}%")
    print(f"Look-ahead       : {look_ahead}")
    print(f"Model class      : {type(model).__name__}")
    print(f"Features         : {_format_features(features)}")
    print("-" * 100)
    print(f"Prediction       : class {_to_plain_label(pred_label)}")

    if pred_probability is not None:
        print(f"Probability      : {pred_probability:.2%} for predicted class")

    if proba_array is not None and len(proba_array) == len(classes):
        prob_parts = []
        for class_label, prob in zip(classes, proba_array):
            prob_parts.append(f"{_to_plain_label(class_label)}={float(prob):.2%}")
        print(f"All probabilities: {', '.join(prob_parts)}")

    if decision_score is not None:
        print(f"Decision score   : {decision_score:.6f}")

    print(f"Meaning          : {meaning}")
    print("═" * 100)

    return 0


# ─────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────
def _parse_arguments():
    """
    Parse command-line arguments for the market/macro prediction script.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate time-series classifiers on combined market & macro data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="""
        Examples:
          # Train normally (random search)
          python train_model.py

          # 🔹 Use Optuna to optimize feature engineering params with a SPECIFIC feature list
          python train_model.py --features VIX_Ratio RSI Log_Close Spread_10Y2Y --optuna-trials 50

          # 🔹 Use Phase-1 meta model feature lists
          python train_model.py --meta-model-path ./output_models/phase1_best.pkl

          # 🔹 Realtime inference on the last point of the dataset
          python train_model.py --realtime --model-path ./output_models/best_model.pkl --dataset combined_month_macro.data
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
        help="Number of final time steps (months) to reserve for out-of-sample testing.",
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
        ],
        help="List of column names to use as model features.",
    )
    feat_grp.add_argument(
        "--meta-model-path",
        type=str,
        default=None,
        help="Use the model generated from Phase 1. The '--features' argument is ignored.",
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
        "--tscv-n-split",
        type=int,
        default=5,
        help="Number of time-series cross-validation splits.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # OPTUNA CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    optuna_grp = parser.add_argument_group("Optuna Configuration")
    optuna_grp.add_argument(
        "--optuna-trials",
        type=int,
        default=50,
        help="Number of Optuna trials for feature engineering parameter optimization.",
    )
    optuna_grp.add_argument(
        "--optuna-rsi-window-min",
        type=int,
        default=5,
        help="Lower bound for Optuna RSI window search.",
    )
    optuna_grp.add_argument(
        "--optuna-rsi-window-max",
        type=int,
        default=30,
        help="Upper bound for Optuna RSI window search.",
    )
    optuna_grp.add_argument(
        "--optuna-lag-min",
        type=int,
        default=1,
        help="Lower bound for Optuna VIX/RSI lag search.",
    )
    optuna_grp.add_argument(
        "--optuna-lag-max",
        type=int,
        default=6,
        help="Upper bound for Optuna VIX/RSI lag search.",
    )

    # ─────────────────────────────────────────────────────────────────────────
    # EXECUTION & OUTPUT
    # ─────────────────────────────────────────────────────────────────────────
    exec_grp = parser.add_argument_group("Execution & Output")
    exec_grp.add_argument('--clip-n', type=int, default=0, help="In RealTime mode, do a .iloc[:-n] on the loaded dataset. A value of greater than 0 enable it.")
    parser.add_argument(
        "--nb-worker",
        type=int,
        default=12,
        help="",
    )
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
        default="./output_models",
        help="Directory to save the best model and training metadata.",
    )
    exec_grp.add_argument(
        "--no-verbose",
        action="store_false",
        dest="verbose",
        default=True,
        help="Disable detailed console output and progress reports.",
    )
    exec_grp.add_argument(
        "--realtime",
        action="store_true",
        default=False,
        help="Run realtime inference on the last point of --dataset using --model-path, then exit.",
    )
    exec_grp.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to a trained model artifact used by --realtime.",
    )

    args = parser.parse_args()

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

    _validate_cli_args(args)

    return args


# ─────────────────────────────────────────────────────────────────────────
# TRAINING PIPELINE
# ─────────────────────────────────────────────────────────────────────────
def _run_training_pipeline(_df, _selected_features, _args):
    """Reusable function to scale data, run CV hyperparameter search, and evaluate."""
    n_test = _args.n_test
    my_scaler = _args.my_scaler
    the_estimator = _args.the_estimator
    the_scorer = _args.scorer

    selected_features = _normalize_feature_list(
        _selected_features,
        "selected_features",
    )

    _validate_dataframe_for_features(
        _df,
        [selected_features],
        context="Training pipeline",
    )

    X = _df[selected_features].copy()
    y = _df["Target"].copy()

    if n_test <= 0:
        _fail("Training pipeline: --n-test must be > 0.")

    if n_test >= len(X):
        _fail(
            f"Training pipeline: --n-test={n_test} must be smaller than "
            f"the number of samples={len(X)}."
        )

    X_train_full = X.iloc[:-n_test].copy()
    y_train_full = y.iloc[:-n_test].copy()
    X_test_final = X.iloc[-n_test:].copy()
    y_test_final = y.iloc[-n_test:].copy()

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
        _fail(f"Unsupported estimator: {the_estimator}")

    tscv_n_split = int(getattr(_args, "tscv_n_split", 5))

    if tscv_n_split <= 0:
        _fail("Training pipeline: --tscv-n-split must be > 0.")

    if tscv_n_split >= len(X_train_full):
        _fail(
            f"Training pipeline: --tscv-n-split={tscv_n_split} must be smaller than "
            f"training samples={len(X_train_full)}."
        )

    tscv = TimeSeriesSplit(n_splits=tscv_n_split)

    if the_scorer == "F0.25":
        scoring_sl1 = make_scorer(fbeta_score, beta=0.25, zero_division=0)
    elif the_scorer == "F0.5":
        scoring_sl1 = make_scorer(fbeta_score, beta=0.5, zero_division=0)
    elif the_scorer == "F2":
        scoring_sl1 = make_scorer(fbeta_score, beta=2, zero_division=0)
    elif the_scorer == "F":
        scoring_sl1 = make_scorer(f1_score, zero_division=0)
    else:
        _fail(f"Unsupported scorer: {the_scorer}")

    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=EfficiencyWarning)

    random_search = RandomizedSearchCV(
        estimator=the_estimator(random_state=SEED),
        param_distributions=param_dist,
        scoring=scoring_sl1,
        n_iter=100,
        cv=tscv,
        n_jobs=_args.nb_worker,
        random_state=SEED,
        verbose=0,
        refit=True,
    )

    random_search.fit(X_train_scaled, y_train_full)

    best_model = random_search.best_estimator_
    cv_score = float(random_search.best_score_)

    test_preds = best_model.predict(X_test_scaled)
    test_score = _score_predictions(the_scorer, y_test_final, test_preds)

    snapshot = {
        "cv_score": float(cv_score),
        "test_score": float(test_score),
        "model": best_model,
        "estimator": the_estimator,
        "type_of_target": _args.target_type,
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
        "train_t1": _safe_date(X_train_full.index[0]),
        "train_t2": _safe_date(X_train_full.index[-1]),
        "test_t1": _safe_date(X_test_final.index[0]),
        "test_t2": _safe_date(X_test_final.index[-1]),
    }

    return snapshot, float(cv_score)


# ─────────────────────────────────────────────────────────────────────────
# MAIN ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────
def entry_point(args):
    type_of_target = args.target_type
    percentage_of_type_target = args.target_percentage
    look_head_for_prediction = args.look_ahead
    verbose = args.verbose
    the_scorer = args.scorer
    training_mode = "fixed"
    output_dir = args.output_dir
    final_dataset_filename = args.dataset

    np.set_printoptions(linewidth=np.inf)
    command_line = "python " + " ".join(sys.argv)

    if verbose:
        print(
            f"Beta    Priorite    Philosophie\n"
            f"0.25    Precision   'Je ne veux pas me tromper quand j'investis  (Précision 4x plus importante).\n"
            f"0.5     Precision   'Je ne veux pas me tromper quand j'investis  (Précision 2x plus importante).\n"
            f"1.0     Equilibre   'Je veux un bon melange de fiabilite et d'opportunites.'\n"
            f"2.0     Rappel      'Je ne veux surtout pas rater une hausse du marche.'"
        )
        print(f"🔄 Loading data from <<{final_dataset_filename}>>")
        print(f"     Type of Target   : {type_of_target}")
        print(f"     % of Type Target : {percentage_of_type_target}")
        print(f"     Look Ahead       : {look_head_for_prediction}")
        print(f"     Scorer           : {the_scorer}")
        print(f"     Scaler           : {args.scaler}")
        print(f"     Estimator        : {args.estimator}")

    dataset_path = Path(final_dataset_filename).expanduser()
    if not dataset_path.exists():
        _fail(f"Dataset file not found: {dataset_path}")

    try:
        with open(dataset_path, "rb") as f:
            loaded_data = pickle.load(f)
    except Exception as exc:
        _fail(f"Failed to load dataset '{dataset_path}': {exc}")

    if not isinstance(loaded_data, dict):
        _fail("Dataset pickle must be a dictionary.")

    if "market_data" not in loaded_data or "macro_data" not in loaded_data:
        _fail("Dataset pickle must contain 'market_data' and 'macro_data'.")

    df_market = loaded_data["market_data"]
    df_macro = loaded_data["macro_data"]

    start_time = time.time()

    # ─────────────────────────────────────────────────────────────────────
    # REALTIME MODE
    # ─────────────────────────────────────────────────────────────────────
    if args.realtime:
        return _run_realtime_prediction(args, df_market, df_macro)

    assert training_mode == "fixed"

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=SEED)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    is_using_meta_mode = args.meta_model_path is not None
    saved_model_phase_1 = None
    list_of_features = []
    features = None
    meta_path = None

    if is_using_meta_mode:
        meta_path = Path(args.meta_model_path).expanduser()

        if not meta_path.exists():
            _fail(f"Phase-1 meta model file not found: {meta_path}")

        try:
            with open(meta_path, "rb") as f:
                saved_model_phase_1 = pickle.load(f)
        except Exception as exc:
            _fail(f"Failed to load Phase-1 meta model '{meta_path}': {exc}")

        list_of_features = _extract_feature_lists_from_phase1(saved_model_phase_1)
        list_of_features = _deduplicate_feature_sets(list_of_features)

        if not list_of_features:
            _fail(f"No usable feature sets found in Phase-1 meta model: {meta_path}")

        if verbose:
            print(f"🧠 Phase-1 meta model loaded from: {meta_path}")
            print(f"   Number of Phase-1 feature sets: {len(list_of_features)}")
            for i, feat_set in enumerate(list_of_features):
                print(f"   [{i}] {_format_features(feat_set)}")

        features_cli_passed = any(
            arg in ("--features", "-f") or arg.startswith("--features=")
            for arg in sys.argv[1:]
        )

        if features_cli_passed and verbose:
            print("⚠️  --features was provided but is ignored because --meta-model-path is set.")
    else:
        features = _normalize_feature_list(args.features, "--features")

    if verbose:
        if is_using_meta_mode:
            print(
                f"\n🔍 Running Optuna optimization for {len(list_of_features)} "
                f"Phase-1 feature set(s)."
            )
        else:
            print(
                f"\n🔍 Running Optuna optimization for fixed feature set: "
                f"{_format_features(features)}"
            )

        print(
            f"   Trials: {args.optuna_trials} | "
            f"RSI Window: [{args.optuna_rsi_window_min}, {args.optuna_rsi_window_max}] | "
            f"VIX/RSI Lag range: [{args.optuna_lag_min}, {args.optuna_lag_max}]"
        )

    def objective(trial):
        _rsi_w = trial.suggest_int(
            "rsi_window",
            args.optuna_rsi_window_min,
            args.optuna_rsi_window_max,
        )
        _vix_l = trial.suggest_int(
            "vix_lag",
            args.optuna_lag_min,
            args.optuna_lag_max,
        )
        _rsi_l = trial.suggest_int(
            "rsi_lag",
            args.optuna_lag_min,
            args.optuna_lag_max,
        )

        _df = build_features_and_target(
            _df_market=df_market,
            _df_macro=df_macro,
            _rsi_window=_rsi_w,
            _vix_lag=_vix_l,
            _rsi_lag=_rsi_l,
            _look_head_for_prediction=look_head_for_prediction,
            _percentage_of_type_target=percentage_of_type_target,
            _type_of_target=type_of_target,
            _verbose=False,
            create_target=True,
        )

        if not is_using_meta_mode:
            _validate_dataframe_for_features(
                _df,
                [features],
                context=f"Optuna trial {trial.number}",
            )

            _, cv_sc = _run_training_pipeline(
                _df=_df,
                _selected_features=features,
                _args=args,
            )

            cv_sc = float(cv_sc)
            return cv_sc if np.isfinite(cv_sc) else -np.inf

        _validate_dataframe_for_features(
            _df,
            list_of_features,
            context=f"Optuna trial {trial.number}",
        )

        cv_scores = []

        for _features in list_of_features:
            _, cv_sc = _run_training_pipeline(
                _df=_df,
                _selected_features=_features,
                _args=args,
            )

            cv_sc = float(cv_sc)

            if np.isfinite(cv_sc):
                cv_scores.append(cv_sc)
            else:
                cv_scores.append(-np.inf)

        if not cv_scores:
            _fail(f"Optuna trial {trial.number}: no Phase-1 feature sets were evaluated.")

        return float(np.mean(cv_scores))

    study.optimize(
        objective,
        n_trials=args.optuna_trials,
        show_progress_bar=verbose,
        timeout=args.time_limit,
        n_jobs=1,
    )

    if study.best_trial is None:
        _fail("Optuna did not produce any completed trial.")

    best_value = study.best_trial.value
    if best_value is None:
        _fail("Optuna best trial has no value.")

    best_value = float(best_value)
    if not np.isfinite(best_value):
        _fail("Optuna best CV score is not finite.")

    print(f"\n✅ Optuna finished. Best parameters: {study.best_trial.params}")
    print(f"   Best CV score: {best_value:.4f}")

    # Final train with best parameters
    best_params = study.best_trial.params

    df_best = build_features_and_target(
        _df_market=df_market,
        _df_macro=df_macro,
        _rsi_window=best_params["rsi_window"],
        _vix_lag=best_params["vix_lag"],
        _rsi_lag=best_params["rsi_lag"],
        _look_head_for_prediction=look_head_for_prediction,
        _percentage_of_type_target=percentage_of_type_target,
        _type_of_target=type_of_target,
        _verbose=verbose,
        create_target=True,
    )

    if not is_using_meta_mode:
        _validate_dataframe_for_features(
            df_best,
            [features],
            context="Final training",
        )

        final_snapshot, _ = _run_training_pipeline(
            _df=df_best,
            _selected_features=features,
            _args=args,
        )
    else:
        _validate_dataframe_for_features(
            df_best,
            list_of_features,
            context="Final training",
        )

        final_snapshots = []

        for _features in list_of_features:
            snapshot, _ = _run_training_pipeline(
                _df=df_best,
                _selected_features=_features,
                _args=args,
            )
            final_snapshots.append(snapshot)

        if not final_snapshots:
            _fail("Final training: no Phase-1 feature sets were trained.")

        # ─────────────────────────────────────────────────────────────────────
        # META-MODEL FINALIZATION
        # Build one MetaModel from ALL final snapshots.
        # ─────────────────────────────────────────────────────────────────────
        meta_model = MetaModel.from_snapshots(
            final_snapshots,
            aggregation="auto",
        )

        union_features = _normalize_feature_list(
            list(meta_model.feature_names_in_),
            "MetaModel union features",
        )

        _validate_dataframe_for_features(
            df_best,
            [union_features],
            context="Meta final training",
        )

        n_test = args.n_test

        if n_test <= 0:
            _fail("Meta final training: --n-test must be > 0.")

        if n_test >= len(df_best):
            _fail(
                f"Meta final training: --n-test={n_test} must be smaller than "
                f"the number of samples={len(df_best)}."
            )

        X_meta_full = df_best[union_features].copy()
        y_meta_full = df_best["Target"].copy()

        X_train_meta = X_meta_full.iloc[:-n_test].copy()
        y_train_meta = y_meta_full.iloc[:-n_test].copy()
        X_test_meta = X_meta_full.iloc[-n_test:].copy()
        y_test_meta = y_meta_full.iloc[-n_test:].copy()

        # The MetaModel applies each base snapshot's own scaler internally.
        # This outer scaler is a no-op kept for compatibility with the existing
        # snapshot structure and downstream saving utilities.
        meta_scaler = FunctionTransformer().fit(X_train_meta)

        X_train_meta_scaled = meta_scaler.transform(X_train_meta)
        X_test_meta_scaled = meta_scaler.transform(X_test_meta)

        meta_test_preds = meta_model.predict(X_test_meta)
        meta_test_score = _score_predictions(
            the_scorer,
            y_test_meta,
            meta_test_preds,
        )

        # ─────────────────────────────────────────────────────────────────
        # Compute an HONEST CV score for the MetaModel.
        # We refit every base model AND scaler on each TimeSeriesSplit
        # fold of X_train_meta only, build a fresh MetaModel per fold,
        # and score on the fold's validation portion.
        # ─────────────────────────────────────────────────────────────────
        tscv_n_split = int(getattr(args, "tscv_n_split", 5))

        if verbose:
            print(
                f"\n⏳ Computing honest MetaModel CV score "
                f"({tscv_n_split}-fold TimeSeriesSplit, refitting base models "
                f"on each fold)..."
            )
            print(
                "   This re-trains every base model per fold, but NOT the "
                "hyperparameter search — so it's much faster than the main run."
            )

        meta_cv_score, meta_cv_folds = _compute_meta_cv_score(
            final_snapshots=final_snapshots,
            X_full=X_train_meta,
            y_full=y_train_meta,
            n_splits=tscv_n_split,
            scorer=the_scorer,
            aggregation="auto",
            verbose=verbose,
        )

        if not np.isfinite(meta_cv_score):
            _fail("Final MetaModel has a non-finite CV score.")

        # Base-model CV scores are kept separately for diagnostics; they
        # are NOT the MetaModel's CV score anymore.
        base_cv_scores = [_safe_cv_score(snap) for snap in final_snapshots]
        finite_base_cv_scores = [
            score for score in base_cv_scores if np.isfinite(score)
        ]

        if not finite_base_cv_scores:
            _fail("Final MetaModel has no finite base-model CV score.")

        meta_weights = meta_model._get_weights()

        meta_feature_set_results = []
        for snap, weight in zip(final_snapshots, meta_weights):
            meta_feature_set_results.append(
                {
                    "features": snap["features"],
                    "cv_score": float(_safe_cv_score(snap)),
                    "test_score": float(snap.get("test_score", -np.inf)),
                    "meta_weight": float(weight),
                }
            )

        # Start from one snapshot to preserve the expected snapshot schema,
        # then replace the core model artifacts with the MetaModel artifacts.
        final_snapshot = dict(final_snapshots[0])

        final_snapshot.update(
            {
                # `cv_score` is now a TRUE MetaModel CV score.
                "cv_score": float(meta_cv_score),
                "test_score": float(meta_test_score),
                "model": meta_model,
                "estimator": MetaModel,
                "type_of_target": type_of_target,
                "features": union_features,
                "scaler": meta_scaler,
                "scorer": the_scorer,
                "X_train_full__before_scaled": X_train_meta,
                "X_train_scaled": X_train_meta_scaled,
                "y_train_full": y_train_meta,
                "X_test_final__before_scaled": X_test_meta,
                "X_test_scaled": X_test_meta_scaled,
                "y_test_final": y_test_meta,
                "y_hat_test_final": meta_test_preds,
                "X": X_meta_full,
                "y": y_meta_full,
                "n_test": n_test,
                "train_t1": _safe_date(X_train_meta.index[0]),
                "train_t2": _safe_date(X_train_meta.index[-1]),
                "test_t1": _safe_date(X_test_meta.index[0]),
                "test_t2": _safe_date(X_test_meta.index[-1]),
                "meta_model_path": str(meta_path),
                "meta_feature_sets": list_of_features,
                "meta_feature_set_results": meta_feature_set_results,
                "meta_aggregation": getattr(meta_model, "aggregation", "auto"),
                "meta_base_model_count": len(final_snapshots),
                # Diagnostics: honest CV
                "meta_cv_score": float(meta_cv_score),
                "meta_cv_folds": list(meta_cv_folds),
                # Diagnostics: base CV scores (kept for transparency)
                "meta_base_cv_scores": [float(s) for s in base_cv_scores],
                "meta_base_cv_mean": (
                    float(np.mean(finite_base_cv_scores))
                    if finite_base_cv_scores
                    else float("nan")
                ),
            }
        )

        if not np.isfinite(_safe_cv_score(final_snapshot)):
            _fail("Final selected MetaModel has a non-finite CV score.")

    if not np.isfinite(_safe_cv_score(final_snapshot)):
        _fail("Final selected model has a non-finite CV score.")

    # Keep args consistent with the model that is actually being saved.
    args.features = list(final_snapshot.get("features", []))

    if is_using_meta_mode:
        args.meta_feature_sets = list_of_features
        args.final_estimator = "MetaModel"

    # Extra metadata useful for --realtime inference.
    final_snapshot["dataset"] = final_dataset_filename
    final_snapshot["best_params"] = best_params
    final_snapshot["realtime"] = {
        "dataset": final_dataset_filename,
        "rsi_window": best_params.get("rsi_window"),
        "vix_lag": best_params.get("vix_lag"),
        "rsi_lag": best_params.get("rsi_lag"),
        "target_type": type_of_target,
        "target_percentage": percentage_of_type_target,
        "look_ahead": look_head_for_prediction,
        "features": final_snapshot.get("features", []),
    }

    # Match structure expected by _save_best_model
    best_setup_found = {
        "test": final_snapshot,
        "train": None,
    }

    if verbose:
        data = final_snapshot

        if type_of_target in ["higher", "lower"]:
            _type_target_str = f"TARGET:{type_of_target}"
        else:
            _type_target_str = (
                f"TARGET:{type_of_target} @{percentage_of_type_target * 100:.2f}%"
            )

        print("\n" + "═" * 128)
        print(
            f"⭐ OPTIMIZED FIXED SETUP  |  {_type_target_str}  |  "
            f"LA:{look_head_for_prediction}  |  DF:{final_dataset_filename}"
        )
        print("═" * 128)
        print(f"Features         : {_format_features(data['features'])}")
        print(
            f"Optimized Params : rsi_window={best_params['rsi_window']}, "
            f"vix_lag={best_params['vix_lag']}, rsi_lag={best_params['rsi_lag']}"
        )
        print(f"Scaler           : {data['scaler']}")
        print(f"Scorer           : {data['scorer']}")

        if is_using_meta_mode:
            print(f"Meta model path  : {data.get('meta_model_path', args.meta_model_path)}")
            print(f"Phase-1 sets     : {len(data.get('meta_feature_sets', []))}")
            print(f"Meta aggregation : {data.get('meta_aggregation', 'auto')}")
            print(f"Base models      : {data.get('meta_base_model_count', 0)}")

            for i, res in enumerate(data.get("meta_feature_set_results", [])):
                cv_res = float(res.get("cv_score", -np.inf))
                test_res = float(res.get("test_score", -np.inf))
                weight_res = res.get("meta_weight", None)

                cv_str = f"{cv_res:.2%}" if np.isfinite(cv_res) else "non-finite"
                test_str = f"{test_res:.2%}" if np.isfinite(test_res) else "non-finite"
                weight_str = "" if weight_res is None else f", weight={float(weight_res):.6f}"

                print(
                    f"  - Set {i} (base): CV={cv_str}, "
                    f"Test={test_str}{weight_str}, "
                    f"features={_format_features(res.get('features', []))}"
                )

            # Honest MetaModel CV diagnostics
            meta_cv = float(data.get("meta_cv_score", float("nan")))
            meta_cv_folds = data.get("meta_cv_folds", [])
            base_cv_mean = float(data.get("meta_base_cv_mean", float("nan")))

            print("\nMeta CV diagnostics:")
            if np.isfinite(meta_cv):
                print(f"  - MetaModel honest CV   : {meta_cv:.2%}")
            else:
                print("  - MetaModel honest CV   : non-finite")

            if meta_cv_folds:
                folds_str = ", ".join(f"{float(s):.2%}" for s in meta_cv_folds)
                print(f"    (per-fold: {folds_str})")

            if np.isfinite(base_cv_mean):
                print(
                    f"  - Mean of base CV scores: {base_cv_mean:.2%}  "
                    f"(⚠️  not a MetaModel CV, shown for reference only)"
                )

        print("\nScores:")
        print(f"  - CV   {data['scorer']}: {data['cv_score']:.2%}")
        print(f"  - Test {data['scorer']}: {data['test_score']:.2%}")
        print("═" * 128)

    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    if best_setup_found is not None:
        _save_best_model(
            best_setup=best_setup_found,
            args=args,
            output_dir=str(output_path),
            verbose=verbose,
            command_line=command_line,
        )
    else:
        if verbose:
            print("\n⚠️ No valid model was trained. Nothing to save.")

    elapsed = time.time() - start_time

    print(f"\nScript was executed in {Path.cwd()}")
    print(f"Total runtime: {elapsed:.2f} seconds")
    print(f"\n Command Line: {command_line}")

    return 0


if __name__ == "__main__":
    parsed_args = _parse_arguments()
    sys.exit(entry_point(parsed_args))