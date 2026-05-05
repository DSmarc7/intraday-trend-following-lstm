"""
models_classical.py
===================

Modèles de régression classiques pour prédire la cible E-TRENDS

    y_t = Delta_{t+1} = signal_short_{t+1} - signal_short_{t}

à partir des features `X_t` (passé strict, pas de lookahead).

Modèles : OLS, Ridge, Lasso, LightGBM.

Pipeline générique
------------------
    >>> from src.models_classical import (
    ...     prepare_supervised_dataset, train_models, predict_oos,
    ... )
    >>> X_train, y_train, X_oos, y_oos, feat_cols = prepare_supervised_dataset(
    ...     is_df, oos_df, lookbacks=[20, 78, 390], alpha=1.0,
    ... )
    >>> models = train_models(X_train, y_train)
    >>> preds = predict_oos(models, X_oos)

Toutes les prédictions sont indexées sur le timestamp et alignées avec
les bars OHLCV pour pouvoir être utilisées par MLPredictionStrategy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from src.features import build_feature_matrix


# =============================================================================
# Dataset preparation
# =============================================================================
@dataclass
class DatasetSpec:
    """Configuration de la cible et des features."""
    lookbacks: list[int]
    alpha: float = 1.0
    feature_cols: list[str] | None = None
    target_col: str = "delta_t"


def _default_feature_cols(lookbacks: list[int]) -> list[str]:
    """Sélection des colonnes utilisées par défaut comme features.
    Choix pragmatique : t-stat et signal pour chaque lookback,
    plus RSI et MACD pour capturer dynamique court terme."""
    cols = []
    for ell in lookbacks:
        cols.extend([f"tstat_{ell}", f"signal_{ell}", f"vol_{ell}"])
    cols.extend(["rsi", "macd", "macd_signal", "macd_hist", "r_log"])
    return cols


def prepare_supervised_dataset(
    is_df: pd.DataFrame,
    oos_df: pd.DataFrame,
    lookbacks: list[int] = (20, 78, 390),
    alpha: float = 1.0,
):
    """Construit (X_train, y_train, X_oos, y_oos, feature_columns).

    Pour éviter tout lookahead :
        - On calcule les features sur is_df SEULEMENT pour le training.
        - Pour l'OOS on construit un DataFrame combiné [is_df, oos_df]
          et on extrait les features OOS, qui peuvent légitimement
          utiliser les bars passés de l'IS comme contexte.
        - La cible y_t est `delta_t.shift(-1)` (Δ_{t+1}), donc l'index
          est strictement passé pour X_t.

    Returns
    -------
    X_train, X_oos : pd.DataFrame indexed by timestamp
    y_train, y_oos : pd.Series
    feature_cols : list[str]
    """
    lookbacks = list(lookbacks)
    feature_cols = _default_feature_cols(lookbacks)

    # IS : feature matrix sur is_df SEUL (training data only)
    feat_is = build_feature_matrix(is_df, lookbacks=lookbacks, alpha=alpha)
    feat_is["target"] = feat_is["delta_t"].shift(-1)
    feat_is = feat_is.dropna()
    X_train = feat_is[feature_cols]
    y_train = feat_is["target"]

    # OOS : on construit la matrice sur [IS + OOS] pour éviter les NaN
    # de warmup au début de l'OOS (utilisation légitime du passé).
    combined = pd.concat([is_df, oos_df]).sort_index()
    feat_full = build_feature_matrix(combined, lookbacks=lookbacks, alpha=alpha)
    feat_full["target"] = feat_full["delta_t"].shift(-1)
    feat_oos = feat_full.loc[oos_df.index].dropna()
    X_oos = feat_oos[feature_cols]
    y_oos = feat_oos["target"]

    return X_train, y_train, X_oos, y_oos, feature_cols


# =============================================================================
# Models
# =============================================================================
@dataclass
class TrainedModel:
    name: str
    model: Any
    scaler: StandardScaler


def train_ols(X: pd.DataFrame, y: pd.Series) -> TrainedModel:
    sc = StandardScaler().fit(X.values)
    m = LinearRegression().fit(sc.transform(X.values), y.values)
    return TrainedModel("OLS", m, sc)


def train_ridge(X: pd.DataFrame, y: pd.Series, alpha: float = 1.0) -> TrainedModel:
    sc = StandardScaler().fit(X.values)
    m = Ridge(alpha=alpha).fit(sc.transform(X.values), y.values)
    return TrainedModel("Ridge", m, sc)


def train_lasso(X: pd.DataFrame, y: pd.Series, alpha: float = 1e-4) -> TrainedModel:
    sc = StandardScaler().fit(X.values)
    m = Lasso(alpha=alpha, max_iter=10_000).fit(sc.transform(X.values), y.values)
    return TrainedModel("Lasso", m, sc)


def train_lightgbm(
    X: pd.DataFrame, y: pd.Series,
    num_leaves: int = 31, n_estimators: int = 200, learning_rate: float = 0.05,
) -> TrainedModel:
    if not HAS_LIGHTGBM:
        raise ImportError("LightGBM not installed")
    sc = StandardScaler().fit(X.values)
    m = lgb.LGBMRegressor(
        num_leaves=num_leaves, n_estimators=n_estimators,
        learning_rate=learning_rate, verbosity=-1, random_state=42,
        n_jobs=1,
    ).fit(sc.transform(X.values), y.values)
    return TrainedModel("LightGBM", m, sc)


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict[str, TrainedModel]:
    """Entraîne les 4 benchmarks classiques."""
    models = {
        "OLS": train_ols(X_train, y_train),
        "Ridge": train_ridge(X_train, y_train, alpha=1.0),
        "Lasso": train_lasso(X_train, y_train, alpha=1e-4),
    }
    if HAS_LIGHTGBM:
        models["LightGBM"] = train_lightgbm(X_train, y_train)
    return models


def predict(model: TrainedModel, X: pd.DataFrame) -> pd.Series:
    return pd.Series(
        model.model.predict(model.scaler.transform(X.values)),
        index=X.index, name=f"pred_{model.name}",
    )


def predict_all(
    models: dict[str, TrainedModel], X: pd.DataFrame,
) -> pd.DataFrame:
    return pd.concat([predict(m, X) for m in models.values()], axis=1)


# =============================================================================
# Evaluation helpers
# =============================================================================
def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """RMSE, MAE, R², directional accuracy."""
    err = y_true - y_pred
    rmse = float(np.sqrt((err ** 2).mean()))
    mae = float(err.abs().mean())
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    da = float(((np.sign(y_true) == np.sign(y_pred)) & (y_true != 0)).mean())
    return {"RMSE": rmse, "MAE": mae, "R2": r2, "DirAcc": da}
