"""
Modelo 1: Classificação W/D/L para partidas das ligas europeias.

Pipeline:
  1. Feature engineering completo
  2. Imputação de NaN com mediana
  3. XGBClassifier com objetivo multi:softprob
  4. Calibração isotônica de probabilidades
  5. Validação com TimeSeriesSplit (sem data leakage)
  6. Saída: probabilidades calibradas → odds decimais

Salva modelo em models/result_model.pkl

Uso:
    python src/train_result_model.py
    python src/train_result_model.py --leagues E0 D1 SP1   # filtrar ligas
"""

import sys
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_data
from feature_engineering import build_feature_matrix

warnings.filterwarnings("ignore")

import json

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH       = MODELS_DIR / "result_model.pkl"
FEATURE_PATH     = MODELS_DIR / "result_features.pkl"
BEST_PARAMS_PATH = MODELS_DIR / "best_params_result.json"

N_SPLITS = 5

_DEFAULT_PARAMS = dict(
    n_estimators=500, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
)


def build_pipeline() -> Pipeline:
    params = json.loads(BEST_PARAMS_PATH.read_text()) if BEST_PARAMS_PATH.exists() else _DEFAULT_PARAMS
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBClassifier(
            **params,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )),
    ])


def brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    n_classes = probs.shape[1]
    scores = []
    for c in range(n_classes):
        y_bin = (y_true == c).astype(int)
        scores.append(brier_score_loss(y_bin, probs[:, c]))
    return float(np.mean(scores))


def market_brier_benchmark(y_true: np.ndarray, df_subset: pd.DataFrame) -> float:
    h = pd.to_numeric(df_subset["AvgCH"], errors="coerce")
    d = pd.to_numeric(df_subset["AvgCD"], errors="coerce")
    a = pd.to_numeric(df_subset["AvgCA"], errors="coerce")
    valid_mask = (h > 0) & (d > 0) & (a > 0)
    if not valid_mask.any():
        return 0.25
    y_true_v = y_true[valid_mask]
    probs = np.column_stack([
        1 / h[valid_mask].values,
        1 / d[valid_mask].values,
        1 / a[valid_mask].values,
    ])
    probs = probs / probs.sum(axis=1, keepdims=True)
    return brier_multiclass(y_true_v, probs)


def evaluate_fold(fold: int, y_true, probs, df_test):
    y_pred = probs.argmax(axis=1)
    acc    = accuracy_score(y_true, y_pred)
    ll     = log_loss(y_true, probs, labels=[0, 1, 2])
    bs     = brier_multiclass(y_true, probs)
    roc    = roc_auc_score(
        pd.get_dummies(y_true).values, probs, multi_class="ovr", average="macro"
    )
    market_bs = market_brier_benchmark(y_true.values, df_test)
    print(f"  Fold {fold}: Acc={acc:.3f} | LogLoss={ll:.4f} | "
          f"BrierScore={bs:.4f} (mercado={market_bs:.4f}) | ROC-AUC={roc:.3f}")
    return bs, market_bs


def train(save: bool = True, leagues: list = None):
    print("Carregando dados...")
    df = load_data(leagues=leagues)

    print("Construindo features...")
    X, y_result, _, feature_cols, encoders, df_feat = build_feature_matrix(df)

    valid   = y_result.notna()
    X       = X[valid]
    y       = y_result[valid].astype(int)
    df_feat = df_feat[valid].reset_index(drop=True)
    X       = X.reset_index(drop=True)
    y       = y.reset_index(drop=True)

    print(f"\nDataset: {len(X)} partidas, {X.shape[1]} features")
    print(f"Distribuição: {y.value_counts().to_dict()}\n")

    tscv = TimeSeriesSplit(n_splits=N_SPLITS)
    brier_scores, market_scores = [], []

    print("Validação cruzada temporal:")
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        df_te      = df_feat.iloc[test_idx]

        pipe  = build_pipeline()
        calib = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
        calib.fit(X_tr, y_tr)

        probs = calib.predict_proba(X_te)
        bs, mbs = evaluate_fold(fold, y_te, probs, df_te)
        brier_scores.append(bs)
        market_scores.append(mbs)

    print(f"\nMédia Brier Score — Modelo: {np.mean(brier_scores):.4f} | "
          f"Mercado: {np.mean(market_scores):.4f}")
    improvement = (np.mean(market_scores) - np.mean(brier_scores)) / np.mean(market_scores) * 100
    if improvement > 0:
        print(f"Modelo {improvement:.1f}% melhor que o mercado no Brier Score.")
    else:
        print(f"Mercado {-improvement:.1f}% melhor que o modelo no Brier Score.")

    print("\nTreinando modelo final em todos os dados...")
    final_pipe  = build_pipeline()
    final_model = CalibratedClassifierCV(final_pipe, method="isotonic", cv=5)
    final_model.fit(X, y)

    if save:
        joblib.dump(final_model, MODEL_PATH)
        joblib.dump({"feature_cols": feature_cols, "encoders": encoders}, FEATURE_PATH)
        print(f"Modelo salvo em {MODEL_PATH}")

    return final_model, feature_cols, encoders


def load_model():
    model = joblib.load(MODEL_PATH)
    meta  = joblib.load(FEATURE_PATH)
    encoders = meta.get("encoders", {"team": meta.get("label_encoder")})
    return model, meta["feature_cols"], encoders


def predict_result(X_row: pd.DataFrame, model=None, feature_cols=None):
    if model is None:
        model, feature_cols, _ = load_model()
    probs = model.predict_proba(X_row[feature_cols])[0]
    return {
        "prob_home_win": round(float(probs[0]), 4),
        "prob_draw":     round(float(probs[1]), 4),
        "prob_away_win": round(float(probs[2]), 4),
        "odd_home_win":  round(1 / float(probs[0]), 2) if probs[0] > 0 else None,
        "odd_draw":      round(1 / float(probs[1]), 2) if probs[1] > 0 else None,
        "odd_away_win":  round(1 / float(probs[2]), 2) if probs[2] > 0 else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelo de resultado W/D/L")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 D1 SP1). Padrão: todas.")
    args = parser.parse_args()
    train(save=True, leagues=args.leagues)
