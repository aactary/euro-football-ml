"""
Modelo: Dupla Chance do Mandante (Home Win or Draw).

Treina um classificador binário para prever se o mandante evitará a derrota (W ou D),
independentemente de ser o favorito.

Pipeline:
  1. Feature engineering completo
  2. Alvo binário: Mandante evitou derrota? (1=Sim, 0=Não)
  3. XGBClassifier (binary:logistic)
  4. Calibração isotônica

Salva modelo em models/home_dc_model.pkl

Uso:
    python src/train_home_dc_model.py
    python src/train_home_dc_model.py --leagues E0 F1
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
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_data
from feature_engineering import build_feature_matrix

warnings.filterwarnings("ignore")

MODELS_DIR   = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
MODEL_PATH   = MODELS_DIR / "home_dc_model.pkl"
FEATURE_PATH = MODELS_DIR / "home_dc_features.pkl"

N_SPLITS = 5

_DEFAULT_PARAMS = dict(
    n_estimators=300, learning_rate=0.03, max_depth=4,
    subsample=0.7, colsample_bytree=0.7, min_child_weight=4,
)


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBClassifier(
            **_DEFAULT_PARAMS,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def train(save: bool = True, leagues: list = None):
    print("Carregando dados...")
    df_raw = load_data(leagues=leagues)

    print("Preparando alvo binário e filtrando jogos com odds...")
    df_clean = df_raw.dropna(subset=["AvgCH", "AvgCD", "AvgCA", "ResultCode"]).copy()
    y = (df_clean["ResultCode"].isin([0, 1])).astype(int)

    print("Construindo features...")
    X_full, _, _, feature_cols, encoders, _ = build_feature_matrix(df_raw)

    X = X_full.loc[df_clean.index].reset_index(drop=True)
    y = y.reset_index(drop=True)

    required_odds = ["imp_prob_h", "imp_prob_d", "imp_prob_a"]
    for col in required_odds:
        if col not in X.columns:
            if col == "imp_prob_h": X[col] = 1.0 / df_clean["AvgCH"].values
            if col == "imp_prob_d": X[col] = 1.0 / df_clean["AvgCD"].values
            if col == "imp_prob_a": X[col] = 1.0 / df_clean["AvgCA"].values
    if "imp_prob_h" not in feature_cols:
        feature_cols = feature_cols + required_odds

    print(f"\nDataset: {len(X)} partidas, {len(feature_cols)} features")
    print(f"Distribuição do Alvo (Mandante DC):")
    print(y.value_counts(normalize=True).map(lambda x: f"{x*100:.1f}%"))

    tscv        = TimeSeriesSplit(n_splits=N_SPLITS)
    brier_scores = []
    auc_scores   = []
    acc_scores   = []

    print("\nValidação cruzada temporal:")
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        pipe  = build_pipeline()
        calib = CalibratedClassifierCV(pipe, method="isotonic", cv=3)
        calib.fit(X_tr, y_tr)

        probs  = calib.predict_proba(X_te)[:, 1]
        y_pred = (probs > 0.5).astype(int)

        acc = accuracy_score(y_te, y_pred)
        bs  = brier_score_loss(y_te, probs)
        auc = roc_auc_score(y_te, probs)

        print(f"  Fold {fold}: Acc={acc:.3f} | Brier={bs:.4f} | AUC={auc:.3f}")
        brier_scores.append(bs)
        auc_scores.append(auc)
        acc_scores.append(acc)

    print(f"\nMédia Acurácia:   {np.mean(acc_scores):.4f}")
    print(f"Média Brier Score: {np.mean(brier_scores):.4f}")
    print(f"Média AUC:         {np.mean(auc_scores):.4f}")

    print("\nTreinando modelo final...")
    final_pipe  = build_pipeline()
    final_model = CalibratedClassifierCV(final_pipe, method="isotonic", cv=5)
    final_model.fit(X, y)

    if save:
        joblib.dump(final_model, MODEL_PATH)
        joblib.dump({"feature_cols": feature_cols, "encoders": encoders}, FEATURE_PATH)
        print(f"Modelo salvo em {MODEL_PATH}")

    return final_model, feature_cols, encoders


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelo de Dupla Chance do Mandante")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 F1 SP1). Padrão: todas.")
    args = parser.parse_args()
    train(save=True, leagues=args.leagues)
