"""
Modelo: Vitória ou Empate (Dupla Chance) do Favorito.

Treina um classificador binário para prever se o favorito (menor odd)
evitará a derrota (W ou D).

Pipeline:
  1. Feature engineering completo
  2. Identificação do favorito por odds de mercado (AvgCH vs AvgCA)
  3. Alvo binário: Favorito evitou derrota? (1=Sim, 0=Não)
  4. XGBClassifier (binary:logistic)
  5. Calibração isotônica

Salva modelo em models/favorite_model.pkl

Uso:
    python src/train_favorite_model.py
    python src/train_favorite_model.py --leagues E0 SP1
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
MODEL_PATH   = MODELS_DIR / "favorite_model.pkl"
FEATURE_PATH = MODELS_DIR / "favorite_features.pkl"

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


def identify_favorite_and_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Identifica o favorito e define o alvo binário.
    1 = Favorito ganhou ou empatou (DC).
    0 = Favorito perdeu.
    """
    df = df.dropna(subset=["AvgCH", "AvgCD", "AvgCA", "ResultCode"]).copy()

    targets          = []
    is_home_favorite = []

    for _, row in df.iterrows():
        h, a, res = row["AvgCH"], row["AvgCA"], row["ResultCode"]
        if h <= a:
            is_home_favorite.append(1)
            targets.append(1 if res in [0, 1] else 0)
        else:
            is_home_favorite.append(0)
            targets.append(1 if res in [2, 1] else 0)

    df["target"]          = targets
    df["is_home_favorite"] = is_home_favorite
    return df


def train(save: bool = True, leagues: list = None):
    print("Carregando dados...")
    df_raw = load_data(leagues=leagues)

    print("Identificando favoritos e preparando alvo binário...")
    df_fav = identify_favorite_and_target(df_raw)

    print("Construindo features...")
    X_full, _, _, feature_cols, encoders, _ = build_feature_matrix(df_raw)

    X = X_full.loc[df_fav.index].reset_index(drop=True)
    y = df_fav["target"].reset_index(drop=True)

    X["is_home_favorite"] = df_fav["is_home_favorite"].values
    feature_cols          = feature_cols + ["is_home_favorite"]

    print(f"\nDataset: {len(X)} partidas, {X.shape[1]} features")
    print(f"Distribuição do Alvo (Favorito DC):")
    print(y.value_counts(normalize=True).map(lambda x: f"{x*100:.1f}%"))

    tscv         = TimeSeriesSplit(n_splits=N_SPLITS)
    brier_scores = []
    auc_scores   = []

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

    print(f"\nMédia Brier Score: {np.mean(brier_scores):.4f}")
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
    parser = argparse.ArgumentParser(description="Treina modelo de Dupla Chance do Favorito")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 D1 SP1). Padrão: todas.")
    args = parser.parse_args()
    train(save=True, leagues=args.leagues)
