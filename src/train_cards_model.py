"""
Modelo de cartões para partidas das ligas europeias (Team Cards System).

Sub-modelos:
  A) XGBRegressor (count:poisson) — total ponderado esperado (amarelo=1, vermelho=2)
  B) XGBClassifier + calibração isotônica — Over 3.5 cartões totais
  C) XGBClassifier + calibração isotônica — Over 4.5 cartões totais

Nota: sem dados de árbitro (não disponível no football-data.co.uk).
      league_avg_cards e Elo compensam parcialmente esse sinal.

Salva em:
  models/cards_xgb.pkl      — dict {"regressor", "over_3_5", "over_4_5"}
  models/cards_features.pkl — {"feature_cols", "encoders"}

Uso:
    python src/train_cards_model.py
    python src/train_cards_model.py --leagues E0 D1 SP1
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
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_data
from feature_engineering import build_cards_feature_matrix

warnings.filterwarnings("ignore")

MODELS_DIR    = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
CARDS_PATH    = MODELS_DIR / "cards_xgb.pkl"
FEATURES_PATH = MODELS_DIR / "cards_features.pkl"

_REG_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
)
_CLF_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
)


def _build_reg_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBRegressor(
            **_REG_PARAMS,
            objective="count:poisson",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def _build_clf_pipeline():
    base = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBClassifier(
            **_CLF_PARAMS,
            objective="binary:logistic",
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        )),
    ])
    return CalibratedClassifierCV(base, method="isotonic", cv=3)


def train_regressor(X: pd.DataFrame, y: pd.Series, n_splits=5):
    valid = y.notna()
    Xv, yv = X[valid].reset_index(drop=True), y[valid].reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes = []
    print("\n[Cards Regressor] Validação cruzada temporal:")
    for fold, (tr, te) in enumerate(tscv.split(Xv), 1):
        pipe = _build_reg_pipeline()
        pipe.fit(Xv.iloc[tr], yv.iloc[tr])
        preds = pipe.predict(Xv.iloc[te])
        mae = mean_absolute_error(yv.iloc[te], preds)
        maes.append(mae)
        print(f"  Fold {fold}: MAE={mae:.3f}")
    print(f"  Média MAE: {np.mean(maes):.3f}")

    final = _build_reg_pipeline()
    final.fit(Xv, yv)
    return final


def train_classifier(X: pd.DataFrame, y: pd.Series, label: str, n_splits=5):
    valid = y.notna()
    Xv, yv = X[valid].reset_index(drop=True), y[valid].reset_index(drop=True)

    pos_rate = float(yv.mean())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    aucs = []
    print(f"\n[Cards Classifier — {label}] Taxa positiva: {pos_rate:.1%}")
    for fold, (tr, te) in enumerate(tscv.split(Xv), 1):
        if yv.iloc[te].nunique() < 2:
            continue
        pipe = _build_clf_pipeline()
        pipe.fit(Xv.iloc[tr], yv.iloc[tr])
        proba = pipe.predict_proba(Xv.iloc[te])[:, 1]
        auc = roc_auc_score(yv.iloc[te], proba)
        aucs.append(auc)
        print(f"  Fold {fold}: AUC={auc:.3f}")
    if aucs:
        print(f"  Média AUC: {np.mean(aucs):.3f}")

    final = _build_clf_pipeline()
    final.fit(Xv, yv)
    return final


def train(save: bool = True, leagues: list = None):
    print("Carregando dados...")
    df = load_data(leagues=leagues)

    print("\nConstruindo features de cartões...")
    X, y_total_w, y_over35, y_over45, feature_cols, encoders, df_cards = build_cards_feature_matrix(df)
    print(f"\nPartidas com dados de cartões: {len(df_cards)}")
    print(f"Features: {len(feature_cols)}")

    reg_model  = train_regressor(X, y_total_w)
    clf_over35 = train_classifier(X, y_over35, "Over 3.5")
    clf_over45 = train_classifier(X, y_over45, "Over 4.5")

    models = {
        "regressor": reg_model,
        "over_3_5":  clf_over35,
        "over_4_5":  clf_over45,
    }

    if save:
        joblib.dump(models,   CARDS_PATH)
        joblib.dump({"feature_cols": feature_cols, "encoders": encoders}, FEATURES_PATH)
        print(f"\nModelos salvos em {MODELS_DIR}")

    return models, feature_cols, encoders


def load_models():
    models   = joblib.load(CARDS_PATH)
    meta     = joblib.load(FEATURES_PATH)
    return models, meta["feature_cols"], meta.get("encoders", {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelo de cartões (Team Cards System)")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 D1 SP1). Padrão: todas.")
    args = parser.parse_args()
    train(save=True, leagues=args.leagues)
