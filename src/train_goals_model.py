"""
Modelo 2: Previsão de gols para partidas das ligas europeias.

Dois sub-modelos:
  A) XGBRegressor com objective='count:poisson' (XGBoost Poisson)
  B) Poisson Bivariado (Dixon-Coles simplificado)
     - Parâmetros: força de ataque/defesa por time + fator de campo
     - Otimizado por MLE com scipy.optimize

Saída:
  - Gols esperados: home_goals, away_goals, total_goals
  - Probabilidade Over/Under 2.5
  - Distribuição completa de placar P(X-Y) para X,Y in 0..5

Salva modelos em models/goals_xgb.pkl e models/goals_poisson.pkl

Uso:
    python src/train_goals_model.py
    python src/train_goals_model.py --leagues E0 D1   # filtrar ligas
"""

import sys
import argparse
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_data
from feature_engineering import build_feature_matrix

warnings.filterwarnings("ignore")

import json

MODELS_DIR = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
XGB_PATH         = MODELS_DIR / "goals_xgb.pkl"
POISSON_PATH     = MODELS_DIR / "goals_poisson.pkl"
FEATURE_PATH     = MODELS_DIR / "goals_features.pkl"
BEST_PARAMS_PATH = MODELS_DIR / "best_params_goals.json"

MAX_GOALS = 6

_DEFAULT_PARAMS = dict(
    n_estimators=400, learning_rate=0.05, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
)


# ---------------------------------------------------------------------------
# Modelo A — XGBoost Poisson
# ---------------------------------------------------------------------------

def build_xgb_goals_pipeline() -> Pipeline:
    params = json.loads(BEST_PARAMS_PATH.read_text()) if BEST_PARAMS_PATH.exists() else _DEFAULT_PARAMS
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   XGBRegressor(
            **params,
            objective="count:poisson",
            random_state=42,
            n_jobs=-1,
        )),
    ])


def train_xgb_goals(X: pd.DataFrame, y: pd.Series, feature_cols: list, n_splits=5):
    valid = y.notna()
    X_g   = X[valid].reset_index(drop=True)
    y_g   = y[valid].reset_index(drop=True)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes, rmses = [], []

    print("\n[XGBoost Poisson] Validação cruzada temporal:")
    for fold, (tr, te) in enumerate(tscv.split(X_g), 1):
        pipe = build_xgb_goals_pipeline()
        pipe.fit(X_g.iloc[tr], y_g.iloc[tr])
        preds = pipe.predict(X_g.iloc[te])
        mae   = mean_absolute_error(y_g.iloc[te], preds)
        rmse  = mean_squared_error(y_g.iloc[te], preds) ** 0.5
        maes.append(mae)
        rmses.append(rmse)
        print(f"  Fold {fold}: MAE={mae:.3f} | RMSE={rmse:.3f}")

    print(f"  Média: MAE={np.mean(maes):.3f} | RMSE={np.mean(rmses):.3f}")

    print("\nTreinando modelo final em todos os dados com gols...")
    final = build_xgb_goals_pipeline()
    final.fit(X_g, y_g)
    return final


# ---------------------------------------------------------------------------
# Modelo B — Poisson Bivariado (Dixon-Coles simplificado)
# ---------------------------------------------------------------------------

class PoissonBivariate:
    """
    Modela gols home/away como Poisson independentes com parâmetros por time.

    lambda_home = exp(attack_home - defense_away + home_adv)
    lambda_away = exp(attack_away - defense_home)

    Restrição: media(attack) = 0 (identificabilidade)
    """

    def __init__(self):
        self.teams_    = None
        self.home_adv_ = None
        self.attack_   = None
        self.defense_  = None

    def _neg_log_likelihood(self, params, home_teams, away_teams, home_goals, away_goals, n_teams):
        home_adv = params[0]
        attack   = params[1: n_teams + 1]
        defense  = params[n_teams + 1:]

        home_idx = np.array([self.team_idx_[t] for t in home_teams])
        away_idx = np.array([self.team_idx_[t] for t in away_teams])

        lambda_h = np.exp(attack[home_idx] - defense[away_idx] + home_adv)
        lambda_a = np.exp(attack[away_idx] - defense[home_idx])

        ll = (
            poisson.logpmf(home_goals, lambda_h) +
            poisson.logpmf(away_goals, lambda_a)
        )
        return -np.sum(ll)

    def fit(self, df: pd.DataFrame, callback=None):
        valid  = df["HG"].notna() & df["AG"].notna()
        df_fit = df[valid].copy()

        self.teams_    = sorted(set(df_fit["Home"].unique()) | set(df_fit["Away"].unique()))
        self.team_idx_ = {t: i for i, t in enumerate(self.teams_)}
        n = len(self.teams_)

        home_teams = df_fit["Home"].values
        away_teams = df_fit["Away"].values
        home_goals = df_fit["HG"].astype(int).values
        away_goals = df_fit["AG"].astype(int).values

        x0 = np.concatenate([[0.3], np.zeros(n), np.zeros(n)])

        result = minimize(
            self._neg_log_likelihood,
            x0,
            args=(home_teams, away_teams, home_goals, away_goals, n),
            method="L-BFGS-B",
            callback=callback,
            options={"maxiter": 2000, "ftol": 1e-9, "gtol": 1e-6},
        )

        # post-normalização: mean(attack) = 0 sem constraint explícita
        raw_attack  = result.x[1: n + 1]
        raw_defense = result.x[n + 1:]
        mean_att    = np.mean(raw_attack)

        self.home_adv_ = float(result.x[0])
        self.attack_   = dict(zip(self.teams_, raw_attack - mean_att))
        self.defense_  = dict(zip(self.teams_, raw_defense + mean_att))
        return self

    def predict_lambdas(self, home: str, away: str):
        if home not in self.attack_:
            raise ValueError(f"Time '{home}' não visto no treino.")
        if away not in self.attack_:
            raise ValueError(f"Time '{away}' não visto no treino.")
        lambda_h = np.exp(self.attack_[home] - self.defense_[away] + self.home_adv_)
        lambda_a = np.exp(self.attack_[away] - self.defense_[home])
        return float(lambda_h), float(lambda_a)

    def predict_score_distribution(self, home: str, away: str, max_goals: int = MAX_GOALS):
        lh, la = self.predict_lambdas(home, away)
        g      = np.arange(max_goals + 1)
        probs  = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
        return probs, lh, la

    def predict_result_probs(self, home: str, away: str):
        dist, lh, la = self.predict_score_distribution(home, away)
        p_home = float(np.sum(np.tril(dist, -1)))
        p_draw = float(np.sum(np.diag(dist)))
        p_away = float(np.sum(np.triu(dist, 1)))
        return p_home, p_draw, p_away

    def over_under_prob(self, home: str, away: str, line: float = 2.5):
        dist, _, _ = self.predict_score_distribution(home, away, max_goals=MAX_GOALS)
        i, j = np.mgrid[0:MAX_GOALS + 1, 0:MAX_GOALS + 1]
        mask = (i + j) > line
        return float(dist[mask].sum()), float(dist[~mask].sum())


def evaluate_poisson_model(model: PoissonBivariate, df: pd.DataFrame):
    valid  = df["HG"].notna() & df["AG"].notna()
    df_ev  = df[valid].copy()

    total_pred, total_true, over_correct = [], [], 0

    for _, row in df_ev.iterrows():
        try:
            lh, la = model.predict_lambdas(row["Home"], row["Away"])
        except ValueError:
            continue
        pred_total = lh + la
        true_total = row["HG"] + row["AG"]
        total_pred.append(pred_total)
        total_true.append(true_total)
        if (pred_total > 2.5) == (true_total > 2.5):
            over_correct += 1

    mae  = mean_absolute_error(total_true, total_pred)
    rmse = mean_squared_error(total_true, total_pred) ** 0.5
    ou_acc = over_correct / len(total_true)
    print(f"[Poisson Bivariado] MAE={mae:.3f} | RMSE={rmse:.3f} | O/U 2.5 Acc={ou_acc:.3f}")
    return mae, rmse


def train(save: bool = True, leagues: list = None):
    print("Carregando dados...")
    df = load_data(leagues=leagues)

    print("Construindo features...")
    X, y_result, y_goals, feature_cols, encoders, df_feat = build_feature_matrix(df)

    xgb_model = train_xgb_goals(X, y_goals, feature_cols)

    print("\n[Poisson Bivariado] Treinando por liga (L-BFGS-B)...")
    league_list   = sorted(df_feat["League"].dropna().unique())
    poisson_models = {}

    with tqdm(league_list, desc="Poisson", unit="liga") as pbar:
        for league in pbar:
            df_league = df_feat[df_feat["League"] == league].copy()
            n_games = int(df_league["HG"].notna().sum())
            n_teams = len(set(df_league["Home"].dropna()) | set(df_league["Away"].dropna()))
            pbar.set_postfix(liga=league, jogos=n_games, times=n_teams, iter=0)

            def _make_cb(pb, lg):
                it = [0]
                def _cb(xk):
                    it[0] += 1
                    pb.set_postfix(liga=lg, iter=it[0])
                return _cb

            pm = PoissonBivariate()
            pm.fit(df_league, callback=_make_cb(pbar, league))
            poisson_models[league] = pm
            evaluate_poisson_model(pm, df_league)

    if save:
        joblib.dump(xgb_model,      XGB_PATH)
        joblib.dump(poisson_models, POISSON_PATH)
        joblib.dump({"feature_cols": feature_cols, "encoders": encoders}, FEATURE_PATH)
        print(f"\nModelos salvos em {MODELS_DIR}")

    return xgb_model, poisson_models, feature_cols, encoders


def load_models():
    xgb     = joblib.load(XGB_PATH)
    poisson = joblib.load(POISSON_PATH)
    meta    = joblib.load(FEATURE_PATH)
    encoders = meta.get("encoders", {"team": meta.get("label_encoder")})
    return xgb, poisson, meta["feature_cols"], encoders


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Treina modelos de gols (XGBoost + Poisson)")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 D1 SP1). Padrão: todas.")
    args = parser.parse_args()
    train(save=True, leagues=args.leagues)
