"""
Optuna hyperparameter tuning para os modelos de resultado e gols das ligas europeias.

Uso:
    python src/tune_models.py                        # ambos, 50 trials cada
    python src/tune_models.py --model result
    python src/tune_models.py --model goals
    python src/tune_models.py --trials 100 --timeout 3600
    python src/tune_models.py --leagues E0 D1        # filtrar ligas

Salva em models/best_params_result.json e models/best_params_goals.json.
Os scripts de treino carregam esses params automaticamente.
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, str(Path(__file__).parent))
from data_loader import load_data
from feature_engineering import build_feature_matrix

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODELS_DIR         = Path(__file__).parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)
BEST_PARAMS_RESULT = MODELS_DIR / "best_params_result.json"
BEST_PARAMS_GOALS  = MODELS_DIR / "best_params_goals.json"

N_CV_SPLITS = 3


def _brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean([
        brier_score_loss((y_true == c).astype(int), probs[:, c])
        for c in range(probs.shape[1])
    ]))


def _suggest_xgb_params(trial: optuna.Trial) -> dict:
    return {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 800),
        "max_depth":        trial.suggest_int("max_depth", 3, 8),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma":            trial.suggest_float("gamma", 0.0, 2.0),
        "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 2.0),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 3.0),
    }


def _make_pipeline(model) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   model),
    ])


def tune_result(X: pd.DataFrame, y: pd.Series, n_trials: int, timeout: int) -> dict:
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_xgb_params(trial)
        pipe   = _make_pipeline(XGBClassifier(
            **params,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        ))
        scores = []
        for fold, (tr, te) in enumerate(tscv.split(X)):
            pipe.fit(X.iloc[tr], y.iloc[tr])
            probs = pipe.predict_proba(X.iloc[te])
            scores.append(_brier_multiclass(y.iloc[te].values, probs))
            trial.report(np.mean(scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    print(f"\n[Resultado] Iniciando {n_trials} trials (timeout={timeout}s)...")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    best = study.best_trial
    print(f"[Resultado] Melhor Brier Score: {best.value:.4f} | Params: {best.params}")
    return best.params


def tune_goals(X: pd.DataFrame, y: pd.Series, n_trials: int, timeout: int) -> dict:
    valid = y.notna()
    X_g   = X[valid].reset_index(drop=True)
    y_g   = y[valid].reset_index(drop=True)
    tscv  = TimeSeriesSplit(n_splits=N_CV_SPLITS)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_xgb_params(trial)
        pipe   = _make_pipeline(XGBRegressor(
            **params,
            objective="count:poisson",
            random_state=42,
            n_jobs=-1,
        ))
        scores = []
        for fold, (tr, te) in enumerate(tscv.split(X_g)):
            pipe.fit(X_g.iloc[tr], y_g.iloc[tr])
            preds = pipe.predict(X_g.iloc[te])
            scores.append(mean_absolute_error(y_g.iloc[te], preds))
            trial.report(np.mean(scores), fold)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    print(f"\n[Gols] Iniciando {n_trials} trials (timeout={timeout}s)...")
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=True)
    best = study.best_trial
    print(f"[Gols] Melhor MAE: {best.value:.4f} | Params: {best.params}")
    return best.params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   choices=["result", "goals", "both"], default="both")
    parser.add_argument("--trials",  type=int, default=50)
    parser.add_argument("--timeout", type=int, default=1800,
                        help="Timeout em segundos por estudo (padrão: 30 min)")
    parser.add_argument("--leagues", nargs="*", default=None,
                        help="Códigos de liga (ex: E0 D1 SP1). Padrão: todas.")
    args = parser.parse_args()

    print("Carregando dados e construindo features...")
    df = load_data(leagues=args.leagues)
    X, y_result, y_goals, _, _, _ = build_feature_matrix(df)

    valid_r = y_result.notna()
    X_r     = X[valid_r].reset_index(drop=True)
    y_r     = y_result[valid_r].astype(int).reset_index(drop=True)

    if args.model in ("result", "both"):
        best_result = tune_result(X_r, y_r, args.trials, args.timeout)
        BEST_PARAMS_RESULT.write_text(json.dumps(best_result, indent=2))
        print(f"Params salvos em {BEST_PARAMS_RESULT}")

    if args.model in ("goals", "both"):
        best_goals = tune_goals(X, y_goals, args.trials, args.timeout)
        BEST_PARAMS_GOALS.write_text(json.dumps(best_goals, indent=2))
        print(f"Params salvos em {BEST_PARAMS_GOALS}")

    print("\nTuning concluído. Execute agora:")
    print("  python src/train_result_model.py")
    print("  python src/train_goals_model.py")


if __name__ == "__main__":
    main()
