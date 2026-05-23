"""
Interface unificada de predição para partidas das ligas europeias.

Uso:
    python src/predict.py --home "Arsenal" --away "Chelsea" --league E0 --date 2026-05-20
    python src/predict.py --home "Real Madrid" --away "Barcelona" --league SP1 \
        --odds-h 2.10 --odds-d 3.40 --odds-a 3.20 \
        --odds-over25 1.85 --odds-under25 1.95

Ou como biblioteca:
    from predict import predict_match
    result = predict_match("Arsenal", "Chelsea", league="E0", date="2026-05-20")

Ligas disponíveis:
    E0  = England Premier League
    E1  = England Championship
    F1  = France Ligue 1
    D1  = Germany Bundesliga
    SP1 = Spain La Liga
"""

import argparse
import datetime
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

from train_goals_model import PoissonBivariate  # noqa: F401, E402 — necessário para joblib
from data_loader import LEAGUE_NAMES

EV_MIN_VALUE = 0.03   # EV mínimo (3%) para considerar aposta com valor


def _ev(prob: float, market_odd: float) -> float:
    """Retorna o Expected Value: (prob × odd) - 1."""
    return round(prob * market_odd - 1, 4)


def _value_tag(ev: float) -> str:
    if ev >= EV_MIN_VALUE:
        return f"[V] VALOR  (+{ev*100:.1f}%)"
    return f"[-] sem valor  ({ev*100:.1f}%)"


def _season_code(match_date: pd.Timestamp) -> str:
    year = match_date.year if match_date.month >= 7 else match_date.year - 1
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def _build_feature_row(
    home: str,
    away: str,
    date: str,
    league: str,
    df_history: pd.DataFrame,
    le: dict,
) -> pd.DataFrame:
    """
    Constrói a linha de features para a partida a prever.
    Retorna a linha completa (todas as colunas computadas);
    o chamador seleciona as colunas relevantes para cada modelo.
    """
    from feature_engineering import (
        compute_elo_ratings,
        compute_implied_odds_features,
        compute_csv_features,
        compute_context_features,
        compute_rolling_stats,
        compute_rolling_card_stats,
        compute_h2h_stats,
        compute_h2h_card_stats,
        compute_league_avg_cards,
        compute_season_position,
    )

    match_date = pd.Timestamp(date)
    season     = _season_code(match_date)

    new_row = pd.DataFrame([{
        "Date":        match_date,
        "Home":        home,
        "Away":        away,
        "Season":      season,
        "League":      league,
        "HG":          np.nan,
        "AG":          np.nan,
        "TotalGoals":  np.nan,
        "Res":         np.nan,
        "ResultCode":  np.nan,
        "AvgCH":       np.nan,
        "AvgCD":       np.nan,
        "AvgCA":       np.nan,
    }])

    combined = pd.concat([df_history, new_row], ignore_index=True)
    combined = combined.sort_values("Date").reset_index(drop=True)
    combined["League"] = combined["League"].fillna(league)

    import time
    
    print("  Elo ratings...")
    t = time.time()
    combined = compute_elo_ratings(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  Rolling stats...")
    t = time.time()
    combined = compute_rolling_stats(combined, windows=(5, 10))
    print(f"    Done: {time.time()-t:.2f}s")

    print("  Rolling card stats...")
    t = time.time()
    combined = compute_rolling_card_stats(combined, windows=(5, 10))
    print(f"    Done: {time.time()-t:.2f}s")

    print("  H2H stats...")
    t = time.time()
    combined = compute_h2h_stats(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  H2H card stats...")
    t = time.time()
    combined = compute_h2h_card_stats(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  League avg cards...")
    t = time.time()
    combined = compute_league_avg_cards(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  Season position...")
    t = time.time()
    combined = compute_season_position(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  Implied odds...")
    t = time.time()
    combined = compute_implied_odds_features(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    print("  CSV features...")
    t = time.time()
    combined = compute_csv_features(combined)
    print(f"    Done: {time.time()-t:.2f}s")

    le_team   = le.get("team")
    le_league = le.get("league")
    combined, _, _ = compute_context_features(combined, le_team=le_team, le_league=le_league)

    pred_mask = (
        (combined["Home"] == home) &
        (combined["Away"] == away) &
        (combined["Date"] == match_date)
    )
    return combined[pred_mask].iloc[[-1]].copy()


def _load_dc_models():
    """Carrega modelos dedicados de Dupla Chance (Home DC e Favorite DC)."""
    import joblib
    models_dir = Path(__file__).parent.parent / "models"
    home_dc_model    = joblib.load(models_dir / "home_dc_model.pkl")
    home_dc_features = joblib.load(models_dir / "home_dc_features.pkl")
    fav_model        = joblib.load(models_dir / "favorite_model.pkl")
    fav_features     = joblib.load(models_dir / "favorite_features.pkl")
    return home_dc_model, home_dc_features, fav_model, fav_features


def _dc_from_result_probs(p_h: float, p_d: float, p_a: float) -> dict:
    """Deriva probabilidades de Dupla Chance a partir das probs 1x2."""
    dc_1x = p_h + p_d
    dc_12 = p_h + p_a
    dc_x2 = p_d + p_a
    return {
        "prob_1x": round(dc_1x * 100, 1),
        "prob_12": round(dc_12 * 100, 1),
        "prob_x2": round(dc_x2 * 100, 1),
        "odd_fair_1x": round(1 / dc_1x, 2) if dc_1x > 0 else None,
        "odd_fair_12": round(1 / dc_12, 2) if dc_12 > 0 else None,
        "odd_fair_x2": round(1 / dc_x2, 2) if dc_x2 > 0 else None,
    }


def _market_dc_odds_from_1x2(
    odd_h: float, odd_d: float, odd_a: float
) -> tuple[float, float, float]:
    """
    Estima odds de mercado para Dupla Chance a partir das odds 1x2,
    normalizando pelo overround e aplicando margem proporcional.
    Retorna (odd_1x, odd_12, odd_x2).
    """
    p_h = 1.0 / odd_h
    p_d = 1.0 / odd_d
    p_a = 1.0 / odd_a
    total = p_h + p_d + p_a          # overround
    n_h = p_h / total                # prob normalizada
    n_d = p_d / total
    n_a = p_a / total

    dc_mkt_1x = (n_h + n_d) * total  # re-aplica margem
    dc_mkt_12 = (n_h + n_a) * total
    dc_mkt_x2 = (n_d + n_a) * total

    return (
        round(1.0 / dc_mkt_1x, 2),
        round(1.0 / dc_mkt_12, 2),
        round(1.0 / dc_mkt_x2, 2),
    )


def predict_match(
    home_team: str,
    away_team: str,
    league: str,
    date: str = None,
    use_poisson: bool = True,
    avg_odds_h: float = None,
    avg_odds_d: float = None,
    avg_odds_a: float = None,
    avg_odds_dc_1x: float = None,
    avg_odds_dc_12: float = None,
    avg_odds_dc_x2: float = None,
    avg_odds_over25: float = None,
    avg_odds_under25: float = None,
    avg_odds_over35_cards: float = None,
    avg_odds_under35_cards: float = None,
) -> dict:
    """
    Prevê resultado, gols e Dupla Chance. Calcula EV quando odds de mercado são fornecidas.

    Args:
        home_team / away_team: Nomes exatos dos times
        league:     Código da liga (E0, E1, F1, D1, SP1)
        date:       YYYY-MM-DD (padrão: hoje)
        use_poisson: Usar Poisson Bivariado (padrão: True)
        avg_odds_h/d/a:      Odds 1x2 do mercado
        avg_odds_dc_1x/12/x2: Odds Dupla Chance do mercado (opcional)
        avg_odds_over25 / avg_odds_under25: Odds Over/Under 2.5 do mercado (opcional)
        avg_odds_over35_cards / avg_odds_under35_cards: Odds Over/Under 3.5 cartões (opcional)

    Returns:
        dict completo com probabilidades, odds justas e análise de EV
    """
    from data_loader import load_data
    from train_result_model import load_model as load_result_model
    from train_goals_model import load_models as load_goals_models
    from feature_engineering import build_feature_matrix
    import joblib

    if date is None:
        date = datetime.date.today().isoformat()

    if league not in LEAGUE_NAMES:
        raise ValueError(f"Liga '{league}' desconhecida. Use: {list(LEAGUE_NAMES.keys())}")

    print("\nCarregando modelos e dados históricos...")
    df_history = load_data()

    result_model, feature_cols, le = load_result_model()
    xgb_goals, poisson_model, goals_feature_cols, _ = load_goals_models()
    home_dc_model, home_dc_features, fav_model, fav_features = _load_dc_models()

    known_teams = set(df_history["Home"].unique()) | set(df_history["Away"].unique())
    if home_team not in known_teams:
        raise ValueError(f"Time '{home_team}' não encontrado no histórico.")
    if away_team not in known_teams:
        raise ValueError(f"Time '{away_team}' não encontrado no histórico.")

    if avg_odds_h and avg_odds_d and avg_odds_a:
        df_history.loc[len(df_history)] = {
            "Date":   pd.Timestamp(date) - pd.Timedelta(seconds=1),
            "Home":   home_team,
            "Away":   away_team,
            "AvgCH":  avg_odds_h,
            "AvgCD":  avg_odds_d,
            "AvgCA":  avg_odds_a,
        }

    print("Calculando features...")
    full_row = _build_feature_row(home_team, away_team, date, league, df_history, le)

    X_row = full_row.reindex(columns=feature_cols, fill_value=np.nan)

    # --- Modelo 1: Resultado (XGBoost) ---
    probs  = result_model.predict_proba(X_row)[0]
    p_home, p_draw, p_away = probs[0], probs[1], probs[2]

    # --- Modelo 2a: XGBoost Gols ---
    X_goals   = full_row.reindex(columns=goals_feature_cols, fill_value=np.nan)
    xgb_total = float(xgb_goals.predict(X_goals)[0])

    # --- Modelos DC dedicados ---
    # Utilizamos full_row (que já tem todas as features da partida atual) em vez de recalcular tudo
    dc_row = full_row.copy()

    hdc_cols = home_dc_features["feature_cols"]
    X_hdc    = dc_row.reindex(columns=hdc_cols, fill_value=np.nan)
    prob_home_dc = float(home_dc_model.predict_proba(X_hdc)[0][1])

    fav_cols = fav_features["feature_cols"]
    X_fav    = dc_row.reindex(columns=fav_cols, fill_value=np.nan)
    is_home_fav = 1 if (avg_odds_h is not None and avg_odds_a is not None and avg_odds_h <= avg_odds_a) else 0
    X_fav["is_home_favorite"] = is_home_fav
    prob_fav_dc = float(fav_model.predict_proba(X_fav)[0][1])

    # Probabilidade DC consenso: média dos dois modelos dedicados + derivado do XGBoost
    p_1x_xgb = p_home + p_draw
    prob_1x_consensus = (prob_home_dc + prob_fav_dc + p_1x_xgb) / 3

    # DC para os três mercados (derivado do XGBoost)
    dc_probs = _dc_from_result_probs(p_home, p_draw, p_away)

    # Odds de mercado DC: usa as explícitas se fornecidas, senão estima das 1x2
    dc_mkt_1x = dc_mkt_12 = dc_mkt_x2 = None
    if avg_odds_h and avg_odds_d and avg_odds_a:
        est_1x, est_12, est_x2 = _market_dc_odds_from_1x2(avg_odds_h, avg_odds_d, avg_odds_a)
        dc_mkt_1x = avg_odds_dc_1x or est_1x
        dc_mkt_12 = avg_odds_dc_12 or est_12
        dc_mkt_x2 = avg_odds_dc_x2 or est_x2
    elif avg_odds_dc_1x:
        dc_mkt_1x, dc_mkt_12, dc_mkt_x2 = avg_odds_dc_1x, avg_odds_dc_12, avg_odds_dc_x2

    # --- Modelo 2b: Poisson Bivariado ---
    poisson_result = None
    pm = poisson_model.get(league) if isinstance(poisson_model, dict) else poisson_model
    if use_poisson and pm is not None and home_team in pm.attack_ and away_team in pm.attack_:
        dist, lh, la = pm.predict_score_distribution(home_team, away_team, max_goals=5)

        i_g, j_g = np.mgrid[0:6, 0:6]
        total_g  = i_g + j_g

        over_05   = float(dist[total_g > 0.5].sum())
        under_05  = float(dist[total_g <= 0.5].sum())
        over_25   = float(dist[total_g > 2.5].sum())
        under_25  = float(dist[total_g <= 2.5].sum())
        over_35   = float(dist[total_g > 3.5].sum())
        under_35  = float(dist[total_g <= 3.5].sum())

        flat = [(int(i_g[i, j]), int(j_g[i, j]), float(dist[i, j])) for i in range(6) for j in range(6)]
        flat.sort(key=lambda x: -x[2])
        top_scores = [{"score": f"{h}-{a}", "prob": round(p * 100, 1)} for h, a, p in flat[:5]]

        ph_p = float(np.sum(np.tril(dist, -1)))
        pd_p = float(np.sum(np.diag(dist)))
        pa_p = float(np.sum(np.triu(dist, 1)))

        poisson_result = {
            "expected_home_goals": round(lh, 2),
            "expected_away_goals": round(la, 2),
            "expected_total_goals": round(lh + la, 2),
            "over_0_5_prob":  round(over_05 * 100, 1),
            "under_0_5_prob": round(under_05 * 100, 1),
            "odd_fair_over_0_5": round(1.0 / over_05, 2) if over_05 > 0.01 else 1.01,
            "over_2_5_prob":  round(over_25 * 100, 1),
            "under_2_5_prob": round(under_25 * 100, 1),
            "over_3_5_prob":  round(over_35 * 100, 1),
            "under_3_5_prob": round(under_35 * 100, 1),
            "odd_fair_over_2_5":  round(1.0 / over_25, 2) if over_25 > 0.01 else None,
            "odd_fair_under_2_5": round(1.0 / under_25, 2) if under_25 > 0.01 else None,
            "top_scores": top_scores,
            "poisson_result_probs": {
                "home_win": round(ph_p * 100, 1),
                "draw":     round(pd_p * 100, 1),
                "away_win": round(pa_p * 100, 1),
            },
        }

    # --- Modelo 3: Cartões (Team Cards System) ---
    cards_result = None
    prob_over35_cards = None
    try:
        from train_cards_model import load_models as load_cards_models
        cards_models, cards_feature_cols, _ = load_cards_models()
        X_cards = full_row.reindex(columns=cards_feature_cols, fill_value=np.nan)

        expected_cards_w  = float(cards_models["regressor"].predict(X_cards)[0])
        prob_over35_cards = float(cards_models["over_3_5"].predict_proba(X_cards)[0][1])
        prob_over45_cards = float(cards_models["over_4_5"].predict_proba(X_cards)[0][1])

        cards_result = {
            "expected_total_cards_w":  round(expected_cards_w, 1),
            "over_3_5_prob":           round(prob_over35_cards * 100, 1),
            "under_3_5_prob":          round((1 - prob_over35_cards) * 100, 1),
            "over_4_5_prob":           round(prob_over45_cards * 100, 1),
            "under_4_5_prob":          round((1 - prob_over45_cards) * 100, 1),
            "odd_fair_over35":         round(1 / prob_over35_cards, 2) if prob_over35_cards > 0.01 else None,
            "odd_fair_under35":        round(1 / (1 - prob_over35_cards), 2) if (1 - prob_over35_cards) > 0.01 else None,
            "odd_fair_over45":         round(1 / prob_over45_cards, 2) if prob_over45_cards > 0.01 else None,
        }
    except Exception:
        pass  # modelo ainda não treinado

    # --- Análise de EV ---
    ev_analysis = {}

    # EV 1x2 (quando odds fornecidas)
    if avg_odds_h and avg_odds_d and avg_odds_a:
        ev_analysis["ev_home"]  = _ev(p_home, avg_odds_h)
        ev_analysis["ev_draw"]  = _ev(p_draw, avg_odds_d)
        ev_analysis["ev_away"]  = _ev(p_away, avg_odds_a)

    # EV Dupla Chance (prob consenso para 1X; derivada do XGBoost para 12 e X2)
    if dc_mkt_1x:
        ev_analysis["ev_dc_1x"] = _ev(prob_1x_consensus, dc_mkt_1x)
    if dc_mkt_12:
        ev_analysis["ev_dc_12"] = _ev(p_home + p_away, dc_mkt_12)
    if dc_mkt_x2:
        ev_analysis["ev_dc_x2"] = _ev(p_draw + p_away, dc_mkt_x2)

    # EV Gols (usa Poisson quando disponível, XGBoost como fallback de sinal)
    if poisson_result:
        p_over25  = poisson_result["over_2_5_prob"] / 100
        p_under25 = poisson_result["under_2_5_prob"] / 100
        if avg_odds_over25:
            ev_analysis["ev_over25"]  = _ev(p_over25, avg_odds_over25)
        if avg_odds_under25:
            ev_analysis["ev_under25"] = _ev(p_under25, avg_odds_under25)

    # EV Cartões
    if cards_result and prob_over35_cards is not None:
        if avg_odds_over35_cards:
            ev_analysis["ev_over35_cards"]  = _ev(prob_over35_cards, avg_odds_over35_cards)
        if avg_odds_under35_cards:
            ev_analysis["ev_under35_cards"] = _ev(1 - prob_over35_cards, avg_odds_under35_cards)

    result = {
        "match":   f"{home_team} vs {away_team}",
        "league":  f"{league} - {LEAGUE_NAMES.get(league, league)}",
        "date":    date,
        "result_model": {
            "prob_home_win_%": round(p_home * 100, 1),
            "prob_draw_%":     round(p_draw * 100, 1),
            "prob_away_win_%": round(p_away * 100, 1),
            "odd_fair_home":   round(1 / p_home, 2) if p_home > 0.01 else None,
            "odd_fair_draw":   round(1 / p_draw, 2) if p_draw > 0.01 else None,
            "odd_fair_away":   round(1 / p_away, 2) if p_away > 0.01 else None,
        },
        "dupla_chance": {
            **dc_probs,
            "prob_1x_consensus_%": round(prob_1x_consensus * 100, 1),
            "odd_fair_1x_consensus": round(1 / prob_1x_consensus, 2),
            "dc_market_odds": {
                "1x": dc_mkt_1x, "12": dc_mkt_12, "x2": dc_mkt_x2,
            },
        },
        "goals_xgb": {
            "expected_total_goals": round(xgb_total, 2),
            "over_2_5_signal": "OVER" if xgb_total > 2.5 else "UNDER",
        },
        "ev_analysis": ev_analysis,
    }

    if poisson_result:
        result["goals_poisson"] = poisson_result

    if cards_result:
        result["cards"] = cards_result

    return result


def _print_result(r: dict):
    has_1x2_odds = "ev_home" in r["ev_analysis"]

    print("\n" + "=" * 64)
    print(f"  {r['match']}  |  {r['date']}")
    print(f"  {r['league']}")
    print("=" * 64)

    rm  = r["result_model"]
    ev  = r["ev_analysis"]
    dc  = r["dupla_chance"]
    gx  = r["goals_xgb"]

    # ── Resultado 1x2 ──────────────────────────────────────────────
    print("\n RESULTADO 1x2  (XGBoost + Calibração Isotônica)")
    print(f"  {'Mercado':<12} {'Prob':>6}  {'Odd Justa':>10}  {'Odd Mercado':>12}  Análise")
    print(f"  {'-'*60}")

    markets_1x2 = [
        ("Home Win",  rm["prob_home_win_%"], rm["odd_fair_home"],  r.get("_mkt_h"), ev.get("ev_home")),
        ("Draw",      rm["prob_draw_%"],     rm["odd_fair_draw"],  r.get("_mkt_d"), ev.get("ev_draw")),
        ("Away Win",  rm["prob_away_win_%"], rm["odd_fair_away"],  r.get("_mkt_a"), ev.get("ev_away")),
    ]
    for label, prob, fair, mkt, ev_val in markets_1x2:
        mkt_str = f"{mkt:.2f}" if mkt else "  -  "
        if ev_val is not None:
            print(f"  {label:<12} {prob:>5.1f}%  {fair:>10}  {mkt_str:>12}  {_value_tag(ev_val)}")
        else:
            print(f"  {label:<12} {prob:>5.1f}%  {fair:>10}")

    # ── Dupla Chance ───────────────────────────────────────────────
    print("\n DUPLA CHANCE")
    print(f"  (1X usa consenso de 3 modelos: XGBoost + Home DC + Favorite DC)")
    print(f"  {'Mercado':<8} {'Prob Modelo':>12}  {'Odd Justa':>10}  {'Odd Mercado':>12}  Análise")
    print(f"  {'-'*60}")

    dc_mkt = dc["dc_market_odds"]
    dc_markets = [
        ("1X",
         dc["prob_1x_consensus_%"], dc["odd_fair_1x_consensus"],
         dc_mkt["1x"], ev.get("ev_dc_1x")),
        ("12",
         dc["prob_12"],             dc["odd_fair_12"],
         dc_mkt["12"], ev.get("ev_dc_12")),
        ("X2",
         dc["prob_x2"],             dc["odd_fair_x2"],
         dc_mkt["x2"], ev.get("ev_dc_x2")),
    ]
    note_est = not (r.get("_dc_explicit")) and has_1x2_odds
    for label, prob, fair, mkt, ev_val in dc_markets:
        mkt_str = f"{mkt:.2f}*" if (mkt and note_est) else (f"{mkt:.2f}" if mkt else "  -  ")
        if ev_val is not None:
            print(f"  {label:<8} {prob:>11.1f}%  {fair:>10}  {mkt_str:>12}  {_value_tag(ev_val)}")
        else:
            print(f"  {label:<8} {prob:>11.1f}%  {fair:>10}")
    if note_est:
        print(f"  * Odd de mercado DC estimada a partir das odds 1x2 (forneça --odds-dc-1x/12/x2 para precisão)")

    # ── Gols ───────────────────────────────────────────────────────
    print(f"\n GOLS")
    print(f"  XGBoost:  {gx['expected_total_goals']} gols esperados  ->  sinal {gx['over_2_5_signal']} 2.5")

    if "goals_poisson" in r:
        gp = r["goals_poisson"]
        print(f"  Poisson:  {gp['expected_home_goals']} - {gp['expected_away_goals']}"
              f"  (total: {gp['expected_total_goals']})")
        print(f"\n  {'Mercado':<12} {'Prob':>6}  {'Odd Justa':>10}  {'Odd Mercado':>12}  Análise")
        print(f"  {'-'*55}")

        goals_markets = [
            ("Over 2.5",  gp["over_2_5_prob"],  gp["odd_fair_over_2_5"],
             r.get("_mkt_over25"),  ev.get("ev_over25")),
            ("Under 2.5", gp["under_2_5_prob"], gp["odd_fair_under_2_5"],
             r.get("_mkt_under25"), ev.get("ev_under25")),
            ("Over 3.5",  gp["over_3_5_prob"],  round(1/gp["over_3_5_prob"]*100, 2) if gp["over_3_5_prob"] > 0 else None,
             None, None),
            ("Under 3.5", gp["under_3_5_prob"], round(1/gp["under_3_5_prob"]*100, 2) if gp["under_3_5_prob"] > 0 else None,
             None, None),
        ]
        for label, prob, fair, mkt, ev_val in goals_markets:
            fair_str = f"{fair}" if fair else "  -  "
            mkt_str  = f"{mkt:.2f}" if mkt else "  -  "
            if ev_val is not None:
                print(f"  {label:<12} {prob:>5.1f}%  {fair_str:>10}  {mkt_str:>12}  {_value_tag(ev_val)}")
            else:
                print(f"  {label:<12} {prob:>5.1f}%  {fair_str:>10}  {mkt_str:>12}")

        print("\n  Top 5 placares mais provaveis:")
        for s in gp["top_scores"]:
            print(f"    {s['score']}  ->  {s['prob']}%")

        pr = gp["poisson_result_probs"]
        print(f"\n  Resultado (Poisson): Casa {pr['home_win']}% | "
              f"Empate {pr['draw']}% | Fora {pr['away_win']}%")

    # ── Cartões ────────────────────────────────────────────────────
    if "cards" in r:
        c = r["cards"]
        print(f"\n CARTÕES  (Team Cards System)")
        print(f"  Total esperado (pond.): {c['expected_total_cards_w']}")
        print(f"\n  {'Mercado':<12} {'Prob':>6}  {'Odd Justa':>10}  {'Odd Mercado':>12}  Análise")
        print(f"  {'-'*55}")

        cards_markets = [
            ("Over 3.5",  c["over_3_5_prob"],  c["odd_fair_over35"],
             r.get("_mkt_over35c"),  ev.get("ev_over35_cards")),
            ("Under 3.5", c["under_3_5_prob"], c["odd_fair_under35"],
             r.get("_mkt_under35c"), ev.get("ev_under35_cards")),
            ("Over 4.5",  c["over_4_5_prob"],  c["odd_fair_over45"],  None, None),
        ]
        for label, prob, fair, mkt, ev_val in cards_markets:
            fair_str = f"{fair}" if fair else "  -  "
            mkt_str  = f"{mkt:.2f}" if mkt else "  -  "
            if ev_val is not None:
                print(f"  {label:<12} {prob:>5.1f}%  {fair_str:>10}  {mkt_str:>12}  {_value_tag(ev_val)}")
            else:
                print(f"  {label:<12} {prob:>5.1f}%  {fair_str:>10}  {mkt_str:>12}")

    # ── Resumo de Valor ────────────────────────────────────────────
    value_bets = {k: v for k, v in ev.items() if v >= EV_MIN_VALUE}
    print("\n" + "=" * 64)
    if value_bets:
        labels = {
            "ev_home": "Home Win (1x2)", "ev_draw": "Empate (1x2)", "ev_away": "Away Win (1x2)",
            "ev_dc_1x": "Dupla Chance 1X", "ev_dc_12": "Dupla Chance 12", "ev_dc_x2": "Dupla Chance X2",
            "ev_over25": "Over 2.5", "ev_under25": "Under 2.5",
            "ev_over35_cards": "Over 3.5 Cartões", "ev_under35_cards": "Under 3.5 Cartões",
        }
        print("  APOSTAS COM VALOR IDENTIFICADAS:")
        for k, v in sorted(value_bets.items(), key=lambda x: -x[1]):
            print(f"    [V] {labels.get(k, k):25s}  EV = +{v*100:.1f}%")
    else:
        if ev:
            print("  Nenhuma aposta com valor identificada nos mercados analisados.")
        else:
            print("  Forneça odds de mercado (--odds-h/d/a, --odds-over25/under25) para análise de EV.")
    print("=" * 64)
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Previsão de partidas das ligas europeias com análise de valor (EV)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=(
            "Exemplos:\n"
            "  python src/predict.py --home Arsenal --away Chelsea --league E0\n"
            "  python src/predict.py --home Valencia --away Vallecano --league SP1 \\\n"
            "      --odds-h 2.25 --odds-d 3.15 --odds-a 3.45 \\\n"
            "      --odds-over25 1.85 --odds-under25 1.95\n\n"
            "Ligas:\n"
            "  E0=Premier League  E1=Championship  F1=Ligue 1  D1=Bundesliga  SP1=La Liga"
        )
    )
    parser.add_argument("--home",   required=True,  help="Time mandante")
    parser.add_argument("--away",   required=True,  help="Time visitante")
    parser.add_argument("--league", required=True,  help="Código da liga (E0, E1, F1, D1, SP1)")
    parser.add_argument("--date",   default=None,   help="Data YYYY-MM-DD (padrão: hoje)")

    g1x2 = parser.add_argument_group("Odds 1x2 (melhora calibração + habilita EV)")
    g1x2.add_argument("--odds-h", type=float, default=None, help="Odd Home Win")
    g1x2.add_argument("--odds-d", type=float, default=None, help="Odd Draw")
    g1x2.add_argument("--odds-a", type=float, default=None, help="Odd Away Win")

    gdc = parser.add_argument_group("Odds Dupla Chance (opcional - estimadas das 1x2 se omitidas)")
    gdc.add_argument("--odds-dc-1x", type=float, default=None, help="Odd DC 1X")
    gdc.add_argument("--odds-dc-12", type=float, default=None, help="Odd DC 12")
    gdc.add_argument("--odds-dc-x2", type=float, default=None, help="Odd DC X2")

    gg = parser.add_argument_group("Odds Gols")
    gg.add_argument("--odds-over25",  type=float, default=None, help="Odd Over 2.5")
    gg.add_argument("--odds-under25", type=float, default=None, help="Odd Under 2.5")

    gc = parser.add_argument_group("Odds Cartões")
    gc.add_argument("--odds-over35-cards",  type=float, default=None, help="Odd Over 3.5 cartões")
    gc.add_argument("--odds-under35-cards", type=float, default=None, help="Odd Under 3.5 cartões")

    parser.add_argument("--no-poisson", action="store_true", help="Desativar modelo Poisson")

    args = parser.parse_args()

    result = predict_match(
        home_team=args.home,
        away_team=args.away,
        league=args.league,
        date=args.date,
        use_poisson=not args.no_poisson,
        avg_odds_h=args.odds_h,
        avg_odds_d=args.odds_d,
        avg_odds_a=args.odds_a,
        avg_odds_dc_1x=args.odds_dc_1x,
        avg_odds_dc_12=args.odds_dc_12,
        avg_odds_dc_x2=args.odds_dc_x2,
        avg_odds_over25=args.odds_over25,
        avg_odds_under25=args.odds_under25,
        avg_odds_over35_cards=args.odds_over35_cards,
        avg_odds_under35_cards=args.odds_under35_cards,
    )

    # Guarda odds de mercado no dict para o print conseguir exibi-las
    result["_mkt_h"]        = args.odds_h
    result["_mkt_d"]        = args.odds_d
    result["_mkt_a"]        = args.odds_a
    result["_mkt_over25"]   = args.odds_over25
    result["_mkt_under25"]  = args.odds_under25
    result["_mkt_over35c"]  = args.odds_over35_cards
    result["_mkt_under35c"] = args.odds_under35_cards
    result["_dc_explicit"]  = bool(args.odds_dc_1x)

    _print_result(result)
