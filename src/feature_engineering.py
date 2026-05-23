"""
Feature engineering para os modelos ML das ligas europeias.

Para cada partida, gera features usando APENAS dados anteriores à data do jogo
(sem data leakage). Features incluem: rolling stats, Elo ratings, H2H, odds
implícitas (Avg + Max), estatísticas de jogo (chutes, escanteios) e classificação
(posição, saldo de gols) calculada diretamente do histórico.
"""

import numpy as np
import pandas as pd
from data_loader import load_data

_HOME_PTS = {0: 3, 1: 1, 2: 0}
_AWAY_PTS = {0: 0, 1: 1, 2: 3}

ELO_K    = 20
ELO_INIT = 1500


def _elo_expected(rating_a: float, rating_b: float) -> float:
    return 1 / (1 + 10 ** ((rating_b - rating_a) / 400))


def _elo_update(rating: float, score: float, expected: float) -> float:
    return rating + ELO_K * (score - expected)


def compute_elo_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula Elo de cada time ao longo do tempo (rating ANTES da partida)."""
    ratings = {}
    elo_home_list = []
    elo_away_list = []

    for _, row in df.iterrows():
        home, away = row["Home"], row["Away"]
        r_home = ratings.get(home, ELO_INIT)
        r_away = ratings.get(away, ELO_INIT)

        elo_home_list.append(r_home)
        elo_away_list.append(r_away)

        if pd.notna(row.get("ResultCode")):
            res = row["ResultCode"]
            exp_home = _elo_expected(r_home, r_away)
            exp_away = 1 - exp_home

            if res == 0:
                score_h, score_a = 1.0, 0.0
            elif res == 1:
                score_h, score_a = 0.5, 0.5
            else:
                score_h, score_a = 0.0, 1.0

            ratings[home] = _elo_update(r_home, score_h, exp_home)
            ratings[away] = _elo_update(r_away, score_a, exp_away)

    df = df.copy()
    df["elo_home"] = elo_home_list
    df["elo_away"] = elo_away_list
    df["elo_diff"] = df["elo_home"] - df["elo_away"]
    return df


def _rolling_team_stats(df: pd.DataFrame, team_col: str, n: int, prefix: str) -> pd.DataFrame:
    """
    Rolling stats por time em janela de N jogos (role=home ou away).
    Inclui: resultados, gols, chutes no alvo, precisão de chute, escanteios.
    Colunas de estatísticas são NaN para temporadas sem cobertura — tratadas pelo SimpleImputer.
    """
    goal_scored   = "HG"  if team_col == "Home" else "AG"
    goal_conceded = "AG"  if team_col == "Home" else "HG"
    sot_col       = "HST" if team_col == "Home" else "AST"
    shots_col     = "HS"  if team_col == "Home" else "AS"
    corners_col   = "HC"  if team_col == "Home" else "AC"
    win_result    = 0 if team_col == "Home" else 2
    loss_result   = 2 if team_col == "Home" else 0

    has_stats = all(c in df.columns for c in [sot_col, shots_col, corners_col])

    rows = []
    for team, group in df.groupby(team_col):
        group = group.sort_values("Date")
        idx   = group.index

        win_rate       = (group["ResultCode"] == win_result).rolling(n, min_periods=1).mean().shift(1)
        draw_rate      = (group["ResultCode"] == 1).rolling(n, min_periods=1).mean().shift(1)
        loss_rate      = (group["ResultCode"] == loss_result).rolling(n, min_periods=1).mean().shift(1)
        goals_scored   = group[goal_scored].rolling(n, min_periods=1).mean().shift(1)
        goals_conceded = group[goal_conceded].rolling(n, min_periods=1).mean().shift(1)
        pts            = group["ResultCode"].map(_HOME_PTS if team_col == "Home" else _AWAY_PTS)
        ppg            = pts.rolling(n, min_periods=1).mean().shift(1)

        if has_stats:
            sot     = pd.to_numeric(group[sot_col],     errors="coerce")
            shots   = pd.to_numeric(group[shots_col],   errors="coerce")
            corners = pd.to_numeric(group[corners_col], errors="coerce")
            # Per-game shot accuracy before rolling
            shot_acc_raw  = sot / shots.replace(0, np.nan)
            sot_roll      = sot.rolling(n, min_periods=1).mean().shift(1)
            shot_acc_roll = shot_acc_raw.rolling(n, min_periods=1).mean().shift(1)
            corners_roll  = corners.rolling(n, min_periods=1).mean().shift(1)

        for i, ix in enumerate(idx):
            row_data = {
                "idx": ix,
                f"{prefix}_win_rate_{n}":       win_rate.iloc[i],
                f"{prefix}_draw_rate_{n}":      draw_rate.iloc[i],
                f"{prefix}_loss_rate_{n}":      loss_rate.iloc[i],
                f"{prefix}_goals_scored_{n}":   goals_scored.iloc[i],
                f"{prefix}_goals_conceded_{n}": goals_conceded.iloc[i],
                f"{prefix}_ppg_{n}":            ppg.iloc[i],
            }
            if has_stats:
                row_data[f"{prefix}_sot_{n}"]      = sot_roll.iloc[i]
                row_data[f"{prefix}_shot_acc_{n}"] = shot_acc_roll.iloc[i]
                row_data[f"{prefix}_corners_{n}"]  = corners_roll.iloc[i]
            rows.append(row_data)

    return pd.DataFrame(rows).set_index("idx")


def compute_rolling_stats(df: pd.DataFrame, windows=(5, 10)) -> pd.DataFrame:
    """Adiciona rolling stats para home e away em múltiplas janelas."""
    df = df.copy()
    all_stats = [
        _rolling_team_stats(df, role, n, prefix)
        for n in windows
        for role, prefix in [("Home", "home"), ("Away", "away")]
    ]
    return df.join(pd.concat(all_stats, axis=1), how="left")


def compute_h2h_stats(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Head-to-head: últimas N partidas entre os dois times (em qualquer mando).
    Otimizado para performance em datasets grandes.
    """
    df = df.copy()
    
    # Cria identificador único para o par de times de forma rápida
    teams = df[["Home", "Away"]].values
    teams.sort(axis=1)
    df["_pair"] = [f"{t[0]}_{t[1]}" for t in teams]
    
    # Listas para resultados
    h2h_home_wr, h2h_draw_r, h2h_away_wr, h2h_avg_goals = [], [], [], []
    
    # Pré-calcula grupos para evitar buscas repetidas
    # Agrupamos por par para processar cada rivalidade separadamente
    pair_groups = df.groupby("_pair")
    
    # Dicionário de resultados por índice para reconstruir o DF final
    results = {}

    for _, group in pair_groups:
        group = group.sort_values("Date")
        
        # Para cada jogo no grupo, as estatísticas H2H dependem apenas do passado desse grupo
        for i in range(len(group)):
            idx = group.index[i]
            past = group.iloc[max(0, i-n):i]
            
            if len(past) == 0:
                results[idx] = (np.nan, np.nan, np.nan, np.nan)
                continue
                
            home = group.iloc[i]["Home"]
            away = group.iloc[i]["Away"]
            
            total = len(past)
            # Home wins in past: (Home was Home and Home won) or (Home was Away and Away won)
            home_wins = int(
                ((past["Home"] == home) & (past["ResultCode"] == 0)).sum() +
                ((past["Away"] == home) & (past["ResultCode"] == 2)).sum()
            )
            # Away wins in past: (Away was Home and Home won) or (Away was Away and Away won)
            away_wins = int(
                ((past["Home"] == away) & (past["ResultCode"] == 0)).sum() +
                ((past["Away"] == away) & (past["ResultCode"] == 2)).sum()
            )
            draws = int((past["ResultCode"] == 1).sum())
            
            results[idx] = (home_wins/total, draws/total, away_wins/total, past["TotalGoals"].mean())

    # Mapeia os resultados de volta para o DataFrame original
    sorted_indices = df.index
    df["h2h_home_win_rate"] = [results[i][0] for i in sorted_indices]
    df["h2h_draw_rate"]     = [results[i][1] for i in sorted_indices]
    df["h2h_away_win_rate"] = [results[i][2] for i in sorted_indices]
    df["h2h_avg_goals"]     = [results[i][3] for i in sorted_indices]
    
    df.drop(columns=["_pair"], inplace=True)
    return df


def compute_season_position(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pontos, saldo de gols e posição na tabela até (exclusive) a rodada atual.
    Tudo calculado a partir do histórico — sem arquivos externos.

    Novas features: home_gd, away_gd, gd_diff, home_position, away_position, position_diff.
    """
    df = df.copy()
    orig_index = df.index

    cols = ["Season", "League", "Date", "ResultCode", "HG", "AG"]
    home_rec = df[cols + ["Home"]].rename(columns={"Home": "team"})
    home_rec["pts"]  = home_rec["ResultCode"].map(_HOME_PTS).fillna(0)
    home_rec["gd"]   = (
        pd.to_numeric(home_rec["HG"], errors="coerce") -
        pd.to_numeric(home_rec["AG"], errors="coerce")
    ).fillna(0)
    home_rec["role"] = "home"

    away_rec = df[cols + ["Away"]].rename(columns={"Away": "team"})
    away_rec["pts"]  = away_rec["ResultCode"].map(_AWAY_PTS).fillna(0)
    away_rec["gd"]   = (
        pd.to_numeric(away_rec["AG"], errors="coerce") -
        pd.to_numeric(away_rec["HG"], errors="coerce")
    ).fillna(0)
    away_rec["role"] = "away"

    all_rec = pd.concat([home_rec, away_rec]).sort_values(["Season", "League", "Date"])

    # Cumsum excluindo a própria partida (sem data leakage)
    grp = all_rec.groupby(["Season", "League", "team"])
    all_rec["cum_pts"] = grp["pts"].cumsum() - all_rec["pts"]
    all_rec["cum_gd"]  = grp["gd"].cumsum()  - all_rec["gd"]

    # Posição: rank por (pts desc, GD desc) dentro de cada (Season, League, Date)
    # Chave composta: pts tem prioridade absoluta; GD é desempate
    all_rec["_rank_key"] = -(all_rec["cum_pts"] * 10000 + all_rec["cum_gd"])
    all_rec["position"]  = all_rec.groupby(["Season", "League", "Date"])["_rank_key"].rank(
        method="min", ascending=True
    )
    all_rec.drop(columns=["_rank_key"], inplace=True)

    home_data = all_rec[all_rec["role"] == "home"].set_index(orig_index)
    away_data = all_rec[all_rec["role"] == "away"].set_index(orig_index)

    df["home_season_pts"] = home_data["cum_pts"].values
    df["away_season_pts"] = away_data["cum_pts"].values
    df["season_pts_diff"] = df["home_season_pts"] - df["away_season_pts"]
    df["home_gd"]         = home_data["cum_gd"].values
    df["away_gd"]         = away_data["cum_gd"].values
    df["gd_diff"]         = df["home_gd"] - df["away_gd"]
    df["home_position"]   = home_data["position"].values
    df["away_position"]   = away_data["position"].values
    df["position_diff"]   = df["home_position"] - df["away_position"]

    return df


def compute_implied_odds_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Probabilidades implícitas das odds de mercado.
    Usa AvgCH/CD/CA (média do mercado) e MaxH/D/A (odds máximas — sinal de dinheiro sharp).
    """
    df = df.copy()

    # --- Odds médias ---
    for col, new in [("AvgCH", "imp_prob_h"), ("AvgCD", "imp_prob_d"), ("AvgCA", "imp_prob_a")]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").replace(0, np.nan)
            df[new] = 1 / vals

    if all(c in df.columns for c in ["imp_prob_h", "imp_prob_d", "imp_prob_a"]):
        df["odds_margin"] = df["imp_prob_h"] + df["imp_prob_d"] + df["imp_prob_a"] - 1

    # --- Odds máximas (sharp money) ---
    for col, new in [("MaxH", "imp_prob_max_h"), ("MaxD", "imp_prob_max_d"), ("MaxA", "imp_prob_max_a")]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").replace(0, np.nan)
            df[new] = 1 / vals

    # Ratio Max/Avg: >1 indica que o mercado sharp aposta acima da média
    if "MaxH" in df.columns and "AvgCH" in df.columns:
        max_h = pd.to_numeric(df["MaxH"],  errors="coerce").replace(0, np.nan)
        avg_h = pd.to_numeric(df["AvgCH"], errors="coerce").replace(0, np.nan)
        df["max_avg_ratio_h"] = max_h / avg_h
    if "MaxA" in df.columns and "AvgCA" in df.columns:
        max_a = pd.to_numeric(df["MaxA"],  errors="coerce").replace(0, np.nan)
        avg_a = pd.to_numeric(df["AvgCA"], errors="coerce").replace(0, np.nan)
        df["max_avg_ratio_a"] = max_a / avg_a

    return df


def compute_csv_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deriva features opcionais de xG/PPG/odds pré-jogo.
    No dataset football-data.co.uk estas colunas não existem — função mantém
    compatibilidade com o pipeline do brasileirao sem efeito colateral.
    """
    df = df.copy()
    if "xg_home_pre" in df.columns and "xg_away_pre" in df.columns:
        df["xg_diff_pre"] = df["xg_home_pre"] - df["xg_away_pre"]
    if "xg_home_pre" in df.columns and "xg_total_pre" in df.columns:
        df["xg_ratio_pre"] = df["xg_home_pre"] / (df["xg_total_pre"] + 1e-8)
    if "ppg_home_pre" in df.columns and "ppg_away_pre" in df.columns:
        df["ppg_diff_pre"] = df["ppg_home_pre"] - df["ppg_away_pre"]
    if "odd_over25_ft" in df.columns:
        df["imp_prob_over25"] = 1.0 / df["odd_over25_ft"]
    if "odd_btts_yes" in df.columns:
        df["imp_prob_btts"] = 1.0 / df["odd_btts_yes"]
    for raw, new in [("odd_h_ft", "imp_prob_h_ft"), ("odd_d_ft", "imp_prob_d_ft"), ("odd_a_ft", "imp_prob_a_ft")]:
        if raw in df.columns:
            df[new] = 1.0 / df[raw]
    return df


def compute_context_features(df: pd.DataFrame, le_team=None, le_league=None):
    """Features de calendário e identificação de times/ligas."""
    from sklearn.preprocessing import LabelEncoder
    df = df.copy()
    df["day_of_week"]     = df["Date"].dt.dayofweek
    df["month"]           = df["Date"].dt.month
    df["season_progress"] = df.groupby(["Season", "League"]).cumcount()

    if le_team is None:
        le_team = LabelEncoder()
        le_team.fit(pd.concat([df["Home"], df["Away"]]).unique())
    df["home_team_enc"] = le_team.transform(df["Home"])
    df["away_team_enc"] = le_team.transform(df["Away"])

    if le_league is None:
        le_league = LabelEncoder()
        le_league.fit(df["League"].unique())
    df["league_enc"] = le_league.transform(df["League"])

    return df, le_team, le_league


def build_feature_matrix(df: pd.DataFrame, windows=(5, 10)):
    """
    Pipeline completo de feature engineering.
    Retorna (X, y_result, y_goals, feature_names, encoders, df_final).
    """
    import time
    start_total = time.time()
    
    print("Calculando Elo ratings...")
    t = time.time()
    df = compute_elo_ratings(df)
    print(f"  Elo: {time.time()-t:.2f}s")

    print("Calculando rolling stats (gols + chutes + escanteios)...")
    t = time.time()
    df = compute_rolling_stats(df, windows=windows)
    print(f"  Rolling: {time.time()-t:.2f}s")

    print("Calculando H2H stats...")
    t = time.time()
    df = compute_h2h_stats(df)
    print(f"  H2H: {time.time()-t:.2f}s")

    print("Calculando classificação (pontos, posição, saldo de gols)...")
    t = time.time()
    df = compute_season_position(df)
    print(f"  Position: {time.time()-t:.2f}s")

    print("Calculando odds implícitas (Avg + Max)...")
    df = compute_implied_odds_features(df)

    print("Calculando features opcionais (xG, O/U, BTTS)...")
    df = compute_csv_features(df)

    print("Calculando features de contexto...")
    df, le_team, le_league = compute_context_features(df)

    _base_stats = ["win_rate", "draw_rate", "loss_rate", "goals_scored", "goals_conceded", "ppg",
                   "sot", "shot_acc", "corners"]

    feature_cols = (
        ["elo_home", "elo_away", "elo_diff"]
        + [f"home_{stat}_{n}" for n in windows for stat in _base_stats]
        + [f"away_{stat}_{n}" for n in windows for stat in _base_stats]
        + ["h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate", "h2h_avg_goals"]
        + ["home_season_pts", "away_season_pts", "season_pts_diff",
           "home_gd", "away_gd", "gd_diff",
           "home_position", "away_position", "position_diff"]
        + ["imp_prob_h", "imp_prob_d", "imp_prob_a", "odds_margin",
           "imp_prob_max_h", "imp_prob_max_d", "imp_prob_max_a",
           "max_avg_ratio_h", "max_avg_ratio_a"]
        + ["day_of_week", "month", "season_progress", "home_team_enc", "away_team_enc", "league_enc"]
        # Features opcionais (existem apenas se fontes externas estiverem disponíveis)
        + ["xg_home_pre", "xg_away_pre", "xg_diff_pre", "xg_ratio_pre",
           "ppg_home_pre", "ppg_away_pre", "ppg_diff_pre",
           "odd_over25_ft", "odd_under25_ft",
           "odd_btts_yes", "odd_btts_no",
           "imp_prob_over25", "imp_prob_btts",
           "imp_prob_h_ft", "imp_prob_d_ft", "imp_prob_a_ft",
           "rodada"]
    )

    feature_cols = [c for c in feature_cols if c in df.columns]

    X        = df[feature_cols].copy()
    y_result = df["ResultCode"].copy()
    y_goals  = df["TotalGoals"].copy()

    return X, y_result, y_goals, feature_cols, {"team": le_team, "league": le_league}, df


# ---------------------------------------------------------------------------
# Team Cards System — features de cartões e faltas
# ---------------------------------------------------------------------------

def _rolling_card_stats(df: pd.DataFrame, team_col: str, n: int, prefix: str) -> pd.DataFrame:
    """Rolling stats de cartões e faltas por time em janela de N jogos."""
    yellow_col = "HY" if team_col == "Home" else "AY"
    red_col    = "HR" if team_col == "Home" else "AR"
    fouls_col  = "HF" if team_col == "Home" else "AF"

    if yellow_col not in df.columns:
        return pd.DataFrame()

    rows = []
    for team, group in df.groupby(team_col):
        group = group.sort_values("Date")
        idx   = group.index

        yellow  = pd.to_numeric(group[yellow_col], errors="coerce")
        red     = pd.to_numeric(group[red_col],    errors="coerce") if red_col in df.columns else pd.Series(0.0, index=group.index)
        cards_w = yellow.fillna(0) + 2 * red.fillna(0)

        yellow_roll  = yellow.rolling(n, min_periods=1).mean().shift(1)
        red_roll     = red.rolling(n, min_periods=1).mean().shift(1)
        cards_w_roll = cards_w.rolling(n, min_periods=1).mean().shift(1)

        fouls_roll = None
        if fouls_col in df.columns:
            fouls      = pd.to_numeric(group[fouls_col], errors="coerce")
            fouls_roll = fouls.rolling(n, min_periods=1).mean().shift(1)

        for i, ix in enumerate(idx):
            row_data = {
                "idx": ix,
                f"{prefix}_yellow_{n}":        yellow_roll.iloc[i],
                f"{prefix}_red_{n}":           red_roll.iloc[i],
                f"{prefix}_total_cards_w_{n}": cards_w_roll.iloc[i],
            }
            if fouls_roll is not None:
                row_data[f"{prefix}_fouls_{n}"] = fouls_roll.iloc[i]
            rows.append(row_data)

    return pd.DataFrame(rows).set_index("idx")


def compute_rolling_card_stats(df: pd.DataFrame, windows=(5, 10)) -> pd.DataFrame:
    """Adiciona rolling stats de cartões e faltas (mandante e visitante)."""
    df = df.copy()
    all_stats = [
        _rolling_card_stats(df, role, n, prefix)
        for n in windows
        for role, prefix in [("Home", "home"), ("Away", "away")]
    ]
    valid = [s for s in all_stats if not s.empty]
    if valid:
        df = df.join(pd.concat(valid, axis=1), how="left")
    return df


def compute_h2h_card_stats(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Adiciona h2h_avg_cards: média de cartões totais nos últimos N confrontos H2H."""
    df = df.copy()
    if "HY" not in df.columns or "AY" not in df.columns:
        df["h2h_avg_cards"] = np.nan
        return df

    for col in ["HY", "AY", "HR", "AR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    hr = df["HR"].fillna(0) if "HR" in df.columns else pd.Series(0.0, index=df.index)
    ar = df["AR"].fillna(0) if "AR" in df.columns else pd.Series(0.0, index=df.index)
    df["_tc"] = df["HY"].fillna(0) + df["AY"].fillna(0) + hr + ar

    df["_pair"] = df.apply(lambda r: tuple(sorted([r["Home"], r["Away"]])), axis=1)
    pair_groups = {pair: grp.sort_values("Date") for pair, grp in df.groupby("_pair")}

    h2h_cards = []
    for idx, row in df.iterrows():
        past = pair_groups[row["_pair"]]
        past = past[(past["Date"] < row["Date"]) & past["_tc"].notna()].tail(n)
        h2h_cards.append(past["_tc"].mean() if len(past) > 0 else np.nan)

    df["h2h_avg_cards"] = h2h_cards
    df.drop(columns=["_pair", "_tc"], inplace=True)
    return df


def compute_league_avg_cards(df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona league_avg_cards: média de cartões da liga/temporada até a rodada atual."""
    df = df.copy()
    if "HY" not in df.columns or "AY" not in df.columns:
        df["league_avg_cards"] = np.nan
        return df

    for col in ["HY", "AY", "HR", "AR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    hr = df["HR"].fillna(0) if "HR" in df.columns else pd.Series(0.0, index=df.index)
    ar = df["AR"].fillna(0) if "AR" in df.columns else pd.Series(0.0, index=df.index)
    df["_tc"] = df["HY"].fillna(0) + df["AY"].fillna(0) + hr + ar

    # Ordena apenas para o cálculo expanding; join por índice preserva a ordem original
    df_sorted = df.sort_values(["League", "Season", "Date"])
    league_avg = df_sorted.groupby(["League", "Season"])["_tc"].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    df["league_avg_cards"] = league_avg   # alinhamento automático por índice
    df.drop(columns=["_tc"], inplace=True)
    return df


def build_cards_feature_matrix(df: pd.DataFrame, windows=(5, 10)):
    """
    Pipeline de feature engineering para o modelo de cartões.

    Retorna (X, y_total_w, y_over35, y_over45, feature_cols, encoders, df_cards).
      y_total_w : cartões ponderados (amarelo=1, vermelho=2) — alvo do regressor
      y_over35  : Over 3.5 cartões totais simples (>=4) — alvo do classificador
      y_over45  : Over 4.5 cartões totais simples (>=5) — alvo do classificador
    """
    print("Calculando Elo ratings...")
    df = compute_elo_ratings(df)
    print("Calculando rolling stats de performance...")
    df = compute_rolling_stats(df, windows=windows)
    print("Calculando rolling stats de cartões e faltas...")
    df = compute_rolling_card_stats(df, windows=windows)
    print("Calculando H2H stats...")
    df = compute_h2h_stats(df)
    print("Calculando H2H de cartões...")
    df = compute_h2h_card_stats(df)
    print("Calculando média de cartões por liga/temporada...")
    df = compute_league_avg_cards(df)
    print("Calculando classificação (pontos, posição, saldo)...")
    df = compute_season_position(df)
    print("Calculando odds implícitas (Avg + Max)...")
    df = compute_implied_odds_features(df)
    print("Calculando features de contexto...")
    df, le_team, le_league = compute_context_features(df)

    for col in ["HY", "AY", "HR", "AR"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    hr = df["HR"].fillna(0) if "HR" in df.columns else pd.Series(0.0, index=df.index)
    ar = df["AR"].fillna(0) if "AR" in df.columns else pd.Series(0.0, index=df.index)
    df["_total_cards"]   = df["HY"].fillna(0) + df["AY"].fillna(0) + hr + ar
    df["_total_cards_w"] = df["HY"].fillna(0) + df["AY"].fillna(0) + 2 * (hr + ar)

    valid_mask = df["HY"].notna() & df["AY"].notna()
    df_cards   = df[valid_mask].copy()

    _card_stats = ["yellow", "red", "total_cards_w", "fouls"]
    feature_cols = (
        ["elo_home", "elo_away", "elo_diff"]
        + [f"home_{s}_{n}" for n in windows for s in _card_stats]
        + [f"away_{s}_{n}" for n in windows for s in _card_stats]
        + ["h2h_avg_cards", "league_avg_cards"]
        + ["home_season_pts", "away_season_pts", "season_pts_diff",
           "home_position", "away_position", "position_diff", "gd_diff"]
        + ["imp_prob_h", "imp_prob_d", "imp_prob_a", "odds_margin"]
        + ["day_of_week", "month", "season_progress",
           "home_team_enc", "away_team_enc", "league_enc"]
    )
    feature_cols = [c for c in feature_cols if c in df_cards.columns]

    X         = df_cards[feature_cols].copy()
    y_total_w = df_cards["_total_cards_w"].copy()
    y_over35  = (df_cards["_total_cards"] >= 4).astype(int)
    y_over45  = (df_cards["_total_cards"] >= 5).astype(int)

    return X, y_total_w, y_over35, y_over45, feature_cols, {"team": le_team, "league": le_league}, df_cards


if __name__ == "__main__":
    df = load_data()
    X, y_result, y_goals, feature_cols, encoders, df_feat = build_feature_matrix(df)

    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Features ({len(feature_cols)}): {feature_cols}")
    print(f"\nNaN por coluna (%):\n{(X.isna().mean() * 100).round(1)}")
    print(f"\nDistribuição y_result:\n{y_result.value_counts()}")
    print(f"\nEstatísticas y_goals:\n{y_goals.describe()}")
