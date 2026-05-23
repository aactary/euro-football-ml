"""
Carrega e pré-processa football_data.csv para uso nos modelos de ML das ligas europeias.

Colunas do CSV renomeadas para o mesmo contrato do brasileirao:
  HomeTeam → Home       AwayTeam → Away
  FTHG     → HG         FTAG     → AG
  FTR      → Res        (valores H/D/A já compatíveis)
  AvgH     → AvgCH      AvgD     → AvgCD      AvgA → AvgCA
  PSH      → PSCH       PSD      → PSCD       PSA  → PSCA
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_PATH = Path(__file__).parent.parent / "football_data.csv"

RESULT_MAP = {"H": 0, "D": 1, "A": 2}
RESULT_NAMES = {0: "Home Win", 1: "Draw", 2: "Away Win"}

# Ligas disponíveis no dataset
LEAGUE_NAMES = {
    "E0":  "England - Premier League",
    "E1":  "England - Championship",
    "F1":  "France - Ligue 1",
    "F2":  "France - Ligue 2",
    "D1":  "Germany - Bundesliga",
    "D2":  "Germany - 2. Bundesliga",
    "SP1": "Spain - La Liga",
    "SP2": "Spain - La Liga Segunda",
    "I1":  "Italy - Serie A",
    "I2":  "Italy - Serie B",
}

_COLUMN_MAP = {
    "HomeTeam": "Home",
    "AwayTeam": "Away",
    "FTHG":     "HG",
    "FTAG":     "AG",
    "FTR":      "Res",
    "AvgH":     "AvgCH",
    "AvgD":     "AvgCD",
    "AvgA":     "AvgCA",
    "PSH":      "PSCH",
    "PSD":      "PSCD",
    "PSA":      "PSCA",
}


def load_data(path: Path = DATA_PATH, leagues: list = None) -> pd.DataFrame:
    """
    Carrega football_data.csv e normaliza para o mesmo contrato de colunas do brasileirao.

    Args:
        path: Caminho para football_data.csv
        leagues: Lista de códigos de liga para filtrar (ex: ["E0", "D1"]).
                 None = todas as ligas.
    """
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()

    # Filtrar ligas se solicitado
    if leagues:
        df = df[df["League"].isin(leagues)].copy()

    # Renomear para o contrato padrão
    df = df.rename(columns={k: v for k, v in _COLUMN_MAP.items() if k in df.columns})

    # Parse de data (formato dd/mm/yy do football-data.co.uk)
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    # Numéricos
    df["HG"] = pd.to_numeric(df["HG"], errors="coerce")
    df["AG"] = pd.to_numeric(df["AG"], errors="coerce")
    df["TotalGoals"] = df["HG"] + df["AG"]
    df["ResultCode"] = df["Res"].map(RESULT_MAP)

    # Garantir que Home/Away são strings limpas
    df["Home"] = df["Home"].astype(str).str.strip()
    df["Away"] = df["Away"].astype(str).str.strip()

    # Fallback: PSCH/D/A → AvgCH/D/A quando Pinnacle estiver ausente
    for ps_col, avg_col in [("PSCH", "AvgCH"), ("PSCD", "AvgCD"), ("PSCA", "AvgCA")]:
        if ps_col in df.columns and avg_col in df.columns:
            df[ps_col] = df[ps_col].fillna(df[avg_col])
        elif avg_col in df.columns:
            df[ps_col] = df[avg_col]

    # Garantir que odds sejam numéricas (alguns CSVs usam vírgula como separador decimal)
    odds_cols = [c for c in df.columns if c.startswith(("PSC", "Max", "Avg", "B365"))]
    for col in odds_cols:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(",", ".").astype(float)

    # Ordenar por data
    df = df.sort_values("Date").reset_index(drop=True)

    return df


def split_datasets(df: pd.DataFrame):
    """
    Retorna dois subsets:
    - df_full:  todos os jogos (Modelo 1 — resultado)
    - df_goals: apenas jogos com placar completo (Modelo 2 — gols)
    """
    df_goals = df.dropna(subset=["HG", "AG", "TotalGoals"]).copy()
    return df, df_goals


def get_team_list(df: pd.DataFrame) -> list:
    """Lista todos os times únicos presentes no dataset."""
    return sorted(set(df["Home"].unique()) | set(df["Away"].unique()))


if __name__ == "__main__":
    df = load_data()
    df_full, df_goals = split_datasets(df)

    print(f"Total de partidas:          {len(df_full)}")
    print(f"Com placar completo:        {len(df_goals)}")
    print(f"Período: {df_full['Date'].min().date()} a {df_full['Date'].max().date()}")
    print(f"\nDistribuição por liga:")
    print(df_full["League"].value_counts().to_string())
    print(f"\nDistribuição de resultados: {df_full['Res'].value_counts().to_dict()}")
    print(f"\nTotal de times: {len(get_team_list(df_full))}")
