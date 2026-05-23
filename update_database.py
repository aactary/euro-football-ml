"""
update_database.py
Atualiza a temporada corrente em football_data.csv e football_data.xlsx.
Projetado para rodar via Task Scheduler (Windows) — ex: toda segunda e sexta.

Pré-requisito: execute build_database.py ao menos uma vez antes.
"""

import os
import sys
import time
import logging
from io import StringIO
from datetime import date

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração  (deve ser idêntica ao build_database.py)
# ---------------------------------------------------------------------------

LEAGUES = {
    "E0":  {"name": "England - Premier League",    "start_year": 1993},
    "E1":  {"name": "England - Championship",      "start_year": 2004},
    "F1":  {"name": "France - Ligue 1",            "start_year": 1993},
    "F2":  {"name": "France - Ligue 2",            "start_year": 1996},
    "D1":  {"name": "Germany - Bundesliga",        "start_year": 1993},
    "D2":  {"name": "Germany - 2. Bundesliga",     "start_year": 1993},
    "SP1": {"name": "Spain - La Liga",             "start_year": 1993},
    "SP2": {"name": "Spain - La Liga Segunda",     "start_year": 1996},
    "I1":  {"name": "Italy - Serie A",             "start_year": 1993},
    "I2":  {"name": "Italy - Serie B",             "start_year": 1996},
}

BASE_URL    = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
OUTPUT_CSV  = "football_data.csv"
OUTPUT_XLSX = "football_data.xlsx"
LOG_FILE    = "logs/update.log"
SLEEP_SECS  = 0.35

CORE_COLUMNS = [
    "League", "LeagueName", "Season",
    "Div", "Date", "Time", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",
    "HTHG", "HTAG", "HTR",
    "HS", "AS", "HST", "AST",
    "HC", "AC", "HF", "AF",
    "HY", "AY", "HR", "AR",
    "B365H", "B365D", "B365A",
    "PSH",   "PSD",   "PSA",
    "MaxH",  "MaxD",  "MaxA",
    "AvgH",  "AvgD",  "AvgA",
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start() -> int:
    today = date.today()
    return today.year if today.month >= 7 else today.year - 1


def fetch_csv(league_code: str, szn: str):
    url = BASE_URL.format(season=szn, league=league_code)
    try:
        r = requests.get(url, timeout=20)
        if r.status_code != 200 or len(r.content) < 50:
            return None, "not_found"
        df = pd.read_csv(StringIO(r.text), on_bad_lines="skip", low_memory=False)
        if df.empty or "HomeTeam" not in df.columns:
            return None, "empty"
        return df, "ok"
    except Exception as exc:
        return None, f"error:{exc}"


def normalize(df: pd.DataFrame, league_code: str, league_name: str, szn: str) -> pd.DataFrame:
    df = df.copy()
    df["League"]     = league_code
    df["LeagueName"] = league_name
    df["Season"]     = szn
    for col in CORE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[CORE_COLUMNS].dropna(subset=["HomeTeam"])


def save_excel(df: pd.DataFrame, path: str) -> None:
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Jogos")
        ws = writer.sheets["Jogos"]
        for col_cells in ws.columns:
            header_len = len(str(col_cells[0].value or ""))
            ws.column_dimensions[col_cells[0].column_letter].width = min(header_len + 4, 28)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    log = logging.getLogger(__name__)

    # Garante que a base existe
    if not os.path.exists(OUTPUT_CSV):
        log.error(
            "Base não encontrada: %s\n"
            "Execute build_database.py primeiro para criar a base histórica.",
            OUTPUT_CSV,
        )
        sys.exit(1)

    # Carrega base existente como strings para preservar formatos originais
    log.info("Carregando base existente: %s", OUTPUT_CSV)
    base_df = pd.read_csv(OUTPUT_CSV, dtype=str)
    log.info("  %d jogos carregados", len(base_df))

    current_year = current_season_start()
    szn          = season_code(current_year)
    log.info("Temporada atual: %s (%d/%d)", szn, current_year, current_year + 1)

    # Baixa temporada atual para cada liga
    new_frames       = []
    updated_leagues  = []

    for league_code, info in LEAGUES.items():
        df, status = fetch_csv(league_code, szn)
        if status != "ok":
            log.warning("  %s %s — %s (ignorado)", league_code, szn, status)
            time.sleep(SLEEP_SECS)
            continue

        df_norm = normalize(df, league_code, info["name"], szn).astype(str)
        new_frames.append(df_norm)
        updated_leagues.append(league_code)
        log.info("  %s %s  ✓  %d jogos", league_code, szn, len(df_norm))
        time.sleep(SLEEP_SECS)

    if not new_frames:
        log.info("Nenhum dado novo obtido. Base não alterada.")
        return

    new_data = pd.concat(new_frames, ignore_index=True)

    # Remove do CSV base as linhas da temporada atual para as ligas atualizadas
    # (serão substituídas pelos dados frescos)
    keep_mask = ~(
        base_df["League"].isin(updated_leagues)
        & (base_df["Season"] == szn)
    )
    base_kept    = base_df[keep_mask]
    rows_removed = len(base_df) - len(base_kept)

    final_df = pd.concat([base_kept, new_data], ignore_index=True)

    rows_added = len(new_data) - rows_removed
    log.info(
        "Base: %d → %d jogos  (▲%d novos, ~%d atualizados)",
        len(base_df), len(final_df), max(rows_added, 0), rows_removed,
    )

    # Salva CSV
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    log.info("CSV salvo: %s", OUTPUT_CSV)

    # Salva Excel
    log.info("Atualizando Excel...")
    save_excel(final_df, OUTPUT_XLSX)
    log.info("Excel salvo: %s", OUTPUT_XLSX)

    log.info("Atualização concluída.")


if __name__ == "__main__":
    main()
