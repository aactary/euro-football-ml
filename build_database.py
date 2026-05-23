"""
build_database.py
Carga histórica completa — executar UMA vez para montar a base.
Gera: football_data.csv  e  football_data.xlsx
"""

import os
import time
import logging
from io import StringIO
from datetime import date

import requests
import pandas as pd

# ---------------------------------------------------------------------------
# Configuração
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

BASE_URL   = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
OUTPUT_CSV  = "football_data.csv"
OUTPUT_XLSX = "football_data.xlsx"
LOG_FILE    = "logs/build.log"
SLEEP_SECS  = 0.35   # pausa entre requests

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

    max_year  = current_season_start()
    all_dfs   = []
    n_files   = 0
    n_rows    = 0
    n_errors  = 0

    total_leagues = len(LEAGUES)
    for idx, (league_code, info) in enumerate(LEAGUES.items(), 1):
        league_name = info["name"]
        years       = range(info["start_year"], max_year + 1)
        log.info("=" * 60)
        log.info("[%d/%d] %s (%s) — %d temporadas",
                 idx, total_leagues, league_name, league_code, len(years))

        for year in years:
            szn = season_code(year)
            df, status = fetch_csv(league_code, szn)

            if status == "ok":
                df_norm = normalize(df, league_code, league_name, szn)
                rows    = len(df_norm)
                all_dfs.append(df_norm)
                n_files += 1
                n_rows  += rows
                log.info("  %s  ✓  %d jogos", szn, rows)
            elif status == "not_found":
                log.debug("  %s  —  não encontrado", szn)
            else:
                log.warning("  %s  ✗  %s", szn, status)
                n_errors += 1

            time.sleep(SLEEP_SECS)

    if not all_dfs:
        log.error("Nenhum dado coletado. Verifique a conexão e tente novamente.")
        return

    log.info("=" * 60)
    log.info("Consolidando %d jogos de %d arquivos...", n_rows, n_files)

    final_df = pd.concat(all_dfs, ignore_index=True)

    log.info("Salvando CSV...")
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    log.info("  %s  (%d linhas)", OUTPUT_CSV, len(final_df))

    log.info("Salvando Excel (pode demorar)...")
    save_excel(final_df, OUTPUT_XLSX)
    log.info("  %s", OUTPUT_XLSX)

    log.info("=" * 60)
    log.info("Concluído.  Jogos: %d  |  Arquivos: %d  |  Erros: %d",
             n_rows, n_files, n_errors)


if __name__ == "__main__":
    main()
