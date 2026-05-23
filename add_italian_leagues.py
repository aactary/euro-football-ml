"""
add_italian_leagues.py
Baixa histórico completo de I1 (Serie A, desde 1993) e I2 (Serie B, desde 1996)
e anexa ao football_data.csv existente, sem re-baixar ligas já presentes.
"""

import os
import time
import logging
from io import StringIO

import requests
import pandas as pd

ITALIAN_LEAGUES = {
    "I1": {"name": "Italy - Serie A", "start_year": 1993},
    "I2": {"name": "Italy - Serie B", "start_year": 1996},
}

BASE_URL    = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"
OUTPUT_CSV  = "football_data.csv"
OUTPUT_XLSX = "football_data.xlsx"
LOG_FILE    = "logs/add_italian.log"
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


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start() -> int:
    from datetime import date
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


def main():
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

    if not os.path.exists(OUTPUT_CSV):
        log.error("Base nao encontrada: %s — execute build_database.py primeiro.", OUTPUT_CSV)
        return

    log.info("Carregando base existente...")
    base_df = pd.read_csv(OUTPUT_CSV, dtype=str)
    log.info("  %d jogos na base atual", len(base_df))

    # Identifica temporadas já presentes para cada liga italiana (evita duplicatas)
    existing = {}
    for code in ITALIAN_LEAGUES:
        mask = base_df["League"] == code
        existing[code] = set(base_df.loc[mask, "Season"].dropna().unique())
        log.info("  %s: %d temporadas ja presentes", code, len(existing[code]))

    max_year = current_season_start()
    new_dfs  = []
    n_ok = n_skip = n_err = 0

    for league_code, info in ITALIAN_LEAGUES.items():
        log.info("=" * 50)
        log.info("Baixando %s (%s)...", info["name"], league_code)
        for year in range(info["start_year"], max_year + 1):
            szn = season_code(year)
            if szn in existing[league_code]:
                log.debug("  %s  %s  ja existe, pulando", league_code, szn)
                n_skip += 1
                continue

            df, status = fetch_csv(league_code, szn)
            if status == "ok":
                df_norm = normalize(df, league_code, info["name"], szn)
                new_dfs.append(df_norm)
                log.info("  %s  %s  ok  %d jogos", league_code, szn, len(df_norm))
                n_ok += 1
            elif status == "not_found":
                log.debug("  %s  %s  nao encontrado", league_code, szn)
            else:
                log.warning("  %s  %s  erro: %s", league_code, szn, status)
                n_err += 1
            time.sleep(SLEEP_SECS)

    if not new_dfs:
        log.info("Nenhum dado novo para adicionar.")
        return

    new_data = pd.concat(new_dfs, ignore_index=True)
    log.info("=" * 50)
    log.info("Novos jogos baixados: %d", len(new_data))

    final_df = pd.concat([base_df, new_data.astype(str)], ignore_index=True)
    log.info("Total final: %d jogos", len(final_df))

    log.info("Salvando CSV...")
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    log.info("Salvando Excel (pode demorar)...")
    save_excel(final_df, OUTPUT_XLSX)

    log.info("Concluido.  Novos: %d  |  Pulados: %d  |  Erros: %d", n_ok, n_skip, n_err)


if __name__ == "__main__":
    main()
