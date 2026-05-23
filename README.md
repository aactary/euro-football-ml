# Europa Ligas — Modelos Preditivos para Futebol Europeu

Sistema de predição de partidas de futebol das principais ligas europeias, baseado em Machine Learning (XGBoost + Poisson Bivariado) e dados históricos do [football-data.co.uk](https://www.football-data.co.uk).

Cobre os mercados de **resultado (W/D/L)**, **gols (Over/Under, Poisson)**, **cartões (Over/Under)** e **dupla chance** com probabilidades calibradas e cálculo de odds justas.

---

## Ligas suportadas

| Código | Liga                          |
|--------|-------------------------------|
| `E0`   | England — Premier League      |
| `E1`   | England — Championship        |
| `F1`   | France — Ligue 1              |
| `F2`   | France — Ligue 2              |
| `D1`   | Germany — Bundesliga          |
| `D2`   | Germany — 2. Bundesliga       |
| `SP1`  | Spain — La Liga               |
| `SP2`  | Spain — La Liga Segunda       |
| `I1`   | Italy — Serie A               |
| `I2`   | Italy — Serie B               |

---

## Stack

- **Python 3.10+**
- pandas, numpy, scipy
- scikit-learn (calibração isotônica, TimeSeriesSplit, pipelines)
- XGBoost (classificação e regressão)
- Optuna (tuning de hiperparâmetros — opcional)
- requests, openpyxl, tqdm, joblib

---

## Instalação

### 1. Clonar o repositório

```bash
git clone https://github.com/<seu-usuario>/europa_ligas.git
cd europa_ligas
```

### 2. Criar ambiente virtual (recomendado)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 3. Instalar dependências

```bash
pip install -r requirements.txt
```

---

## Uso

O fluxo é dividido em três etapas: **(1) montar a base**, **(2) treinar os modelos**, **(3) prever partidas**.

### 1. Montar a base histórica

A base `football_data.csv` **não é versionada** — você gera localmente uma única vez:

```bash
python build_database.py
```

O script baixa todas as temporadas disponíveis das ligas listadas acima desde 1993 (~17 MB). Os arquivos `football_data.csv` e `football_data.xlsx` são gravados na raiz e `logs/build.log` registra o progresso.

Para atualizar apenas a temporada corrente (ex.: via Task Scheduler / cron):

```bash
python update_database.py
```

### 2. Treinar os modelos

Os modelos não são versionados e precisam ser treinados antes da primeira predição:

```bash
# Obrigatórios para predict.py
python src/train_result_model.py        # Resultado (W/D/L)
python src/train_goals_model.py         # Gols (XGB + Poisson Bivariado)

# Opcionais
python src/train_cards_model.py         # Cartões (Over/Under)
python src/train_favorite_model.py      # Dupla Chance do Favorito
python src/train_home_dc_model.py       # Dupla Chance do Mandante
```

Os artefatos são salvos em `models/`.

> Para treinar apenas com ligas específicas, use `--leagues`:
> ```bash
> python src/train_result_model.py --leagues E0 D1 SP1
> ```

### 3. Prever uma partida

Via linha de comando:

```bash
python src/predict.py --home "Arsenal" --away "Chelsea" --league E0
```

Com data e odds de mercado:

```bash
python src/predict.py \
  --home "Real Madrid" --away "Barcelona" --league SP1 \
  --date 2026-10-25 \
  --odds-h 2.10 --odds-d 3.40 --odds-a 3.20
```

Com odds de cartões:

```bash
python src/predict.py \
  --home "Bayern Munich" --away "Dortmund" --league D1 \
  --odds-h 1.55 --odds-d 4.20 --odds-a 5.50 \
  --odds-over35-cards 1.85 --odds-under35-cards 1.90
```

#### Argumentos do `predict.py`

| Argumento              | Obrigatório | Descrição                                          |
|------------------------|-------------|----------------------------------------------------|
| `--home`               | sim         | Nome do time mandante (exato, como no CSV)         |
| `--away`               | sim         | Nome do time visitante                             |
| `--league`             | sim         | Código da liga (`E0`, `D1`, `SP1`, …)              |
| `--date`               | não         | `YYYY-MM-DD` (padrão: hoje)                        |
| `--odds-h/-d/-a`       | não         | Odds 1X2 do mercado                                |
| `--odds-over25/under25`| não         | Odds Over/Under 2.5 gols                           |
| `--odds-over35-cards`  | não         | Odds Over 3.5 cartões totais                       |
| `--odds-under35-cards` | não         | Odds Under 3.5 cartões totais                      |
| `--no-poisson`         | não         | Desativa o modelo Poisson Bivariado                |

### Uso como biblioteca

```python
import sys
sys.path.insert(0, "src")

from predict import predict_match

result = predict_match(
    home_team="Arsenal",
    away_team="Chelsea",
    league="E0",
    date="2026-08-16",
)
print(result)
```

### Tuning de hiperparâmetros (opcional)

```bash
pip install optuna
python src/tune_models.py --model result --trials 100
python src/tune_models.py --model goals --timeout 1800 --leagues E0 D1
```

Parâmetros otimizados são salvos em `models/best_params_*.json` e carregados automaticamente no próximo treino.

---

## Estrutura do projeto

```
europa_ligas/
├── build_database.py          # Baixa base histórica completa
├── update_database.py         # Atualiza a temporada corrente
├── add_italian_leagues.py     # Anexa Serie A e Serie B
├── requirements.txt
├── src/
│   ├── data_loader.py         # Carga e normalização do CSV
│   ├── feature_engineering.py # Elo, rolling stats, H2H, contexto
│   ├── predict.py             # Pipeline unificado de predição
│   ├── train_result_model.py  # W/D/L (XGB + calibração isotônica)
│   ├── train_goals_model.py   # Gols (XGB Poisson + Poisson Bivariado)
│   ├── train_cards_model.py   # Cartões
│   ├── train_favorite_model.py
│   ├── train_home_dc_model.py
│   └── tune_models.py         # Optuna
├── football_data.csv          # (gerado — não versionado)
├── models/                    # (gerados — não versionados)
└── logs/                      # (gerados — não versionados)
```

---

## Fonte dos dados

Todos os dados históricos provêm de [football-data.co.uk](https://www.football-data.co.uk), incluindo resultados, estatísticas de jogo (chutes, escanteios, cartões) e odds de mercado.

---

## Licença

Distribuído sob a licença MIT. Veja `LICENSE` para mais detalhes.

---

## Aviso

Este projeto tem fins educacionais e de pesquisa em modelagem estatística esportiva. Não é uma recomendação de aposta. Use por sua conta e risco.
