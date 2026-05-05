# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

```bash
# Environment setup
uv sync                                          # Install all dependencies
cp .env.example .env                             # Configure API keys

# Data initialization
python init_data.py --codes top100               # Quick init (~10 min, CSI300 sample)
python init_data.py --codes all                  # Full market (~1-2 hrs, 5000+ stocks)

# Daily operations
python main.py                                   # Generate today's report
python main.py --date 2026-02-28                 # Specify date
python main.py --update-data                     # Fetch fresh data first
python main.py --no-llm                          # Skip LLM (rules only, faster)
python main.py --provider kimi                   # Override LLM provider

# Backtesting
python backtest.py --start 2025-01-01 --end 2025-12-31
python backtest.py --start 2025-01-01 --end 2025-12-31 --capital 300000

# Model training (LightGBM)
python train.py --start 2023-01-01 --forward-days 5 --output scoring/models/lgbm_v2.txt

# macOS scheduler (daily at 17:30)
bash scheduler.sh install                        # Enable automation
bash scheduler.sh status                         # Check logs
bash scheduler.sh run                            # Test immediate run
```

## Architecture

```
Data Layer → Feature Layer → Scoring Layer → Capital Layer → LLM Layer → Report Layer
```

**Data flow**: `akshare` fetches raw market data → stored in SQLite (metadata/fundamentals) and per-stock Parquet files (`data/db/parquet/{code}.parquet`) → `UniverseManager` applies 3-layer filtering (hard → fundamental → trend) to reduce 5000+ stocks to ~500 candidates → feature pipeline computes technical + fundamental + market sentiment indicators → scorer ranks candidates → `CapitalManager` applies position constraints → LLM enriches top picks → Markdown report output.

### Key Design Patterns

**Pluggable Scorers** (`scoring/`): All scorers inherit `BaseScorer` (`scoring/base.py`) and implement `score(features: pd.DataFrame) -> pd.Series` returning scores in `[-10, 10]`. Switch via `config.yaml` → `scoring.mode: rule|lgbm|ensemble`. `EnsembleScorer` blends scorers with configurable weights.

**Multi-Provider LLM** (`llm/`): All providers inherit `BaseLLM` (`llm/base.py`). `LLMFactory` (`llm/factory.py`) uses lazy loading and singleton pattern. Claude uses native Anthropic SDK; Kimi/GLM/DeepSeek use OpenAI-compatible API. Switch via `config.yaml` → `llm.provider` or `--provider` flag.

**Capital Management** (`portfolio/capital.py`): `CapitalManager.evaluate()` checks affordability before including any recommendation. Results in `OrderStatus`: `BUYABLE` | `WARN_EXPENSIVE` (1 lot > single-stock budget) | `SKIP_TOO_EXPENSIVE` (1 lot > total capital, filtered out entirely). Score tiers in config map to position percentages.

**Backtest Engine** (`backtest/engine.py`): Pure time-replay — for each trading day, runs the same filter → score → signal → trade pipeline as production. Uses next-day open price for execution. Costs: commission 万三 (0.03%), stamp duty 千一 (0.1%), slippage 千二 (0.2%).

### Configuration

All strategy parameters live in `config/config.yaml`. The `config/` package loads YAML and merges `.env` API keys at import time. Key sections:
- `capital`: total funds, position limits, stop-loss/take-profit thresholds, score tier → position% mapping
- `universe`: listing age, volume, market cap, PE ratio filters
- `technical` / `fundamental`: indicator parameters
- `scoring`: mode, ensemble weights, `top_n`, `min_score_to_show`
- `llm`: provider, model name, API base URL

### Data Storage

- **SQLite** (`data/db/stocks.db`): `stock_list`, `fundamental`, `market_sentiment`, `daily_meta` tables — for structured queries
- **Parquet** (`data/db/parquet/`): one file per stock for daily OHLC — columnar, Snappy-compressed, efficient for time-series slices
- Both paths are git-ignored; `init_data.py` bootstraps them from scratch

### Extending the System

- **Add a scorer**: subclass `BaseScorer`, implement `score()`, register in `scoring/__init__.py`
- **Add an LLM provider**: subclass `BaseLLM`, implement `chat()`, add to `llm/factory.py` + `llm/providers/`
- **Tune strategy**: edit `config/config.yaml`, then re-run `backtest.py` to validate
- **No test suite**: strategy validation is done via backtesting (`backtest.py`)
