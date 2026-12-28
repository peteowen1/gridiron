# `gridironverse` — Home

Strictly causal, **100% market-free** NFL match and player-prop modeling package (`gridiron_py`) built on free `nflverse` public data (`2018-2026`, including play-by-play, Next Gen Stats, snap counts, injuries, player bios, and depth charts) plus Open-Meteo stadium weather forecasts.

- **Champion models:**
  - **Match v4 (`match_model.py`):** 2-horizon opponent-adjusted Ridge EPA/Margin + QB-replacement & Week 18 rest physics + orientation-symmetric Logistic/GH-Student-t ML (`0.62276` LL locked 2025-26, `slope = 1.010`) + Huber Total Points.
  - **Player Props v2 (`player_props.py`):** 6 core props (`passing_yards`, `passing_tds`, `rushing_yards`, `receiving_yards`, `receptions`, `anytime_td`), 3-family ensemble (`35%` Linear + `35%` Tweedie LGBM + `30%` CatBoost) with proper sport-physics predictive distributions (Zero-Aware Gamma, MLE Negative Binomial, Heteroscedastic Student-t, calibrated Bernoulli) beating homoscedastic Normal CRPS on `5/5` continuous/count props (`-3.5%` to `-6.8%` CRPS).
- **Governance & ledger:** [`model-card.json`](../model-card.json) | [`ARCHITECTURE.md`](../ARCHITECTURE.md) | [`research-experiments-log.md`](research-experiments-log.md)
- **Data & live export cache (out of git):** `C:\dev\local_odds_cache\nfl\` (`upcoming_nfl_match_predictions.json`, `upcoming_nfl_player_props.json`, `gridiron_oos_scorecard_2025_2026.json`).
- **Quick commands:**
  - Tests: `$env:PYTHONPATH='src'; python -m pytest -v`
  - Full OOS scorecard: `python scripts/benchmark_oos.py`
  - Live upcoming export: `python scripts/run_pipeline.py --export --live-weather`
