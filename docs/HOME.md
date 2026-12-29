# `gridironverse` — Home

Strictly causal, **100% market-free** NFL match and player-prop modeling package (`gridiron_py`) built on free `nflverse` public data (`2018-2026`, including play-by-play, Next Gen Stats, snap counts, injuries, player bios, and depth charts) plus Open-Meteo stadium weather forecasts.

- **Champion models:**
  - **Dual-Track EPV & WP/WPA (`epv.py`, `wpa.py`):** 7-class agnostic `epv_geo` (beats `nflfastR` OOS `-0.00276` MLL on `75,134` plays) + tactical `epv_full`; monotone agnostic `wp_neutral` (beats `nflfastR` `wp`, `ECE = 0.0105`, powers fair clutch `wpa_neutral`) + market-free Match-v4-anchored `wp_full` (`-0.02394` LL vs neutral).
  - **22-Man Two-Platoon Bayesian `xRAPM` (`xrapm.py`):** Exact 11-on-11 play-level `pbp_participation` (`2018-2025`) + live `2026` snap-fraction extension + Rich SPM prior + Bayesian `lambda_pos` (`r = 0.400` all / `0.504` off / `0.562` QB temporal stability across 5,874 player-sides in `6.0s`).
  - **Match v4 (`match_model.py`):** 2-horizon opponent-adjusted Ridge EPA/Margin + QB-replacement & Week 18 rest physics + orientation-symmetric Logistic/GH-Student-t ML (`0.62276` LL locked 2025-26, `slope = 1.010`) + Huber Total Points.
  - **Player Props v2.1 (`player_props.py`):** 6 core props (`passing_yards`, `passing_tds`, `rushing_yards`, `receiving_yards`, `receptions`, `anytime_td`), 3-family ensemble (`35%` Linear + `35%` Tweedie LGBM + `30%` CatBoost), starting-QB passing parity, RB-split Student-t rushing + QB fallback, Zero-Aware Gamma receiving yards (beats Betfair Close 50/50 & profitable all 4 years), and MLE NegBin counts.
- **Governance & ledger:** [`model-card.json`](../model-card.json) | [`ARCHITECTURE.md`](../ARCHITECTURE.md) | [`research-experiments-log.md`](research-experiments-log.md)
- **Data & live export cache (out of git):** `C:\dev\local_odds_cache\nfl\` (`upcoming_nfl_match_predictions.json`, `upcoming_nfl_player_props.json`, `gridiron_oos_scorecard_2025_2026.json`).
- **Quick commands:**
  - Tests: `$env:PYTHONPATH='src'; python -m pytest -v`
  - Full OOS scorecard: `python scripts/benchmark_oos.py`
  - Live upcoming export: `python scripts/run_pipeline.py --export --live-weather`
