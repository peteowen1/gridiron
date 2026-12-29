# `gridironverse` — Home

Strictly causal, **100% market-free** NFL match and player-prop modeling package (`gridiron_py`) built on free `nflverse` public data (`2018-2026`, including play-by-play, Next Gen Stats, snap counts, injuries, player bios, and depth charts) plus Open-Meteo stadium weather forecasts.

- **Champion models:**
  - **Dual-Track EPV & WP/WPA (`epv.py`, `wpa.py`):** 7-class agnostic `epv_geo` (beats `nflfastR` OOS `-0.00276` MLL on `75,134` plays) + tactical `epv_full`; monotone agnostic `wp_neutral` (beats `nflfastR` `wp`, `ECE = 0.0105`, powers fair clutch `wpa_neutral`) + market-free Match-v4-anchored `wp_full` (`-0.02394` LL vs neutral).
  - **22-Man Two-Platoon Bayesian `xRAPM` (`xrapm.py`):** Exact 11-on-11 play-level `pbp_participation` (`2018-2025`) + live `2026` snap-fraction extension + Rich SPM prior + Bayesian `lambda_pos` (`r = 0.395` all / `0.508` off / `0.588` QB temporal stability across 5,874 player-sides).
  - **xG-Style Expected-Outcome Skill Models (`skill_models.py`):** 5 locked `2025-2026` OOS-verified models (`xFG`, `xPunt`, `xComp` & `xYAC` both beating `nflfastR`, `xRY`, `xDisrupt`) producing Empirical-Bayes & 22-man attributed position leaderboards for **Kickers, Punters, QBs, WRs/TEs, OL-Adjusted RBs, Run-Blocking OL, Pass-Blocking OL, EDGE/DL Pass-Rushers, & Run-Stopping Front-7** (`nfl_skill_ratings_*.parquet`).
  - **Match v5 (`match_model.py`):** 2-horizon opponent-adjusted Ridge EPA/Margin + strictly causal 22-Man `xRAPM` non-QB starter injury-replacement (`xrapm_nonqb_missing_diff`) + QB-replacement & Week 18 rest physics + orientation-symmetric Logistic/GH-Student-t ML (`0.62073` LL locked 2025-26, `gap +0.01354`, `p = 0.067`; 5.7% OOS logit blend beats Vegas Close `0.60714` vs `0.60720`) + Huber Total Points.
  - **Player Props v2.3 (`player_props.py`):** 6 core props (`passing_yards`, `passing_tds`, `rushing_yards`, `receiving_yards`, `receptions`, `anytime_td`), 3-family ensemble (`35/35/30` Tweedie/CB + `55/25/20` RMSE/CB for passing), clean 38-feature QB-only `Normal` passing (`58.05` MAE locked 2025-26, TUNE MAE `54.84` beats BF Close `55.37`), ultra-fast role + unified `2018-2026` RB depth-chart promotion + OL/Front-7 `xRAPM` `Normal-Gamma` rushing (`22.20` MAE locked 2025-26, RB `-2.41`, TUNE MAE `27.81` beats BF Close `27.86`), Zero-Aware Gamma receiving yards, and MLE NegBin counts (5/5 continuous/count props beat homoscedastic CRPS).
- **Governance & ledger:** [`model-card.json`](../model-card.json) | [`ARCHITECTURE.md`](../ARCHITECTURE.md) | [`research-experiments-log.md`](research-experiments-log.md)
- **Data & live export cache (out of git):** `C:\dev\local_odds_cache\nfl\` (`upcoming_nfl_match_predictions.json`, `upcoming_nfl_player_props.json`, `gridiron_oos_scorecard_2025_2026.json`).
- **Quick commands:**
  - Tests: `$env:PYTHONPATH='src'; python -m pytest -v`
  - Full OOS scorecard: `python scripts/benchmark_oos.py`
  - Live upcoming export: `python scripts/run_pipeline.py --export --live-weather`
