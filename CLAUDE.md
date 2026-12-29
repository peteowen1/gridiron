# CLAUDE.md — `gridironverse` (NFL Match & Player-Prop Modeling)

`gridironverse` is Pete's strictly causal, **100% market-free** NFL match and player-level prop modeling repository built on free `nflverse` public data (`games`, `stats_player_week`, `play_by_play`, `snap_counts`, `injuries`, `players`, `nextgen_stats`, `depth_charts`) and Open-Meteo stadium forecasts.

## Core Rules
- **Branch discipline:** Always commit on `dev` — never commit directly to `main`; merge via PR (never `--delete-branch`).
- **Data stays out of git:** All downloaded parquets, distilled PBP caches, scorecards, and live JSON exports live under `C:\dev\local_odds_cache\nfl\` (gitignored; never commit `.parquet`, `.pkl`, `.rds`, or model caches).
- **Zero leakage & market-free discipline:** Every player, team Ridge rating, PBP red-zone share, NGS metric (strictly `week >= 1` — never `week == 0` season totals!), injury redistribution, and weather feature MUST be computed strictly from games with `gameday < current_gameday`. Vegas lines/odds are **benchmark-only**; champion models must pass `market_free = True`.
- **Honest OOS & frozen holdout:** Fit & tune hyperparameters strictly on pre-holdout expanding walk-forward seasons (`<= 2024`); locked `2025-2026` is our confirmation holdout; **`2027 NFL season`** is the untouched frozen holdout named in `model-card.json`.

## Package Layout
- `src/gridiron_py/ingest.py` — `nflverse-data` downloader (`2018-2026`) + fast PBP distillation (`nfl_pbp_team_game.parquet`, `nfl_pbp_player_game.parquet`).
- `src/gridiron_py/weather.py` — 32-stadium NFL registry (coords, elevation, roof, timezone), travel/altitude helper, and live Open-Meteo kickoff forecasts.
- `src/gridiron_py/ratings.py` — Batched two-horizon opponent-adjusted Ridge Margin & Offense/Defense EPA/Points/Success-Rate/Pace ratings with diagonal epistemic SE.
- `src/gridiron_py/distributions.py` — Heteroscedastic sigma, Zero-Aware Gamma, MLE Negative Binomial, Student-t + 7-pt Gauss-Hermite quadrature, OOS temperature calibration, and Sportsbet alt-line ladders.
- `src/gridiron_py/evaluation.py` — Power-method devigging, paired bootstrap 95% CIs, OOS logit-blend alpha test, market-residual regression X-ray, CRPS, ECE/slope, and odds-capped betting ladders.
- `src/gridiron_py/match_model.py` — Champion v4 orientation-symmetric Match Model (Margin, Huber Total, Logistic+GH Student-t ML, Spread Cover, Over/Under, expanding match script).
- `src/gridiron_py/player_props.py` — Champion v2.1 6-prop 3-family ensemble (`Linear + Tweedie LGBM + CatBoost`) with starting-QB parity, RB-split Student-t rushing + QB fallback, O(1) recursive EWMA state, and live upcoming feature builder.
- `src/gridiron_py/epv.py` — Dual-Track NFL Expected Points (`epv_geo` 7-class agnostic rating ledger + `epv_full` tactical overlay).
- `src/gridiron_py/wpa.py` — Dual-Track NFL Win Probability & WPA (`wp_neutral` monotone agnostic + `wp_full` market-free Match-v4-anchored).
- `src/gridiron_py/xrapm.py` — Play-by-play air/YAC credit, rich multi-stat SPM prior, and 22-man two-platoon Bayesian `xRAPM` (`pbp_participation` 2018-2025 + `snap_counts` 2026 extension).
- `scripts/run_pipeline.py`, `scripts/build_epv_wpa_xrapm.py`, `scripts/benchmark_oos.py`, `scripts/export_upcoming.py` — Unified CLI, EPV/WPA/xRAPM builder, multi-cut diagnostic scorecard, and Betting-Hub-ready upcoming JSON exporters.
- `tests/test_gridiron_py.py` — Causality, market-free invariance, orientation symmetry, distribution, weather/exporter, and real E2E OOS test suite (`$env:PYTHONPATH='src'; python -m pytest -v`).
