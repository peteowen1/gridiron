# `gridironverse` Architecture

Strictly causal, 100% market-free NFL match and player-prop modeling package (`gridiron_py`) built on free `nflverse-data` GitHub Releases parquets and Open-Meteo stadium forecasts.

## 1. Data Topology & Local Cache (`C:\dev\local_odds_cache\nfl\`)

All raw datasets, distilled play-by-play tables, scorecards, and live exports stay strictly outside git in `C:\dev\local_odds_cache\nfl\`.

```text
nflverse-data GitHub Releases (2018-2026)
 ├── schedules/games.parquet                 -> games.parquet (1999-2026 schedules, scores, closing lines)
 ├── stats_player/stats_player_week_{yr}     -> nfl_player_week_all.parquet (150 cols, 9 seasons)
 ├── snap_counts/snap_counts_new_{yr}        -> nfl_snap_counts_all.parquet (offense_pct / snaps)
 ├── injuries/injuries_{yr}                  -> nfl_injuries_all.parquet (report_status + practice_status)
 ├── players/players.parquet                 -> players.parquet (birth_date, rookie_season, draft_pick)
 ├── nextgen_stats/ngs_{pass,rush,rec}       -> ngs_*.parquet (strictly filtered to week >= 1!)
 ├── depth_charts/depth_charts_{yr}          -> nfl_depth_charts_all.parquet
 └── pbp/play_by_play_{yr}.parquet           -> distill_pbp_aggregates()
                                                  ├── nfl_pbp_team_game.parquet (4,932 rows x 57 cols)
                                                  └── nfl_pbp_player_game.parquet (48,677 rows x 38 cols)
```

## 2. Package Modules (`src/gridiron_py/`)

| Module | Responsibility | Key Invariants |
|---|---|---|
| `ingest.py` | Downloads 9 seasons (`2018-2026`) of `nflverse` parquets and distills raw PBP into compact team-game (non-garbage EPA/play, pass/rush EPA, PROE, pace, sack rate, red-zone trips, ST EPA) and player-game (red-zone/inside-10/goal-line shares, deep targets, scrambles, designed carries) caches. | Atomic `.tmp` writes; zero git pollution. |
| `weather.py` | Canonical 32-team NFL stadium registry (lat/lon, elevation, roof type, timezone), great-circle travel/altitude helper, roof enclosure zeroing, and live Open-Meteo hourly kickoff forecast fetcher. | Dome/closed roofs force `wind = 0, cold = 0`. |
| `ratings.py` | Batched two-horizon opponent-adjusted Ridge Margin + coupled Offense/Defense solver (Points, Non-Garbage EPA, Pass/Rush EPA, Success Rate, Explosive Rate, Pace) with offseason decay and exact diagonal inverse-Hessian epistemic SE. | Strictly `gameday < current_gameday`; franchise relocation continuity (`OAK->LV`, `SD->LAC`, `STL->LA`). |
| `distributions.py` | Sport-physics predictive distributions: Heteroscedastic `HeteroscedasticSigmaModel`, Zero-Aware Gamma (rushing/receiving yards), MLE Negative Binomial (receptions, passing TDs), Student-t + 7-point Gauss-Hermite quadrature (passing yards, match margin/total), OOS `TemperatureCalibrator`, and Sportsbet alt-line ladder builder. | Probability bounds `[0.005, 0.995]`; monotonic decreasing alt-line ladders. |
| `evaluation.py` | Power-method 2-way devigging (`devig_power_pair`), paired bootstrap 95% CIs, OOS logit-blend alpha test, market-residual regression X-ray, ECE/calibration slope, exact Normal/Gamma/NegBin CRPS, and odds-capped (`<= 8.0`) honest betting edge ladders (0% Sportsbet / 6% Betfair AU). | Zero market leakage into models; Vegas lines benchmark-only. |
| `match_model.py` | **Champion v4 Match Model:** 11 anti-symmetric Margin features + 11 symmetric Total features, QB-replacement & Week 18 resting-starter physics, Huber-robust Total regression (`alpha=30`), anti-symmetric Ridge Margin + Direct Anti-Symmetric Logistic (`l2=40`) blended 65/35 with 7-pt GH Student-t (`df=18`), plus `build_expanding_match_script()` for market-free downstream props. | Exact neutral-site orientation symmetry (`margin(A,H) == -margin(H,A)`, `WP(A,H) + WP(H,A) == 1`); `market_free = True`. |
| `player_props.py` | **Champion v2.1 Player Props Engine (6 props):** O(1) recursive scalar EWMA feature builder (`passing_yards`, `passing_tds`, `rushing_yards`, `receiving_yards`, `receptions`, `anytime_td`), starting-QB passing filter, RB-split Student-t rushing + QB EWMA fallback, Anytime TD multiplicative RZ interactions, 3-family ensemble (35% Linear + 35% Tweedie LGBM `p=1.3` + 30% CatBoost), and `build_upcoming_player_features()` / `predict_upcoming_props()`. | Strict `gameday < current_gameday`; newly-out (`<=35d`) teammate redistribution; Out/Doubtful players excluded from live slate. |
| `epv.py` | **Dual-Track NFL Expected Points (`epv_geo` + `epv_full`):** 7-class next-score LightGBM (`epv_geo`, 100% agnostic sole rating ledger, beats `nflfastR` OOS `-0.00276` MLL on `75,134` plays) + market-free team-strength tactical overlay (`epv_full`). | Zero team/player identity in `epv_geo`; handles missing rare classes and half/turnover boundaries cleanly. |
| `wpa.py` | **Dual-Track NFL Win Probability & WPA (`wp_neutral` + `wp_full`):** Monotone-constrained agnostic `wp_neutral` (beats `nflfastR` `wp` OOS, `ECE = 0.0105`, powers fair clutch `wpa_neutral`) + Match-v4-anchored `wp_full` (`-0.02394` LL vs neutral). | Monotonic in `score_differential` & `exp_score_diff`; `market_free = True`. |
| `xrapm.py` | **Play-by-Play Credit, Rich SPM, & 22-Man Two-Platoon Bayesian `xRAPM`:** Air/YAC pass credit splitting, defensive stop credit, rich multi-stat SPM prior, and sparse LSQR 22-man play-level xRAPM (`pbp_participation` 2018-2025 + `snap_counts` 2026 live extension) with Bayesian `lambda_pos` (`r = 0.400` all / `0.504` off / `0.562` QB). | Strictly uses Track A `delta_epv_geo` & `wpa_neutral`; positive defensive beta = better defense. |

## 3. Production Scripts (`scripts/`)

- `scripts/run_pipeline.py` — Unified CLI entrypoint (`--sync`, `--xrapm`, `--benchmark`, `--export`, `--live-weather`).
- `scripts/build_epv_wpa_xrapm.py` — Builds and benchmarks Dual-Track EPV/WPA, player credit (`nfl_player_epv_wpa_credit.parquet`), and 22-man Bayesian xRAPM (`nfl_xrapm_ratings.parquet`).
- `scripts/benchmark_oos.py` — Locked `2025-2026` confirmation holdout + 6-season (`2021-2026`) expanding WF multi-cut diagnostic scorecard -> `gridiron_oos_scorecard_2025_2026.json`.
- `scripts/export_upcoming.py` — Fits on all completed games and exports live upcoming fixtures + 6-prop alt-line ladders to `upcoming_nfl_match_predictions.json` and `upcoming_nfl_player_props.json` (ready for `C:\dev\betting` Hub).
