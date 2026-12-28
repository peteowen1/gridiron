# CLAUDE.md — `gridironverse` (NFL Player-Level & Weather Modeling)

`gridironverse` is Pete's strictly causal NFL player-level and match-level modeling repository built on free `nflverse` public data (`stats_player_week`, `snap_counts`, `injuries`, `schedules/games`).

## Core Rules
- **Branch discipline:** Always commit on `dev` — never commit directly to `main`; merge via PR (never `--delete-branch`).
- **Data stays out of git:** All downloaded parquets live under `C:\dev\local_odds_cache\nfl\` (gitignored; never commit `.parquet`, `.pkl`, `.rds`, or model caches).
- **Zero leakage:** Every player, team, opponent defense, snap-share, injury-redistribution, and weather feature MUST be computed strictly from games with `gameday < as_of_date` (or strictly prior weeks `season < s | (season == s & week < w)`).
- **Honest OOS benchmarking:** Fit hyperparameters strictly on pre-holdout seasons (`<= 2024`), evaluate strictly out-of-sample on locked `2025–2026` NFL seasons against Vegas closing totals/spreads and player prop distributions (MAE, RMSE, Poisson/NB/Log-Normal CRPS, and real 0% Sportsbet / 6% Betfair AU commission ROI).

## Package Layout
- `src/gridiron_py/ingest.py` — Free `nflverse-data` GitHub Releases parquet downloader (`games`, `stats_player_week`, `snap_counts`, `injuries`).
- `src/gridiron_py/player_props.py` — Strictly causal NFL player prop projection engine (Passing Yards, Rushing Yards, Receiving Yards, Receptions, Anytime TD) with snap-share trends, target-share/red-zone usage, teammate-out usage redistribution, opponent positional defense, and dome/wind/cold weather adjustments.
- `src/gridiron_py/match_model.py` — Strictly causal NFL Weather- & Roster-Adjusted Spread & Total Points model benchmarked against Vegas closing lines.
- `tests/` — Fast offline pytest suite (`PYTHONPATH=src python -m pytest -q`).
