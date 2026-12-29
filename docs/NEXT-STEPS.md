# `gridironverse` — Next Steps

1. **Wire `upcoming_nfl_player_props.json` into `C:\dev\betting` Hub (0%-commission Sportsbet shadow/CLV tracking):** Start with `passing_yards` v2.3 (`+7.28%` / `+5.57%` exB locked 2025-26, 3 straight winning years, beats Betfair Close MAE across 4 seasons `55.14` vs `55.21`).
2. **Optional Props v2.4 (`receiving_yards` + `anytime_td` `2023-2024` Betfair TUNE pass):** Scope clean WR/TE/RB-only features + `Normal-Gamma` to balance Over/Under on `receiving_yards` (`+9.79%` @ 0% SB locked 2025-26) and audit `anytime_td` (`n = 6,129` TUNE runners).
3. **Interactive `inthegame-blog` NFL Leaderboard Export:** Publish compact R2 parquets from `nfl_xrapm_ratings.parquet` and all `13` `nfl_skill_ratings_*.parquet` leaderboards (Kickers, Punters, QBs, WRs/TEs, RBs, Gap-Weighted OL, EDGE/IDL Pass-Rushers, 3-Part Off-Ball LBs, CBs, and Safeties) matching `torp`/`panna`.
4. **Weather forecast-parity training & `ops` registration:** Cache Open-Meteo `historical_forecast` (`lead_days = 1..3`) before 2027 NFL season and register `gridironverse` in `C:\dev\ops\config\verses.json`, keeping **`2027 NFL season`** strictly untouched as frozen holdout.
