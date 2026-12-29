# `gridironverse` — Next Steps

1. **Wire `upcoming_nfl_player_props.json` into `C:\dev\betting` Hub (live Sportsbet 0% / Betfair AU CLV tracking):** Start with `receiving_yards` (already beating Betfair Close 50/50 & profitable all 4 seasons 2023-2026) plus re-scored v2.1 `passing_yards`, `rushing_yards`, and `anytime_td`.
2. **Wire causal 22-Man `xRAPM` injury-replacement value (`xrapm_pts_per_game`) & `nfl_depth_charts_all.parquet`** into Match Model v5 (pricing exact points lost when starting LT/EDGE/CB1/WR1/QB are ruled Out/Doubtful) and Player Props cold-start priors.
3. **Add Dual-Track `xComp` (CPOE) & `xFG` terminal models** plus interactive `inthegame-blog` NFL EPV/WPA/xRAPM leaderboard export parquets (matching `torp` / `panna` R2 blog pipeline).
4. **Weather forecast-parity training:** Cache Open-Meteo `historical_forecast` (`lead_days = 1..3`) for outdoor NFL stadiums (matching `sportweather`) to eliminate observed-train vs forecast-serve wind/temp skew.
5. **Register `gridironverse` in `C:\dev\ops\config\verses.json`** for cross-verse `sync_model_cards.py` leaderboard inclusion, keeping **`2027 NFL season`** strictly untouched as the frozen confirmation holdout.
