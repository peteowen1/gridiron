# `gridironverse` — Next Steps

1. **Wire `upcoming_nfl_player_props.json` into `C:\dev\betting` Hub (shadow CLV mode):** Price Sportsbet / AU bookie NFL player props (0% commission) against `upcoming_nfl_player_props.json` alt-line ladders for Week 17/18 + 2026-27 NFL Playoffs, logging pre-game quotes + settled outcomes (`oos_proven = False` until real bookie CLV is verified).
2. **Split dedicated QB Rushing Yards head:** Multi-cut audit caught `rushing_yards` QBs (`n = 163`, `+0.98 yds` vs baseline) hurt by pooling with RBs (`n = 2,124`, `-1.83 yds`) due to `snap_ewma_fast = 1.0` confounding; build dedicated QB rushing head (`qb_scrambles_ewma`, `designed_carries_ewma`, `opp_def_sack_ewma`) validated strictly on `2022-2024` WF.
3. **Wire `nfl_depth_charts_all.parquet` starting-lineup & OL/DB injury flags** into Match v5 and Player Props cold-start priors for rookie starters and mid-season trades.
4. **Weather forecast-parity training:** Cache Open-Meteo `historical_forecast` (`lead_days = 1..3`) for outdoor NFL stadiums (matching `sportweather`) to eliminate observed-train vs forecast-serve wind/temp skew.
5. **Register `gridironverse` in `C:\dev\ops\config\verses.json`** (when ready for cross-verse `sync_model_cards.py` leaderboard inclusion) and keep `2027 NFL season` strictly untouched as the frozen confirmation holdout.
