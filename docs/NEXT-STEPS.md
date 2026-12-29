# `gridironverse` — Next Steps

1. **Wire `upcoming_nfl_player_props.json` into `C:\dev\betting` Hub (live Sportsbet 0% / Betfair AU CLV tracking):** Start with `receiving_yards` (profitable all 4 seasons 2023-2026), `passing_yards` (`+7.8%` @ 0% SB locked 2025-26), and newly upgraded v2.2 `rushing_yards` (TUNE MAE `27.81` beats BF Close `27.86`, locked 2025-26 `-2.42` RB MAE).
2. **Add Dual-Track `xComp` (CPOE) & `xFG` terminal models** plus interactive `inthegame-blog` NFL EPV/WPA/xRAPM leaderboard export parquets (matching `torp` / `panna` R2 blog pipeline).
3. **Weather forecast-parity training:** Cache Open-Meteo `historical_forecast` (`lead_days = 1..3`) for outdoor NFL stadiums (matching `sportweather`) to eliminate observed-train vs forecast-serve wind/temp skew.
4. **Register `gridironverse` in `C:\dev\ops\config\verses.json`** for cross-verse `sync_model_cards.py` leaderboard inclusion, keeping **`2027 NFL season`** strictly untouched as the frozen confirmation holdout.
