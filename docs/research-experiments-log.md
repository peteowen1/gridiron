# `gridironverse` Research & Experiments Log

Strictly governed by `C:\dev\MODELING-PLAYBOOK.md` Principles 0-5. All feature selection, model-family comparisons, and hyperparameter tuning were performed strictly on pre-holdout expanding walk-forward seasons (`2021-2024` / `2022-2024`). The locked `2025-2026` confirmation holdout was scored once after architecture freeze; the `2027` NFL season is reserved as the untouched frozen holdout.

---

## 1. Shipped Improvements

| # | Model / Feature | Validation Sample | OOS Result / Effect Size | Verdict |
|---|---|---|---|---|
| **M-01** | **Batched Two-Horizon Opponent-Adjusted Ridge Team Ratings** (`ratings.py`: Margin, Points, Non-Garbage EPA/play, Pass/Rush EPA, Success Rate, Pace + diagonal posterior epistemic SE) | `2021-2024` Expanding WF (`n = 1,139`) | Cut ML LogLoss from v1 `0.63634` -> `0.63111` (`-0.00523` raw GH) and slashed feature build to `7.5s` across 9 seasons | **SHIPPED** |
| **M-02** | **QB Replacement Shock (`qb_drop_diff`, `backup_qb_diff`, cold-start prior `-0.09`) + Week 18 Resting-Starters Physics (`wk18_rest_diff`, `stakes_diff`)** | `2021-2024` Expanding WF (`n = 1,139`) | Exposed 6/10 worst Vegas disagreements as Wk 18 / backup-QB games; drove calibration slope `0.875 -> 0.989` and ML LL `0.63380 -> 0.63124` | **SHIPPED** |
| **M-03** | **Lean 11-Feature Orthogonal Anti-Symmetric Margin + Direct Anti-Symmetric Logistic (`l2=40`) + 7-pt GH Student-t (`df=18`) 65/35 Blend (`tr>=2018 Wk5+`)** | `2021-2024` Expanding WF (`n = 1,139`) & Locked `2025-2026` (`n = 524`) | Dev WF ML LL `0.63634 -> 0.62627` (**`-0.01007` vs v1**, cutting Vegas gap by `39%`), calibration slope **`1.012`**. Confirmed on Locked `2025-2026`: ML LL **`0.62276`** vs Vegas `0.60720` (`slope = 1.010`), Margin MAE **`9.757`** (`-0.186` vs v1 `9.943`) | **SHIPPED** |
| **M-04** | **Huber-Robust Symmetric Total Points (`alpha=30, eps=1.35`) + Wind Excess Hinge (`max(0, wind - 10)`)** | `2021-2024` Expanding WF (`n = 1,139`) | Dev WF Total MAE `10.513 -> 10.460` (`-0.053` pts vs v1, RMSE `13.174`), cutting gap to Vegas (`10.285`) by `23%` | **SHIPPED** |
| **P-01** | **O(1) Recursive Scalar EWMA + PBP Red-Zone/Inside-10/Goal-Line Shares + Weekly NGS (`week >= 1`) + Player Bio + Ridge Opp Def + Newly-Out (<=35d) Injury & Practice-Status Features + 6th Prop (`passing_tds`)** | `2022-2024` Expanding WF (`n = 16,229` player-weeks) | 100% market-free (`script_source="model"`): `passing_yards` `-6.59` MAE vs base, `rushing_yards` `-1.86`, `anytime_td` `-0.0122` LL; zero Vegas lines required | **SHIPPED** |
| **P-02** | **Domain-Physics Predictive Distributions (`distributions.py`: Zero-Aware Heteroscedastic Gamma for Rush/Rec Yards, MLE Negative Binomial for Receptions & Passing TDs, Heteroscedastic Student-t for Passing Yards)** | `2022-2024` WF & Locked `2025-2026` (`n = 1,209-5,815`) | Beats homoscedastic Normal CRPS on **5/5 props (100%)**: Locked `2025-2026` CRPS gains: `passing_tds` **`-6.8%`**, `receiving_yards` **`-4.6%`** (`-0.714`), `rushing_yards` **`-4.0%`** (`-0.659`), `receptions` **`-3.5%`** (`-0.039`), `passing_yards` **`-0.154`** | **SHIPPED** |
| **P-03** | **3-Family Market-Free Ensemble (`35% Linear + 35% Tweedie LightGBM p=1.3 + 30% CatBoost`) Anchored on Expanding V4 Match Script** | `2022-2024` WF & Locked `2025-2026` (`n = 1,209-10,040`) | Beat Linear, L2-LGBM, CatBoost, AND the Vegas-script 2-family model on 5/6 props on Dev WF. Confirmed on Locked `2025-2026` (`100% market-free`): `passing_yards` **`63.374` MAE** (`-4.42` vs v1, `-9.10` vs base), `passing_tds` **`0.883`**, `rushing_yards` **`23.017`**, `receiving_yards` **`21.333`**, `receptions` **`1.530`**, `anytime_td` **`0.45907` LL** (`ECE = 0.0171`) | **SHIPPED** |

---

## 2. Tested & Rejected Hypotheses

| # | Hypothesis | Sample | Why Rejected | Verdict |
|---|---|---|---|---|
| **R-01** | **LightGBM Residual Head on Match Margin & Total** (`use_lgbm_residual=True`, `w=0.20, 0.35`) | `2021-2024` WF (`n = 1,139`) | Overfit noisy 536-1,060 game NFL samples: hurt ML LL (`0.63433 -> 0.63529 / 0.63625`) and Total MAE (`10.525 -> 10.550 / 10.573`) | **REJECTED** |
| **R-02** | **Post-Hoc OOF `TemperatureCalibrator` on Match Moneyline** | `2021-2024` WF (`n = 1,139`) | Fitting 2-param logit calibrator on only 2-3 prior NFL seasons hurt OOS ML LL by `+0.0027` (`0.63111 -> 0.63380`); direct regularized logistic + GH Student-t achieves `slope = 1.010` natively without post-hoc calibration | **REJECTED** |
| **R-03** | **Full 24-Feature Match Model (`ridge_pace_expected`, `travel_adv`, `altitude_km`, `both_short_rest`, `qb_cold_sum`)** | `2021-2024` WF (`n = 1,139`) | Market-residual X-ray flagged `ridge_pace_expected` (`t = -17.88`) and `qb_cold_sum` (`t = +10.21`) as high-variance/double-counted drag; pruning to 11 orthogonal features improved Margin MAE, Total MAE, and ML LL simultaneously | **REJECTED** |
| **R-04** | **Huber / Blowout-Capped (`+-21`) Margin Regression** (`HuberRegressor(alpha=80..250)`, `clip21`) | `2021-2024` WF (`n = 1,139`) | Under-predicted true margin scale (`slope = 1.19..1.50`), hurting Margin MAE (`10.094 -> 10.157..10.366`) and GH ML LL (`0.63008 -> 0.63495+`). Kept Huber strictly for Total Points (`alpha = 30`) where it won by `-0.053` MAE | **REJECTED** |
| **R-05** | **LightGBM Huber Objective for Continuous Yardage Props** (`objective="huber"`) | `2022-2024` WF (`n = 1,982-9,640`) | Default LGBM Huber (`alpha=1.0`) collapsed yardage tails (`passing_yards` MAE `64.11 -> 78.86`, `rushing_yards` `22.92 -> 27.84`). Tweedie (`p=1.3`) dominated every continuous/count prop cleanly | **REJECTED** |
| **R-06** | **Vegas Closing Game Script inside Champion Player Props** (`script_source="market"`) | `2022-2024` WF (`n = 16,229`) | Violates `market_free = True` rule and creates train/serve mismatch before lines open (e.g., Week 18). Our 100% market-free 3-family ensemble with V4 expanding match script actually outperformed the Vegas-script 2-family model on 5/6 props | **REJECTED** |

---

## 3. Known Open Findings & Research Queue

1. **Dedicated QB Rushing Yards Head (`rushing_yards` position split):** Locked `2025-2026` position cuts exposed that pooling 93% RBs with 7% QBs hurt QB rushing yards (`n = 163`, `+0.984` yds vs baseline) while crushing RBs (`n = 2,124`, `-1.831` yds) because QBs play `98%` of offensive snaps. Next iteration should fit a dedicated QB rushing model using `qb_scrambles_ewma`, `designed_carries_ewma`, and `opp_def_sack_ewma`.
2. **Historical Sportsbet / AU Bookie & Betfair NFL Player Prop Closing Archive:** Collect live pre-game Sportsbet NFL player prop snapshots + settled outcomes via `C:\dev\betting` to run true market-residual regressions and CLV verification on NFL player props (0% commission).
3. **Depth Charts & Roster-Wide Starting-Lineup Injury Impact:** Wire `nfl_depth_charts_all.parquet` (`depth_team == 1` starter flags across OL/WR/CB/EDGE) into both the Match Model and Player Props cold-start priors (rookie starters & mid-season trades).
4. **Weather Forecast-Parity Training:** Replace historical observed kickoff wind/temp with Open-Meteo `historical_forecast` (`lead_days = 1..3`) via `sportweather` conventions to eliminate observed-train vs forecast-serve weather skew.
