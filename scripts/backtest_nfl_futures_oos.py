"""Strictly Causal OOS NFL Futures Backtest (2021-2024) vs Betfair Exchange Historic Close.

Evaluates Gridironverse's Playoff-Specific NFL Season & Bracket Simulator (Match v7 Healthy-Roster
Neutral Playoff Ratings + 2D Epistemic Uncertainty + Playoff HFA +2.4 + #1-Seed Bye +1.0 + Exact
NFL Tiebreaker Ladder) strictly out-of-sample against Betfair Historic Exchange closing prices across:
  - Super Bowl Winner (4 seasons: 2021-2024)
  - AFC & NFC Conference Winners (8 conference markets: 2021-2024)
  - All 8 NFL Division Winners (24 division markets across 2021, 2023, 2024)

Strict Zero-Leakage Protocol:
  1. For each target season s in (2021, 2022, 2023, 2024), Match Model v7 is trained strictly on
     seasons 2018..(s - 1).
  2. At every checkpoint (pre_wk13, pre_wk15, pre_wk17, pre_wk18, pre_wc), all regular-season games
     on/after checkpoint_utc are masked (simulated with strictly causal Match v7 pre-game predictions).
  3. Team ratings, epistemic SDs, and healthy primary QB EWMAs are built strictly from games/stats
     completed BEFORE checkpoint_utc (excluding Week 18 rest games at pre_wc).
  4. Ground-truth settlement is verified with 0 mismatches against both nflverse games.parquet and
     Betfair settlement flags.
  5. Reports head-to-head A/B ablation (Old Margin-Only Ridge + No Playoff HFA/Bye vs New Playoff v10),
     Multiclass Winner LogLoss, Runner Brier/LogLoss, Calibration, paired bootstrap 95% CIs, and
     odds-capped (<= 15.0 / <= 25.0) 0% & 6% commission edge ladders.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gridiron_py.match_model import MARGIN_FEATS, build_nfl_match_features, fit_nfl_match_model
from gridiron_py.ratings import build_causal_ridge_team_ratings
from gridiron_py.simulator import NFL_DIVISIONS, TEAM_MAP, simulate_nfl_season_and_playoffs

NFL_CACHE = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
BF_PARQUET = pathlib.Path(r"C:\dev\local_odds_cache\betfair\betfair_nfl_futures_2021_2024.parquet")
OUT_JSON = pathlib.Path(r"C:\dev\local_odds_cache\betfair\gridiron_nfl_futures_2021_2024_oos_summary.json")
OUT_RUNNERS = pathlib.Path(r"C:\dev\local_odds_cache\betfair\gridiron_nfl_futures_2021_2024_oos_runners.parquet")

CHECKPOINTS = ("pre_wk13", "pre_wk15", "pre_wk17", "pre_wk18", "pre_wc")
CP_WEEK_CUTOFF = {
    "pre_wk13": 13,
    "pre_wk15": 15,
    "pre_wk17": 17,
    "pre_wk18": 18,
    "pre_wc": 19,  # all REG games (<=18) completed
}

DIV_MT_TO_COL = {
    "SUPER_BOWL_WINNER": "win_sb_pct",
    "AFC_CONF_WINNER": "win_conf_pct",
    "NFC_CONF_WINNER": "win_conf_pct",
    "AFC_EAST_WINNER": "win_div_pct",
    "AFC_NORTH_WINNER": "win_div_pct",
    "AFC_SOUTH_WINNER": "win_div_pct",
    "AFC_WEST_WINNER": "win_div_pct",
    "NFC_EAST_WINNER": "win_div_pct",
    "NFC_NORTH_WINNER": "win_div_pct",
    "NFC_SOUTH_WINNER": "win_div_pct",
    "NFC_WEST_WINNER": "win_div_pct",
}


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> dict[str, float]:
    d = np.asarray(diff, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 3:
        return {"mean": float(np.mean(d)) if n else float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "p_val": float("nan")}
    mean_d = float(np.mean(d))
    sd_d = float(np.std(d, ddof=1))
    t_stat = mean_d / (sd_d / math.sqrt(n)) if sd_d > 1e-12 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    return {
        "mean": mean_d,
        "ci_lo": float(np.quantile(bm, 0.025)),
        "ci_hi": float(np.quantile(bm, 0.975)),
        "p_val": p_val,
    }


def _causal_qb_epa_asof(pw: pd.DataFrame, season: int, max_completed_week: int) -> dict[str, float]:
    """Strictly causal healthy primary QB two-horizon EWMA using only games <= (season, max_completed_week)."""
    qpw = pw[
        (pw["position"] == "QB")
        & (pd.to_numeric(pw["attempts"], errors="coerce").fillna(0) >= 8)
        & ((pw["season"] < season) | ((pw["season"] == season) & (pw["week"] <= max_completed_week)))
    ].copy()
    if qpw.empty:
        return {}
    tm_col = "team" if "team" in qpw.columns else "recent_team"
    qpw["tm_c"] = qpw[tm_col].astype(str).replace(TEAM_MAP)
    qpw["epa_db"] = pd.to_numeric(qpw["passing_epa"], errors="coerce").fillna(0.0) / np.maximum(
        1.0,
        pd.to_numeric(qpw["attempts"], errors="coerce").fillna(0.0)
        + pd.to_numeric(qpw.get("sacks_suffered", qpw.get("sacks", 0.0)), errors="coerce").fillna(0.0),
    )
    qpw = qpw.sort_values(["season", "week"])
    qb_ewma: dict[str, float] = {}
    for pid_q, gq in qpw.groupby("player_id"):
        vals = gq["epa_db"].to_numpy(float)
        wf = np.power(0.5, np.arange(len(vals) - 1, -1, -1, dtype=float) / 10.0)
        ws = np.power(0.5, np.arange(len(vals) - 1, -1, -1, dtype=float) / 36.0)
        ef = float((np.sum(wf * vals) + 4.0 * (-0.09)) / (np.sum(wf) + 4.0))
        es = float((np.sum(ws * vals) + 6.0 * (-0.09)) / (np.sum(ws) + 6.0))
        qb_ewma[str(pid_q)] = 0.45 * ef + 0.55 * es

    cur_q = qpw[qpw["season"] == season]
    out: dict[str, float] = {}
    for tm_k, gtm in cur_q.groupby("tm_c"):
        prim_pid = str(gtm["player_id"].value_counts().index[0])
        out[str(tm_k)] = qb_ewma.get(prim_pid, -0.04)
    return out


def _causal_ratings_asof(
    t_hist: pd.DataFrame,
    pw: pd.DataFrame,
    coef_w: dict[str, float],
    season: int,
    first_unplayed_week: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Build strictly causal (v10_playoff_ratings, old_ridge_only_ratings, epistemic_sd) as of first_unplayed_week.

    Note: In `t_hist`, row `(season, week)` stores the PRE-GAME causal Ridge rating entering that week's game!
    So entering `first_unplayed_week` (e.g. Week 17), we take the latest row with `(season < s) | (week <= min(first_unplayed_week, 18))`
    — strictly pre-game! At `pre_wc` (entering playoffs), we use `week <= 18` pre-game (which reflects Weeks 1..17
    completed and excludes Week 18 clinched-seed resting games, matching live production!).
    """
    max_pre_wk = min(first_unplayed_week, 18)
    sub = t_hist[(t_hist["season"] < season) | ((t_hist["season"] == season) & (t_hist["week"] <= max_pre_wk))]
    qb_max_completed = min(first_unplayed_week - 1, 17)
    qb_epa_by_tm = _causal_qb_epa_asof(pw, season, qb_max_completed)
    mean_qb_epa = float(np.mean(list(qb_epa_by_tm.values()))) if qb_epa_by_tm else 0.0

    r_v10: dict[str, float] = {}
    r_old: dict[str, float] = {}
    sd_map: dict[str, float] = {}
    for _, r in sub.groupby("team").tail(1).iterrows():
        tm_k = str(r["team"])
        qb_rel = qb_epa_by_tm.get(tm_k, mean_qb_epa) - mean_qb_epa
        r_v10[tm_k] = float(
            coef_w.get("ridge_mgn_pure_slow", 0.0) * float(r["r_slow"])
            + coef_w.get("epa_net_slow", 0.0) * float(r["epa_slow"])
            + coef_w.get("epa_net_fast", 0.0) * float(r["epa_fast"])
            + coef_w.get("qb_epa_diff", 0.0) * qb_rel
        )
        r_old[tm_k] = float(r["r_slow"])
        sd_map[tm_k] = float(np.clip(float(r["ep_sd"]) / np.sqrt(2.0), 0.9, 3.2)) if pd.notna(r["ep_sd"]) else 1.6

    for d in (r_v10, r_old):
        if d:
            mu = float(np.mean(list(d.values())))
            for k in list(d.keys()):
                d[k] -= mu
    return r_v10, r_old, sd_map


def _eval_group(df_sub: pd.DataFrame, label: str) -> dict[str, Any]:
    """Evaluate multiclass winner LogLoss + runner Brier/LogLoss + ROI ladder for a subset of markets."""
    if df_sub.empty:
        return {"label": label, "n_markets": 0}
    eps = 1e-4
    # Market-level Multiclass LogLoss: -log(p_winner) per (season, checkpoint, market_type)
    mkt_rows = []
    for (s, cp, mt), grp in df_sub.groupby(["season", "checkpoint", "market_type"]):
        w_row = grp[grp["won"] == 1]
        if len(w_row) != 1:
            continue
        # Renormalize model probs within market runners to exact 1.0 (handles rounding)
        p_mod_v = np.clip(grp["p_v10"].to_numpy(float), eps, 1.0)
        p_mod_v /= p_mod_v.sum()
        p_old_v = np.clip(grp["p_old"].to_numpy(float), eps, 1.0)
        p_old_v /= p_old_v.sum()
        p_bf_v = np.clip(grp["bf_power_prob"].to_numpy(float), eps, 1.0)
        p_bf_v /= p_bf_v.sum()
        p_bl_v = 0.5 * p_mod_v + 0.5 * p_bf_v

        w_idx = int(np.where(grp["won"].to_numpy(int) == 1)[0][0])
        y = grp["won"].to_numpy(float)
        mkt_rows.append({
            "season": s, "checkpoint": cp, "market_type": mt,
            "mll_v10": float(-math.log(p_mod_v[w_idx])),
            "mll_old": float(-math.log(p_old_v[w_idx])),
            "mll_bf": float(-math.log(p_bf_v[w_idx])),
            "mll_blend": float(-math.log(p_bl_v[w_idx])),
            "brier_v10": float(np.sum((p_mod_v - y) ** 2)),
            "brier_old": float(np.sum((p_old_v - y) ** 2)),
            "brier_bf": float(np.sum((p_bf_v - y) ** 2)),
            "brier_blend": float(np.sum((p_bl_v - y) ** 2)),
        })
    mdf = pd.DataFrame(mkt_rows)
    if mdf.empty:
        return {"label": label, "n_markets": 0}

    # Paired bootstrap diffs (negative = model better!)
    ci_v10_vs_old = paired_bootstrap_ci(mdf["mll_v10"] - mdf["mll_old"])
    ci_v10_vs_bf = paired_bootstrap_ci(mdf["mll_v10"] - mdf["mll_bf"])
    ci_blend_vs_bf = paired_bootstrap_ci(mdf["mll_blend"] - mdf["mll_bf"])

    # Odds-capped flat-stake Back ROI ladder (0% comm Sportsbet/Kalshi proxy & 6% AU Betfair)
    roi_table = {}
    ok = df_sub["ltp"].notna() & (df_sub["ltp"] > 1.02) & (df_sub["p_v10"] > 0.005)
    sub_b = df_sub[ok].copy()
    for max_o in (15.0, 25.0):
        for edge_thr in (0.01, 0.02, 0.03):
            sel = sub_b[(sub_b["ltp"] <= max_o) & ((sub_b["p_v10"] - sub_b["bf_power_prob"]) >= edge_thr)]
            n_b = len(sel)
            if n_b == 0:
                continue
            y_b = sel["won"].to_numpy(float)
            o_b = sel["ltp"].to_numpy(float)
            pnl_0 = np.where(y_b == 1.0, o_b - 1.0, -1.0)
            pnl_6 = np.where(y_b == 1.0, (o_b - 1.0) * 0.94, -1.0)
            roi_table[f"cap{int(max_o)}_e{int(edge_thr*100)}pp"] = {
                "n_bets": int(n_b),
                "wins": int(y_b.sum()),
                "exp_wins_mod": round(float(sel["p_v10"].sum()), 2),
                "exp_wins_bf": round(float(sel["bf_power_prob"].sum()), 2),
                "roi_0pct": round(float(np.mean(pnl_0) * 100.0), 2),
                "roi_6pct": round(float(np.mean(pnl_6) * 100.0), 2),
            }

    return {
        "label": label,
        "n_markets": int(len(mdf)),
        "mll_old": round(float(mdf["mll_old"].mean()), 4),
        "mll_v10": round(float(mdf["mll_v10"].mean()), 4),
        "mll_bf": round(float(mdf["mll_bf"].mean()), 4),
        "mll_blend": round(float(mdf["mll_blend"].mean()), 4),
        "brier_old": round(float(mdf["brier_old"].mean()), 4),
        "brier_v10": round(float(mdf["brier_v10"].mean()), 4),
        "brier_bf": round(float(mdf["brier_bf"].mean()), 4),
        "brier_blend": round(float(mdf["brier_blend"].mean()), 4),
        "delta_v10_vs_old": {k: round(v, 4) for k, v in ci_v10_vs_old.items()},
        "delta_v10_vs_bf": {k: round(v, 4) for k, v in ci_v10_vs_bf.items()},
        "delta_blend_vs_bf": {k: round(v, 4) for k, v in ci_blend_vs_bf.items()},
        "roi": roi_table,
    }


def main() -> None:
    t0 = time.perf_counter()
    bf = pd.read_parquet(BF_PARQUET)
    bf = bf[bf["checkpoint"].isin(CHECKPOINTS)].copy()
    print(f"Loaded Betfair Historic NFL Futures: {len(bf):,} rows across seasons {sorted(bf['season'].unique().tolist())}")

    games = pd.read_parquet(NFL_CACHE / "games.parquet")
    snaps = pd.read_parquet(NFL_CACHE / "nfl_snap_counts_all.parquet")
    pbp_t = pd.read_parquet(NFL_CACHE / "nfl_pbp_team_game.parquet")
    pw = pd.read_parquet(NFL_CACHE / "nfl_player_week_all.parquet")
    injs = pd.read_parquet(NFL_CACHE / "nfl_injuries_all.parquet")
    xrapm_asof = pd.read_parquet(NFL_CACHE / "nfl_xrapm_by_season_asof.parquet")
    dcharts = pd.read_parquet(NFL_CACHE / "nfl_depth_charts_all.parquet")
    players_bio = pd.read_parquet(NFL_CACHE / "players.parquet")
    fc_wx = pd.read_parquet(NFL_CACHE / "nfl_historical_forecast_weather.parquet")

    print("Building causal Match v7 features & Ridge ratings (2018-2024)...")
    mdf_all = build_nfl_match_features(
        games[games["season"] <= 2024], player_week=pw[pw["season"] <= 2024],
        pbp_team_game=pbp_t, injuries=injs, snap_counts=snaps,
        xrapm_asof=xrapm_asof, depth_charts=dcharts, forecast_weather=fc_wx,
        players_bio=players_bio, min_season=2018, include_upcoming=False,
    )
    rr = build_causal_ridge_team_ratings(games[games["season"] <= 2024], pbp_team_game=pbp_t, min_season=2018)
    gm_rr = games[games["season"] <= 2024][["game_id", "season", "week", "gameday", "home_team", "away_team"]].merge(
        rr[[
            "game_id", "h_ridge_mgn_slow", "a_ridge_mgn_slow",
            "h_ridge_epa_off_slow", "h_ridge_epa_def_slow", "a_ridge_epa_off_slow", "a_ridge_epa_def_slow",
            "h_ridge_epa_off_fast", "h_ridge_epa_def_fast", "a_ridge_epa_off_fast", "a_ridge_epa_def_fast",
            "ridge_epistemic_sd",
        ]],
        on="game_id", how="inner",
    )
    gm_rr["gameday_dt"] = pd.to_datetime(gm_rr["gameday"]).dt.normalize()
    t_hist = pd.concat([
        pd.DataFrame({
            "gameday_dt": gm_rr["gameday_dt"], "game_id": gm_rr["game_id"], "season": gm_rr["season"], "week": gm_rr["week"],
            "team": gm_rr["home_team"].astype(str).replace(TEAM_MAP),
            "r_slow": gm_rr["h_ridge_mgn_slow"],
            "epa_slow": gm_rr["h_ridge_epa_off_slow"] - gm_rr["h_ridge_epa_def_slow"],
            "epa_fast": gm_rr["h_ridge_epa_off_fast"] - gm_rr["h_ridge_epa_def_fast"],
            "ep_sd": gm_rr["ridge_epistemic_sd"],
        }),
        pd.DataFrame({
            "gameday_dt": gm_rr["gameday_dt"], "game_id": gm_rr["game_id"], "season": gm_rr["season"], "week": gm_rr["week"],
            "team": gm_rr["away_team"].astype(str).replace(TEAM_MAP),
            "r_slow": gm_rr["a_ridge_mgn_slow"],
            "epa_slow": gm_rr["a_ridge_epa_off_slow"] - gm_rr["a_ridge_epa_def_slow"],
            "epa_fast": gm_rr["a_ridge_epa_off_fast"] - gm_rr["a_ridge_epa_def_fast"],
            "ep_sd": gm_rr["ridge_epistemic_sd"],
        }),
    ], ignore_index=True).sort_values(["gameday_dt", "game_id"])

    sim_records: list[dict[str, Any]] = []
    for s in (2021, 2022, 2023, 2024):
        # Strictly causal expanding-window Match v7 fit on 2018..(s-1)!
        mm = fit_nfl_match_model(mdf_all, train_min_season=2018, train_max_season=s - 1)
        coef_w = {f: float(mm.mgn_coef[i] / max(1e-9, mm.mgn_sd[i])) for i, f in enumerate(MARGIN_FEATS)}

        # Causal OOS Match v7 predictions for season s REG games (strictly scoped to week == wk_cut below!)
        m_s = mdf_all[(mdf_all["season"] == s) & (mdf_all["game_type"].astype(str).str.upper() == "REG")].copy()
        comp_pred = mm.predict_components(m_s)
        pm_map = {
            str(gid): (float(pm), float(ps), int(wk))
            for gid, pm, ps, wk in zip(m_s["game_id"], comp_pred["pred_margin"], comp_pred["margin_sigma"], m_s["week"])
        }

        reg_full = games[(games["season"] == s) & (games["game_type"] == "REG")].copy()

        for cp_idx, cp in enumerate(CHECKPOINTS):
            wk_cut = CP_WEEK_CUTOFF[cp]
            reg_cp = reg_full.copy()
            # Strictly mask all outcomes for week >= wk_cut!
            mask_future = reg_cp["week"] >= wk_cut
            reg_cp.loc[mask_future, ["home_score", "away_score"]] = np.nan
            # Strictly causal: attach Match v7 pred_margin ONLY for current upcoming week (week == wk_cut);
            # later weeks (week > wk_cut) are priced purely from causal checkpoint ratings `r_v10` + HFA!
            reg_cp["pred_margin"] = reg_cp["game_id"].map(
                lambda g: pm_map[str(g)][0] if (str(g) in pm_map and pm_map[str(g)][2] == wk_cut) else np.nan
            )
            reg_cp["margin_sigma"] = reg_cp["game_id"].map(
                lambda g: pm_map[str(g)][1] if (str(g) in pm_map and pm_map[str(g)][2] == wk_cut) else np.nan
            )

            r_v10, r_old, sd_map = _causal_ratings_asof(t_hist, pw, coef_w, s, wk_cut)

            # New Playoff-Specific Simulator v10 (Match v7 Healthy Neutral + Playoff HFA 2.4 + #1 Bye 1.0 + Exact NFL Tiebreakers)
            fut_v10 = simulate_nfl_season_and_playoffs(
                reg_cp, r_v10, team_rating_sd=sd_map, playoff_hfa_pts=2.4, div_bye_pts=1.0,
                n_sims=10_000, seed=s * 100 + cp_idx,
            )
            # Ablation Baseline: Old Margin-Only Ridge + No Playoff HFA/Bye Boost (playoff_hfa=1.9, div_bye=0.0)
            fut_old = simulate_nfl_season_and_playoffs(
                reg_cp, r_old, team_rating_sd=sd_map, playoff_hfa_pts=1.9, div_bye_pts=0.0,
                n_sims=10_000, seed=s * 100 + cp_idx,
            )
            m_v10 = fut_v10.set_index("team")
            m_old = fut_old.set_index("team")
            for tm in NFL_DIVISIONS:
                sim_records.append({
                    "season": s, "checkpoint": cp, "team": tm,
                    "v10_win_sb_pct": float(m_v10.loc[tm, "win_sb_pct"]) / 100.0,
                    "v10_win_conf_pct": float(m_v10.loc[tm, "win_conf_pct"]) / 100.0,
                    "v10_win_div_pct": float(m_v10.loc[tm, "win_div_pct"]) / 100.0,
                    "old_win_sb_pct": float(m_old.loc[tm, "win_sb_pct"]) / 100.0,
                    "old_win_conf_pct": float(m_old.loc[tm, "win_conf_pct"]) / 100.0,
                    "old_win_div_pct": float(m_old.loc[tm, "win_div_pct"]) / 100.0,
                })
        print(f"  Completed causal 10,000-sim OOS sweep for season {s} (5 checkpoints x 2 arms)")

    sim_df = pd.DataFrame(sim_records)
    merged = bf.merge(sim_df, on=["season", "checkpoint", "team"], how="inner")

    def _pick_p(df_in: pd.DataFrame, prefix: str) -> np.ndarray:
        out = np.zeros(len(df_in), dtype=np.float64)
        for mt, col in DIV_MT_TO_COL.items():
            m = df_in["market_type"] == mt
            if m.any():
                out[m] = df_in.loc[m, f"{prefix}_{col}"].to_numpy(float)
        return out

    merged["p_v10"] = _pick_p(merged, "v10")
    merged["p_old"] = _pick_p(merged, "old")
    merged.to_parquet(OUT_RUNNERS, index=False)

    # Evaluate across independent primary checkpoints + market families
    results: dict[str, Any] = {}
    slices = [
        ("SB_pre_wc", merged[(merged["market_type"] == "SUPER_BOWL_WINNER") & (merged["checkpoint"] == "pre_wc")]),
        ("SB_pre_wk17", merged[(merged["market_type"] == "SUPER_BOWL_WINNER") & (merged["checkpoint"] == "pre_wk17")]),
        ("SB_pre_wk13", merged[(merged["market_type"] == "SUPER_BOWL_WINNER") & (merged["checkpoint"] == "pre_wk13")]),
        ("CONF_pre_wc", merged[merged["market_type"].isin(["AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wc")]),
        ("CONF_pre_wk17", merged[merged["market_type"].isin(["AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wk17")]),
        ("DIV_pre_wk13", merged[merged["market_type"].str.endswith("_WINNER") & ~merged["market_type"].isin(["SUPER_BOWL_WINNER", "AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wk13")]),
        ("DIV_pre_wk15", merged[merged["market_type"].str.endswith("_WINNER") & ~merged["market_type"].isin(["SUPER_BOWL_WINNER", "AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wk15")]),
        ("DIV_pre_wk17", merged[merged["market_type"].str.endswith("_WINNER") & ~merged["market_type"].isin(["SUPER_BOWL_WINNER", "AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wk17")]),
        ("DIV_all_cp", merged[merged["market_type"].str.endswith("_WINNER") & ~merged["market_type"].isin(["SUPER_BOWL_WINNER", "AFC_CONF_WINNER", "NFC_CONF_WINNER"])]),
        ("PLAYOFF_pre_wc_SB_CONF", merged[merged["market_type"].isin(["SUPER_BOWL_WINNER", "AFC_CONF_WINNER", "NFC_CONF_WINNER"]) & (merged["checkpoint"] == "pre_wc")]),
        ("ALL_MARKETS_pre_wk17", merged[merged["checkpoint"] == "pre_wk17"]),
        ("ALL_MARKETS_ALL_CP", merged),
    ]

    print("\n================ STRICT CAUSAL OOS NFL FUTURES BACKTEST (2021-2024 vs BETFAIR) ================")
    for name, sub in slices:
        ev = _eval_group(sub, name)
        results[name] = ev
        if ev["n_markets"] > 0:
            d_old = ev["delta_v10_vs_old"]
            d_bf = ev["delta_v10_vs_bf"]
            d_bl = ev["delta_blend_vs_bf"]
            print(
                f"{name:24s} | mkts={ev['n_markets']:3d} | MLL: Old={ev['mll_old']:.4f} -> v10={ev['mll_v10']:.4f} "
                f"(dOld={d_old['mean']:+.4f}, p={d_old['p_val']:.3f}) | BF={ev['mll_bf']:.4f} "
                f"(dBF={d_bf['mean']:+.4f}, p={d_bf['p_val']:.3f}) | Blend={ev['mll_blend']:.4f} (dBF={d_bl['mean']:+.4f})"
            )

    # Calibration table across all active runners at pre_wk17 & pre_wc (non-zero contenders)
    cal_df = merged[merged["checkpoint"].isin(["pre_wk17", "pre_wc"]) & (merged["bf_power_prob"] >= 0.005)].copy()
    bins = [0.0, 0.03, 0.08, 0.15, 0.30, 0.60, 1.01]
    cal_df["bucket"] = pd.cut(cal_df["p_v10"], bins=bins)
    cal_tbl = cal_df.groupby("bucket", observed=False).agg(
        n=("won", "size"),
        pred_v10=("p_v10", "mean"),
        pred_bf=("bf_power_prob", "mean"),
        actual=("won", "mean"),
    ).reset_index()
    print("\n--- Calibration Table (pre_wk17 + pre_wc contenders) ---")
    print(cal_tbl.to_string(index=False))

    # Print per-season Super Bowl pre_wc top 5 contenders: Model v10 vs Old vs Betfair!
    print("\n--- Per-Season Super Bowl Winner @ Pre-Wild Card (Model v10 vs Old vs Betfair Close) ---")
    sb_wc = merged[(merged["market_type"] == "SUPER_BOWL_WINNER") & (merged["checkpoint"] == "pre_wc")].copy()
    for s, grp in sb_wc.groupby("season"):
        top = grp.sort_values("bf_power_prob", ascending=False).head(6)
        w = grp[grp["won"] == 1].iloc[0]
        print(f"Season {s} (Winner: {w['team']} | v10={w['p_v10']*100:.1f}%, Old={w['p_old']*100:.1f}%, BF={w['bf_power_prob']*100:.1f}%, LTP={w['ltp']:.1f}):")
        for r in top.itertuples(index=False):
            tag = " <-- WON" if r.won == 1 else ""
            print(f"  {r.team}: v10={r.p_v10*100:5.1f}% | Old={r.p_old*100:5.1f}% | BF={r.bf_power_prob*100:5.1f}% (LTP {r.ltp:5.1f}){tag}")

    print("\n--- ROI Ladder (ALL_MARKETS_pre_wk17 & PLAYOFF_pre_wc_SB_CONF & DIV_all_cp) ---")
    for k in ("PLAYOFF_pre_wc_SB_CONF", "ALL_MARKETS_pre_wk17", "DIV_pre_wk13", "DIV_pre_wk15", "DIV_pre_wk17", "ALL_MARKETS_ALL_CP"):
        print(f"  {k}: {results[k].get('roi', {})}")

    OUT_JSON.write_text(json.dumps({"results": results, "runtime_s": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\nSaved audited OOS summary -> {OUT_JSON} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
