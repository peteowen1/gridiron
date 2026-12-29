"""Playbook-grade locked 2025-2026 confirmation holdout & multi-cut diagnostic scorecard for gridironverse.

Evaluates strictly market-free Champion v4 Match Model and v2 3-Family Player Props Engine (6 props):
  - Paired bootstrap 95% CIs vs Power-devigged Vegas Close (Moneyline, Spread, Total) and player baselines.
  - Multi-cut breakdowns: Season, Week Phase, Roof/Wind, Favorite Deciles, Position, Top 8 Disagreements.
  - OOS Logit-Blend Alpha test (fit on 2021-2024 WF, scored on locked 2025-2026).
  - Honest odds-capped (<= 8.0) Betting Edge Ladders at 0% Sportsbet & 6% Betfair AU commission.
  - Proper Distribution CRPS vs Homoscedastic Normal across all continuous/count player props.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gridiron_py import (
    MARGIN_FEATS,
    NFL_CACHE_DIR,
    NFLMatchConfig,
    NFLPropConfig,
    PROP_SPECS,
    TOTAL_FEATS,
    betting_edge_ladder,
    binary_logloss,
    build_causal_nfl_player_features,
    build_causal_ridge_team_ratings,
    build_expanding_match_script,
    build_nfl_match_features,
    calibration_diagnostics,
    evaluate_nfl_match_oos,
    evaluate_nfl_player_props_oos,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
    fit_oos_logit_blend,
    market_residual_regression,
    paired_bootstrap_diff,
)
from gridiron_py.player_props import _prop_feature_matrix, _prop_filter


def load_local_nfl_tables(cache_dir: pathlib.Path = NFL_CACHE_DIR) -> dict[str, pd.DataFrame | None]:
    def _opt(name: str) -> pd.DataFrame | None:
        p = cache_dir / name
        return pd.read_parquet(p) if p.exists() else None

    return {
        "games": pd.read_parquet(cache_dir / "games.parquet"),
        "player_week": pd.read_parquet(cache_dir / "nfl_player_week_all.parquet"),
        "snap_counts": _opt("nfl_snap_counts_all.parquet"),
        "injuries": _opt("nfl_injuries_all.parquet"),
        "pbp_team": _opt("nfl_pbp_team_game.parquet"),
        "pbp_player": _opt("nfl_pbp_player_game.parquet"),
        "players": _opt("players.parquet"),
        "ngs_passing": _opt("ngs_passing.parquet"),
        "ngs_rushing": _opt("ngs_rushing.parquet"),
        "ngs_receiving": _opt("ngs_receiving.parquet"),
        "depth_charts": _opt("nfl_depth_charts_all.parquet"),
        "xrapm_asof": _opt("nfl_xrapm_by_season_asof.parquet"),
    }


def main() -> None:
    t0 = time.perf_counter()
    tbl = load_local_nfl_tables()
    games = tbl["games"]
    assert games is not None and tbl["player_week"] is not None

    # 1) Match Model v6: 2021-2024 Dev WF + Locked 2025-2026 Confirmation Holdout (with W1-6 Bottom-Up Roster Blend)
    mdf = build_nfl_match_features(
        games, player_week=tbl["player_week"], pbp_team_game=tbl["pbp_team"],
        injuries=tbl["injuries"], snap_counts=tbl["snap_counts"], xrapm_asof=tbl["xrapm_asof"],
        depth_charts=tbl["depth_charts"], min_season=2018,
    )

    # Expanding WF across 2021-2026 (strictly train < s for every season s!)
    wf_parts: list[pd.DataFrame] = []
    for s in (2021, 2022, 2023, 2024, 2025, 2026):
        m = fit_nfl_match_model(mdf, train_min_season=2018, train_max_season=s - 1)
        te = mdf[(mdf["season"] == s) & mdf["total_line"].notna() & mdf["spread_line"].notna() & mdf["actual_margin"].notna()].copy()
        if te.empty:
            continue
        c = m.predict_components(te)
        te["pred_total"] = c["pred_total"]
        te["pred_margin"] = c["pred_margin"]
        te["pred_wp"] = c["home_win_prob"]
        te["mgn_sigma"] = c["margin_sigma"]
        te["tot_sigma"] = c["total_sigma"]
        te["p_home_cover"] = m.predict_cover_prob(te, te["spread_line"].to_numpy(float))
        te["p_over"] = m.predict_over_prob(te, te["total_line"].to_numpy(float))
        wf_parts.append(te)
    wf = pd.concat(wf_parts, ignore_index=True)

    # Locked 2025-2026 single-fit (Train <= 2024) AND expanding-WF 2025-2026
    mm_locked = fit_nfl_match_model(mdf, train_min_season=2018, train_max_season=2024)
    mev_locked = evaluate_nfl_match_oos(mm_locked, mdf, test_min_season=2025)

    print("=" * 78)
    print("LOCKED 2025-2026 NFL MATCH MODEL v5 vs VEGAS CLOSE (Train <= 2024, market_free=True)")
    print("=" * 78)
    for k, v in mev_locked.items():
        print(f"  {k:24s}: {v}")

    # Full 6-season Expanding WF (2021-2026) & Locked 2025-2026 Expanding WF
    print("\n=== EXPANDING WALK-FORWARD MATCH SCORECARD (2021-2026) ===")
    for lbl, sub in [("2021-2024 Dev WF", wf[wf["season"] <= 2024]), ("2025-2026 Locked WF", wf[wf["season"] >= 2025]), ("2021-2026 All 6-Yr WF", wf)]:
        ok = sub["home_win"].notna() & sub["vegas_home_wp"].notna()
        y_ml = sub.loc[ok, "home_win"].to_numpy(float)
        ll_m = binary_logloss(y_ml, sub.loc[ok, "pred_wp"].to_numpy(float))
        ll_v = binary_logloss(y_ml, sub.loc[ok, "vegas_home_wp"].to_numpy(float))
        b = paired_bootstrap_diff(ll_m, ll_v)
        cal = calibration_diagnostics(y_ml, sub.loc[ok, "pred_wp"].to_numpy(float))
        mmae = float(np.mean(np.abs(sub["actual_margin"] - sub["pred_margin"])))
        vmae = float(np.mean(np.abs(sub["actual_margin"] - sub["spread_line"])))
        tmae = float(np.mean(np.abs(sub["actual_total"] - sub["pred_total"])))
        vtmae = float(np.mean(np.abs(sub["actual_total"] - sub["total_line"])))
        print(
            f"  {lbl:22s} | n={len(sub):4d} | ML LL={b['model_mean']:.5f} vs Veg={b['bench_mean']:.5f} "
            f"(gap={b['mean_diff']:+.5f}, CI=[{b['ci_lo']:+.5f},{b['ci_hi']:+.5f}], p={b['p_two_sided']:.4f}) | "
            f"slope={cal['cal_slope']:.3f} ECE={cal['ece']:.4f} | MgnMAE={mmae:.3f}/{vmae:.3f} | TotMAE={tmae:.3f}/{vtmae:.3f}"
        )

    # Multi-Cut Breakdown on Full 2021-2026 WF
    wf_ml = wf[wf["home_win"].notna() & wf["vegas_home_wp"].notna()].copy()
    wf_ml["ll_mod"] = binary_logloss(wf_ml["home_win"], wf_ml["pred_wp"])
    wf_ml["ll_veg"] = binary_logloss(wf_ml["home_win"], wf_ml["vegas_home_wp"])
    wf_ml["ll_diff"] = wf_ml["ll_mod"] - wf_ml["ll_veg"]

    print("\n=== MULTI-CUT BREAKDOWN (2021-2026 WF, n=%d) ===" % len(wf_ml))
    wf_ml["phase"] = pd.cut(wf_ml["week"], [0, 4, 12, 17, 18, 30], labels=["Wk1-4", "Wk5-12", "Wk13-17", "Wk18", "Playoffs"])
    for ph, grp in wf_ml.groupby("phase", observed=False):
        b = paired_bootstrap_diff(grp["ll_mod"], grp["ll_veg"])
        print(f"  Phase {str(ph):9s} | n={len(grp):4d} | LL={b['model_mean']:.5f} vs Veg={b['bench_mean']:.5f} (gap={b['mean_diff']:+.5f})")

    wf_ml["env"] = np.where(wf_ml["is_dome"] > 0.5, "Dome/Closed", np.where(wf_ml["outdoor_wind"] >= 14.0, "HighWind>=14", "Outdoor<14"))
    for env, grp in wf_ml.groupby("env"):
        b = paired_bootstrap_diff(grp["ll_mod"], grp["ll_veg"])
        tm = float(np.mean(np.abs(grp["actual_total"] - grp["pred_total"])))
        tv = float(np.mean(np.abs(grp["actual_total"] - grp["total_line"])))
        print(f"  Env   {env:12s} | n={len(grp):4d} | LL={b['model_mean']:.5f} vs Veg={b['bench_mean']:.5f} (gap={b['mean_diff']:+.5f}) | TotMAE={tm:.2f}/{tv:.2f}")

    # OOS Logit Blend Alpha Test (fit 2021-2024 -> test locked 2025-2026)
    tr_b = wf_ml[wf_ml["season"] <= 2024]
    te_b = wf_ml[wf_ml["season"] >= 2025]
    blend_res = fit_oos_logit_blend(
        tr_b["home_win"].to_numpy(float), tr_b["pred_wp"].to_numpy(float), tr_b["vegas_home_wp"].to_numpy(float),
        te_b["home_win"].to_numpy(float), te_b["pred_wp"].to_numpy(float), te_b["vegas_home_wp"].to_numpy(float),
    )
    print("\n=== OOS LOGIT-BLEND TEST (Fit 2021-24 -> Score Locked 2025-26) ===")
    print(" ", blend_res)

    # Honest Odds-Capped Betting Edge Ladder (Moneyline + ATS + Totals, 0% Sportsbet & 6% Betfair AU)
    print("\n=== LOCKED 2025-2026 MONEYLINE BETTING LADDER (odds <= 8.0, 0% SB / 6% BF AU) ===")
    ml_y = np.concatenate([te_b["home_win"].to_numpy(float), 1.0 - te_b["home_win"].to_numpy(float)])
    ml_p = np.concatenate([te_b["pred_wp"].to_numpy(float), 1.0 - te_b["pred_wp"].to_numpy(float)])
    ml_o = np.concatenate([te_b["home_ml_dec"].to_numpy(float), te_b["away_ml_dec"].to_numpy(float)])
    print("  [0% Sportsbet / Bookie Close]")
    print(betting_edge_ladder(ml_y, ml_p, ml_o, commission=0.0, max_odds=8.0).to_string(index=False))
    print("  [6% Betfair AU Commission]")
    print(betting_edge_ladder(ml_y, ml_p, ml_o, commission=0.06, max_odds=8.0).to_string(index=False))

    # Top 8 Disagreements on 2025-2026 Locked Holdout
    print("\n=== TOP 8 BIGGEST DISAGREEMENTS ON 2025-2026 (Vegas vs Model) ===")
    dcols = ["game_id", "week", "home_qb_name", "away_qb_name", "actual_margin", "spread_line", "pred_margin", "vegas_home_wp", "pred_wp", "ll_diff"]
    print(te_b.sort_values("ll_diff", ascending=False).head(8)[dcols].to_string(index=False))

    # 2) Player Props v2 (6 props, 100% market-free 3-Family Ensemble + Proper Distributions!)
    print("\n" + "=" * 78)
    print("LOCKED 2025-2026 NFL PLAYER PROPS v2.3 (6 PROPS, 3-FAMILY ENSEMBLE, market_free=True)")
    print("=" * 78)
    rr = build_causal_ridge_team_ratings(games, pbp_team_game=tbl["pbp_team"], min_season=2018)
    mscript = build_expanding_match_script(mdf)
    feat_mf = build_causal_nfl_player_features(
        tbl["player_week"], games, snap_counts=tbl["snap_counts"], injuries=tbl["injuries"],
        config=NFLPropConfig(script_source="model", model_family="ensemble3"),
        pbp_player_game=tbl["pbp_player"], pbp_team_game=tbl["pbp_team"],
        ridge_ratings=rr, match_script_df=mscript, players_bio=tbl["players"],
        ngs_passing=tbl["ngs_passing"], ngs_rushing=tbl["ngs_rushing"], ngs_receiving=tbl["ngs_receiving"],
        depth_charts=tbl["depth_charts"], xrapm_asof=tbl["xrapm_asof"],
    )
    prop_models = fit_nfl_player_prop_models(
        feat_mf, train_min_season=2019, train_max_season=2024,
        config=NFLPropConfig(script_source="model", model_family="ensemble3"),
    )
    ev_props = evaluate_nfl_player_props_oos(prop_models, feat_mf, test_min_season=2025)
    print(ev_props.to_string(index=False))

    # Position breakdown on locked 2025-2026 anytime_td & receiving_yards
    print("\n=== LOCKED 2025-2026 PLAYER PROPS POSITION CUTS ===")
    te_f = feat_mf[feat_mf["season"] >= 2025]
    for prop in ("anytime_td", "receiving_yards", "rushing_yards"):
        sub = _prop_filter(te_f, prop)
        head = prop_models.heads[prop]
        pred = head.predict(_prop_feature_matrix(sub, prop))
        sub = sub.assign(_pred=pred)
        for pos, gpos in sub.groupby("position"):
            y = gpos[prop].to_numpy(float)
            p = gpos["_pred"].to_numpy(float)
            b = gpos[f"{prop}_slow"].to_numpy(float)
            if PROP_SPECS[prop]["kind"] == "binary":
                lm = binary_logloss(y, p).mean(); lb = binary_logloss(y, np.clip(b, 1e-4, 1 - 1e-4)).mean()
                print(f"  {prop:16s} {pos:3s} | n={len(gpos):5d} | LL={lm:.5f} vs Base={lb:.5f} (delta={lm-lb:+.5f})")
            else:
                mm = np.mean(np.abs(y - p)); mb = np.mean(np.abs(y - b))
                print(f"  {prop:16s} {pos:3s} | n={len(gpos):5d} | MAE={mm:.3f} vs Base={mb:.3f} (delta={mm-mb:+.3f})")

    # Save structured scorecard JSON to local cache for model-card & reproducibility
    summary_out: dict[str, Any] = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "market_free": True,
        "match_locked_2025_2026": mev_locked,
        "match_oos_logit_blend": blend_res,
        "props_locked_2025_2026": ev_props.where(pd.notna(ev_props), None).to_dict(orient="records"),
    }
    out_p = NFL_CACHE_DIR / "gridiron_oos_scorecard_2025_2026.json"
    out_p.write_text(json.dumps(summary_out, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved scorecard JSON -> {out_p} (total {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
