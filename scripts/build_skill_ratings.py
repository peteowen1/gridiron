"""Build & verify all 6 NFL xG-style Expected-Outcome Models and All-Position Skill Leaderboards.

Models (Train <= 2024, Locked 2025-2026 OOS verified, 100% market-free, Empirical-Bayes/OLS/CV):
  1. xFG      -> Kicker ratings (FGOE, 50+ FGOE, FG Points Over Expected / game)
  2. xPunt    -> Punter ratings (Net Yards OE, Punt EPV OE valuing inside-20 pins)
  3. xComp+xYAC -> Non-double-counted Joint QB+WR+Def Passing EPA & CPOE -> QBs & WRs/TEs
  4. xRY (with defenders_in_box) -> Gap-Weighted LT/LG/C/RG/RT Run-Blocking OL, OL-Adjusted RBs, & Run-Stopping Defenders
  5. xPressure (sack + hit + hurry OLS + rushers) -> OT/IOL-split Pass-Blocking OL, EDGE/IDL Pass-Rushers, & LB Blitz
  6. xCoverage (empirical zone x rec_pos shares + OLS INT/PD prior) -> CBs, Safeties (Cov+Run), & 3-Part Off-Ball LBs

Outputs cached in ``C:/dev/local_odds_cache/nfl/nfl_skill_ratings_*.parquet`` + ``gridiron_skill_models_oos.json``.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time
from typing import Any

import pandas as pd

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gridiron_py import NFL_CACHE_DIR, load_participation_tables, sync_nfl_coordinators
from gridiron_py.skill_models import (
    evaluate_and_rate_coaches_and_refs,
    evaluate_and_rate_coverage,
    evaluate_and_rate_kickers,
    evaluate_and_rate_pass_pro_rush,
    evaluate_and_rate_passing,
    evaluate_and_rate_punters,
    evaluate_and_rate_rushing_and_ol,
    load_pbp_for_skill_models,
)


def build_all_skill_ratings(cache_dir: pathlib.Path = NFL_CACHE_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    pbp = load_pbp_for_skill_models(sorted(cache_dir.glob("play_by_play_20*.parquet")))
    games = pd.read_parquet(cache_dir / "games.parquet")
    snaps = pd.read_parquet(cache_dir / "nfl_snap_counts_all.parquet")
    pw = pd.read_parquet(cache_dir / "nfl_player_week_all.parquet")
    players = pd.read_parquet(cache_dir / "players.parquet")
    dc_path = cache_dir / "nfl_depth_charts_all.parquet"
    dcharts = pd.read_parquet(dc_path) if dc_path.exists() else None
    coord_path = sync_nfl_coordinators(cache_dir=cache_dir)
    coordinators = pd.read_parquet(coord_path) if coord_path.exists() else None
    part = load_participation_tables(
        cache_dir,
        extra_cols=("was_pressure", "number_of_pass_rushers", "defenders_in_box", "defense_man_zone_type", "defense_coverage_type"),
    )

    _, oos_fg, k_df = evaluate_and_rate_kickers(pbp, players_bio=players)
    _, oos_pu, p_df = evaluate_and_rate_punters(pbp, players_bio=players)
    _, oos_ps, qb_df, wr_df = evaluate_and_rate_passing(pbp, snap_counts=snaps, players_bio=players)
    _, oos_ry, rb_df, ol_run_df, def_run_all_df = evaluate_and_rate_rushing_and_ol(
        pbp, part, snap_counts=snaps, depth_charts=dcharts, player_week=pw, players_bio=players
    )
    oos_pp, ol_pass_df, def_rush_all_df = evaluate_and_rate_pass_pro_rush(
        pbp, part, snap_counts=snaps, player_week=pw, depth_charts=dcharts, players_bio=players
    )
    oos_cov, cb_df, saf_cov_df, lb_cov_df = evaluate_and_rate_coverage(
        pbp, part, snap_counts=snaps, player_week=pw, depth_charts=dcharts, players_bio=players
    )
    oos_cr, coaches_df, oc_df, dc_df, refs_df = evaluate_and_rate_coaches_and_refs(
        pbp, part, games, coordinators=coordinators
    )

    # Combined OL leaderboard (Gap-Weighted Run-Blocking + xPressure Pass-Protection!)
    ol_comb = ol_run_df.merge(
        ol_pass_df[["player_id", "pass_snaps_eff", "ol_passpro_epa_per_snap", "ol_passpro_pts_per_game"]],
        on="player_id", how="outer",
    )
    ol_comb["ol_runblock_pts_per_game"] = ol_comb["ol_runblock_pts_per_game"].fillna(0.0)
    ol_comb["ol_passpro_pts_per_game"] = ol_comb["ol_passpro_pts_per_game"].fillna(0.0)
    ol_comb["ol_total_pts_per_game"] = (ol_comb["ol_runblock_pts_per_game"] + ol_comb["ol_passpro_pts_per_game"]).round(3)
    ol_comb = ol_comb.sort_values("ol_total_pts_per_game", ascending=False).reset_index(drop=True)

    # Pure EDGE + IDL Pass-Rushers (cleanly separated from Off-Ball LBs!)
    def_rush_df = def_rush_all_df[def_rush_all_df["def_role"].isin(["EDGE", "IDL"])].reset_index(drop=True)
    def_run_df = def_run_all_df[def_run_all_df["def_role"].isin(["EDGE", "IDL", "OFFBALL_LB"])].reset_index(drop=True)

    # Combined Safeties (Coverage + Run-Stop!)
    saf_run = def_run_all_df[def_run_all_df["def_role"].isin(["FS", "SS", "SAF"])][
        ["player_id", "def_runstop_pts_per_game"]
    ].rename(columns={"def_runstop_pts_per_game": "saf_runstop_pts_per_game"})
    saf_comb = saf_cov_df.rename(columns={"cov_pts_per_game": "saf_cov_pts_per_game"}).merge(saf_run, on="player_id", how="left")
    saf_comb["saf_runstop_pts_per_game"] = saf_comb["saf_runstop_pts_per_game"].fillna(0.0)
    saf_comb["saf_total_pts_per_game"] = (saf_comb["saf_cov_pts_per_game"] + saf_comb["saf_runstop_pts_per_game"]).round(3)
    saf_comb = saf_comb.sort_values("saf_total_pts_per_game", ascending=False).reset_index(drop=True)

    # Unified 3-Part Off-Ball Linebackers (Run-Stop + Coverage + Blitz = Total pts/game!)
    lb_run = def_run_all_df[def_run_all_df["def_role"] == "OFFBALL_LB"][
        ["player_id", "player_name", "def_slot", "last_season", "run_snaps_eff", "def_runstop_pts_per_game"]
    ].rename(columns={"def_runstop_pts_per_game": "lb_runstop_pts_per_game"})
    lb_blitz = def_rush_all_df[def_rush_all_df["def_role"] == "OFFBALL_LB"][
        ["player_id", "sacks_eff", "def_passrush_pts_per_game"]
    ].rename(columns={"def_passrush_pts_per_game": "lb_blitz_pts_per_game"})
    lb_comb = lb_cov_df.rename(columns={"cov_pts_per_game": "lb_cov_pts_per_game"}).merge(
        lb_run[["player_id", "run_snaps_eff", "lb_runstop_pts_per_game"]], on="player_id", how="left"
    ).merge(lb_blitz, on="player_id", how="left")
    for col_z in ("lb_cov_pts_per_game", "lb_runstop_pts_per_game", "lb_blitz_pts_per_game", "sacks_eff"):
        lb_comb[col_z] = lb_comb[col_z].fillna(0.0)
    lb_comb["lb_total_pts_per_game"] = (
        lb_comb["lb_runstop_pts_per_game"] + lb_comb["lb_cov_pts_per_game"] + lb_comb["lb_blitz_pts_per_game"]
    ).round(3)
    lb_comb = lb_comb.sort_values("lb_total_pts_per_game", ascending=False).reset_index(drop=True)

    tables = {
        "kickers": k_df,
        "punters": p_df,
        "qb_passing": qb_df,
        "wr_te_receiving": wr_df,
        "rb_rushing": rb_df,
        "ol_runblock": ol_run_df,
        "ol_passpro": ol_pass_df,
        "ol_combined": ol_comb,
        "def_passrush": def_rush_df,
        "def_runstop": def_run_df,
        "cb_coverage": cb_df,
        "saf_combined": saf_comb,
        "lb_combined": lb_comb,
        "coaches": coaches_df,
        "oc": oc_df,
        "dc": dc_df,
        "referees": refs_df,
    }
    saved: dict[str, str] = {}
    for name, df in tables.items():
        p = cache_dir / f"nfl_skill_ratings_{name}.parquet"
        df.to_parquet(p, index=False)
        saved[name] = str(p)

    summary = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "market_free": True,
        "oos_2025_2026": {
            "xfg": oos_fg,
            "xpunt": oos_pu,
            "xcomp_xyac": oos_ps,
            "xry": oos_ry,
            "xpressure": oos_pp,
            "xcoverage": oos_cov,
            "coaches_refs": oos_cr,
        },
        "row_counts": {k: int(len(v)) for k, v in tables.items()},
        "artifacts": saved,
    }
    (cache_dir / "gridiron_skill_models_oos.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 84)
    print(f"LOCKED 2025-2026 NFL ALL-POSITION SKILL MODELS OOS SCORECARD ({summary['elapsed_sec']}s)")
    print("=" * 84)
    for k, v in summary["oos_2025_2026"].items():
        print(f"  [{k:10s}] {v}")

    def _show(title: str, df: pd.DataFrame, cols: list[str], n: int = 8, active_only: bool = True) -> None:
        sub = df[df["last_season"] >= 2025] if (active_only and "last_season" in df.columns) else df
        print(f"\n=== {title} (Active 2025-26 Top {n}) ===")
        print(sub[cols].head(n).to_string(index=False))

    _show("BEST KICKERS (xFG, EB k_prior)", k_df, ["player_name", "kicks_eff", "avg_dist", "fgoe_pct", "fg_pts_oe_season", "fg_pts_oe_per_game"])
    _show("BEST PUNTERS (xPunt, EB k_prior)", p_df, ["player_name", "punts_eff", "avg_net_yds", "net_yds_oe_per_punt", "punt_pts_oe_season", "punt_pts_oe_per_game"])
    _show("BEST QBs (Joint QB+WR Pass EPA & CPOE)", qb_df, ["player_name", "db_eff", "db_per_game", "cpoe_pct", "qb_epa_per_db", "qb_pass_pts_per_game"])
    _show("BEST WRs/TEs (Joint QB+WR Pass EPA, CatchOE & YACOE)", wr_df, ["player_name", "position", "tgt_eff", "tgt_per_game", "catch_oe_pct", "wr_epa_per_tgt", "wr_rec_pts_per_game"])
    _show("BEST RBs (Gap-Weighted OL-Adjusted RYOE)", rb_df, ["player_name", "carries_eff", "carries_per_game", "ol_adj_ryoe_per_att", "rb_rush_pts_per_game"])
    _show("BEST RUN-BLOCKING OL (Gap-Weighted LT/LG/C/RG/RT)", ol_run_df, ["player_name", "ol_slot", "run_snaps_eff", "ol_runblock_ryoe_per_snap", "ol_runblock_pts_per_game"])
    _show("BEST PASS-BLOCKING OL (xPressure OT/IOL-Split)", ol_pass_df, ["player_name", "ol_slot", "pass_snaps_eff", "ol_passpro_epa_per_snap", "ol_passpro_pts_per_game"])
    _show("BEST COMBINED OL (Gap Run-Block + xPressure Pass-Pro)", ol_comb, ["player_name", "ol_slot", "ol_runblock_pts_per_game", "ol_passpro_pts_per_game", "ol_total_pts_per_game"])
    _show("BEST PASS-RUSHERS (Pure EDGE & IDL, xPressure)", def_rush_df, ["player_name", "def_role", "pass_snaps_eff", "sacks_eff", "qbhits_eff", "def_passrush_pts_per_game"])
    _show("BEST OFF-BALL LINEBACKERS (3-Part: Run-Stop + Coverage + Blitz)", lb_comb, ["player_name", "def_slot", "cov_snaps_eff", "lb_runstop_pts_per_game", "lb_cov_pts_per_game", "lb_blitz_pts_per_game", "lb_total_pts_per_game"])
    _show("BEST CORNERBACKS (Zone-Weighted xCoverage + INT/PD Prior)", cb_df, ["player_name", "def_slot", "cov_snaps_eff", "ints_eff", "pds_eff", "cov_pts_per_game"])
    _show("BEST SAFETIES (FS/SS: Zone Coverage + Run-Stop)", saf_comb, ["player_name", "def_slot", "cov_snaps_eff", "ints_eff", "pds_eff", "saf_cov_pts_per_game", "saf_runstop_pts_per_game", "saf_total_pts_per_game"])
    _show("BEST HEAD COACHES (22-Player + OC/DC Controlled xRAPM)", coaches_df[coaches_df["plays_eff"] >= 400], ["coach_name", "plays_eff", "hc_off_pts_per_game", "hc_def_pts_per_game", "hc_total_pts_per_game"])
    _show("BEST OFFENSIVE COORDINATORS (22-Player + HC Controlled xRAPM)", oc_df[oc_df["plays_eff"] >= 350], ["coach_name", "last_team", "plays_eff", "oc_epa_per_play", "oc_pts_per_game"], n=10)
    _show("BEST DEFENSIVE COORDINATORS (22-Player + HC Controlled xRAPM)", dc_df[dc_df["plays_eff"] >= 350], ["coach_name", "last_team", "plays_eff", "dc_epa_per_play", "dc_pts_per_game"], n=10)
    _show("FLAG-HEAVIEST REFEREES (EB Penalty Yards/Game Delta)", refs_df[refs_df["games_raw"] >= 20], ["referee", "games_raw", "avg_pen_per_game", "avg_pen_yds_per_game", "ref_pen_delta", "ref_pen_yds_delta", "ref_pass_pen_delta", "ref_home_pen_bias"])
    return summary


if __name__ == "__main__":
    build_all_skill_ratings()
