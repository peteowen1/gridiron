"""Build & verify all 5 NFL xG-style Expected-Outcome Models and Position Skill Leaderboards.

Models (Train <= 2024, Locked 2025-2026 OOS verified, 100% market-free):
  1. xFG      -> Kicker ratings (FGOE, 50+ FGOE, FG Points Over Expected / season)
  2. xPunt    -> Punter ratings (Net Yards OE, Punt EPV OE valuing inside-20 pins)
  3. xComp+xYAC -> QB Passing ratings (CPOE, Dropback EPA OE) & WR/TE Receiving ratings (CatchOE, YACOE, Rec EPA/snap)
  4. xRY (RYOE) -> Joint 22-man attribution separating RB Ballcarrier, Run-Blocking OL, & Run-Stopping Front-7
  5. xDisrupt -> Joint 22-man attribution separating Pass-Blocking OL & EDGE/DL Pass-Rushers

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

from gridiron_py import NFL_CACHE_DIR, load_participation_tables
from gridiron_py.skill_models import (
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
    snaps = pd.read_parquet(cache_dir / "nfl_snap_counts_all.parquet")
    pw = pd.read_parquet(cache_dir / "nfl_player_week_all.parquet")
    players = pd.read_parquet(cache_dir / "players.parquet")
    part = load_participation_tables(cache_dir)

    _, oos_fg, k_df = evaluate_and_rate_kickers(pbp, players_bio=players)
    _, oos_pu, p_df = evaluate_and_rate_punters(pbp, players_bio=players)
    _, oos_ps, qb_df, wr_df = evaluate_and_rate_passing(pbp, snap_counts=snaps, players_bio=players)
    _, oos_ry, rb_df, ol_run_df, def_run_df = evaluate_and_rate_rushing_and_ol(
        pbp, part, snap_counts=snaps, players_bio=players
    )
    oos_pp, ol_pass_df, def_rush_df = evaluate_and_rate_pass_pro_rush(
        pbp, part, snap_counts=snaps, player_week=pw, players_bio=players
    )

    # Combined OL leaderboard (Run-Blocking + Pass-Protection!)
    ol_comb = ol_run_df.merge(
        ol_pass_df[["player_id", "pass_snaps_eff", "ol_passpro_epa_per_snap", "ol_passpro_pts_per_game"]],
        on="player_id", how="outer",
    )
    ol_comb["ol_runblock_pts_per_game"] = ol_comb["ol_runblock_pts_per_game"].fillna(0.0)
    ol_comb["ol_passpro_pts_per_game"] = ol_comb["ol_passpro_pts_per_game"].fillna(0.0)
    ol_comb["ol_total_pts_per_game"] = (ol_comb["ol_runblock_pts_per_game"] + ol_comb["ol_passpro_pts_per_game"]).round(3)
    ol_comb = ol_comb.sort_values("ol_total_pts_per_game", ascending=False).reset_index(drop=True)

    tables = {
        "kickers": k_df,
        "punters": p_df,
        "qb_passing": qb_df,
        "wr_te_receiving": wr_df,
        "rb_rushing": rb_df,
        "ol_runblock": ol_run_df,
        "ol_passpro": ol_pass_df,
        "ol_combined": ol_comb,
        "def_runstop": def_run_df,
        "def_passrush": def_rush_df,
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
            "xdisrupt": oos_pp,
        },
        "row_counts": {k: int(len(v)) for k, v in tables.items()},
        "artifacts": saved,
    }
    (cache_dir / "gridiron_skill_models_oos.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 80)
    print(f"LOCKED 2025-2026 NFL xG-STYLE SKILL MODELS OOS SCORECARD ({summary['elapsed_sec']}s)")
    print("=" * 80)
    for k, v in summary["oos_2025_2026"].items():
        print(f"  [{k:10s}] {v}")

    def _show(title: str, df: pd.DataFrame, cols: list[str], n: int = 8, active_only: bool = True) -> None:
        sub = df[df["last_season"] >= 2025] if (active_only and "last_season" in df.columns) else df
        print(f"\n=== {title} (Active 2025-26 Top {n}) ===")
        print(sub[cols].head(n).to_string(index=False))

    _show("BEST KICKERS (xFG, EB k_prior)", k_df, ["player_name", "kicks_eff", "avg_dist", "make_pct", "fgoe_pct", "fg_pts_oe_season", "fg_pts_oe_per_game"])
    _show("BEST PUNTERS (xPunt, EB k_prior)", p_df, ["player_name", "punts_eff", "avg_net_yds", "i20_pct", "net_yds_oe_per_punt", "punt_pts_oe_season", "punt_pts_oe_per_game"])
    _show("BEST QBs (Joint QB+WR Pass EPA & CPOE)", qb_df, ["player_name", "db_eff", "db_per_game", "cpoe_pct", "sack_rate_pct", "qb_epa_per_db", "qb_pass_pts_per_game"])
    _show("BEST WRs/TEs (Joint QB+WR Pass EPA, CatchOE & YACOE)", wr_df, ["player_name", "position", "tgt_eff", "tgt_per_game", "catch_oe_pct", "yac_oe_per_rec", "wr_epa_per_tgt", "wr_rec_pts_per_game"], n=10)
    _show("BEST RBs (OL-Adjusted RYOE * OLS EPA/yd)", rb_df, ["player_name", "carries_eff", "carries_per_game", "ypc", "ol_adj_ryoe_per_att", "rb_rush_pts_per_game"])
    _show("BEST RUN-BLOCKING OL (xRY 22-Man Attribution)", ol_run_df, ["player_name", "position", "run_snaps_eff", "ol_runblock_ryoe_per_snap", "ol_runblock_pts_per_game"])
    _show("BEST PASS-BLOCKING OL (xDisrupt OLS-EPA Attribution)", ol_pass_df, ["player_name", "position", "pass_snaps_eff", "ol_passpro_epa_per_snap", "ol_passpro_pts_per_game"])
    _show("BEST COMBINED OL (Run-Block + Pass-Pro Pts/g)", ol_comb, ["player_name", "position", "ol_runblock_pts_per_game", "ol_passpro_pts_per_game", "ol_total_pts_per_game"])
    _show("BEST PASS-RUSHERS (EDGE/DL Bayesian-Prior Disruption EPA)", def_rush_df, ["player_name", "position", "pass_snaps_eff", "sacks_eff", "qbhits_eff", "def_passrush_epa_per_snap", "def_passrush_pts_per_game"])
    _show("BEST RUN-STOPPING FRONT-7 (xRY Attribution)", def_run_df, ["player_name", "position", "run_snaps_eff", "def_runstop_ryoe_per_snap", "def_runstop_pts_per_game"])
    return summary


if __name__ == "__main__":
    build_all_skill_ratings()
