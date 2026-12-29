"""Unified end-to-end production pipeline runner for gridironverse.

Steps:
  1. ``--sync``: Download latest nflverse-data parquets (games, player_week, snap_counts,
     injuries, players, NGS, depth charts, PBP) and distill PBP team/player aggregates.
  2. ``--benchmark``: Run locked 2025-2026 confirmation holdout & multi-cut diagnostic scorecard.
  3. ``--export``: Fit on all completed games and export upcoming NFL match & 6-prop player
     projections JSONs (with optional ``--live-weather`` Open-Meteo kickoff forecasts).
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gridiron_py import distill_pbp_aggregates, sync_nflverse_data
import benchmark_oos
import build_epv_wpa_xrapm
import build_skill_ratings
import export_upcoming


def main() -> None:
    ap = argparse.ArgumentParser(description="Run gridironverse end-to-end NFL modeling pipeline.")
    ap.add_argument("--sync", action="store_true", help="Download latest nflverse-data parquets and distill PBP.")
    ap.add_argument("--force-sync", action="store_true", help="Force re-download of cached parquets.")
    ap.add_argument("--xrapm", action="store_true", help="Build Dual-Track EPV/WPA, player credit, and 22-man xRAPM.")
    ap.add_argument("--skills", action="store_true", help="Build xFG, xPunt, xComp/xYAC, xRY, and xDisrupt player skill ratings.")
    ap.add_argument("--benchmark", action="store_true", help="Run full OOS confirmation scorecard.")
    ap.add_argument("--export", action="store_true", help="Export upcoming NFL match & player props JSONs.")
    ap.add_argument("--live-weather", action="store_true", help="Fetch live Open-Meteo kickoff weather forecasts.")
    args = ap.parse_args()

    if not (args.sync or args.xrapm or args.skills or args.benchmark or args.export):
        args.export = True

    if args.sync:
        print("[1/4] Syncing nflverse-data parquets & distilling PBP...")
        sync_nflverse_data(force=args.force_sync)
        tg_p, pg_p = distill_pbp_aggregates()
        print(f"      Distilled -> {tg_p.name}, {pg_p.name}")

    if args.xrapm:
        print("[2/5] Building Dual-Track EPV/WPA, player credit, and 22-man xRAPM...")
        build_epv_wpa_xrapm.main()

    if args.skills:
        print("[3/5] Building xFG, xPunt, xComp/xYAC, xRY, and xDisrupt position skill ratings...")
        build_skill_ratings.build_all_skill_ratings()

    if args.benchmark:
        print("[3/4] Running locked 2025-2026 OOS & multi-cut diagnostic scorecard...")
        benchmark_oos.main()

    if args.export:
        print("[4/4] Exporting upcoming NFL match & player-prop projections...")
        res = export_upcoming.export_upcoming_nfl(live_weather=args.live_weather)
        for k, v in res.items():
            print(f"      {k:22s}: {v}")


if __name__ == "__main__":
    main()
