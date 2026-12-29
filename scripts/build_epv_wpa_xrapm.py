"""Build and benchmark Dual-Track NFL EPV, Dual-Track WP/WPA, Player Credit, and 22-Man Two-Platoon xRAPM.

Outputs (all cached outside git in ``C:/dev/local_odds_cache/nfl``):
  - ``nfl_player_epv_wpa_credit.parquet``: per-(season, player_id) Track A delta_epv_geo & wpa_neutral credit
  - ``nfl_xrapm_ratings.parquet``: full 9-season (2018-2025 22-man play-level + 2026 snap-fraction) xRAPM leaderboard
  - ``gridiron_epv_wpa_xrapm_oos.json``: locked 2025-2026 EPV & WP OOS scorecards vs nflfastR + xRAPM split stability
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
    NFL_CACHE_DIR,
    NFLXRAPMConfig,
    add_epv_vars,
    add_wpa_vars,
    build_causal_seasonal_xrapm_snapshots,
    build_expanding_match_script,
    build_nfl_match_features,
    compute_player_epv_wpa_credit,
    evaluate_epv_oos,
    evaluate_wp_oos,
    fit_dual_track_epv_model,
    fit_dual_track_wp_model,
    fit_nfl_xrapm,
    load_participation_tables,
    load_pbp_for_epv_wpa,
    prepare_epv_plays,
)


def build_epv_wpa_xrapm_artifacts(cache_dir: pathlib.Path = NFL_CACHE_DIR) -> dict[str, Any]:
    t0 = time.perf_counter()
    games = pd.read_parquet(cache_dir / "games.parquet")
    pw = pd.read_parquet(cache_dir / "nfl_player_week_all.parquet")
    snaps = pd.read_parquet(cache_dir / "nfl_snap_counts_all.parquet")
    pbp_t = pd.read_parquet(cache_dir / "nfl_pbp_team_game.parquet")
    players = pd.read_parquet(cache_dir / "players.parquet")

    mdf = build_nfl_match_features(games, player_week=pw, pbp_team_game=pbp_t, min_season=2018)
    mscript = build_expanding_match_script(mdf)

    pbp = load_pbp_for_epv_wpa(sorted(cache_dir.glob("play_by_play_20*.parquet")))
    plays = prepare_epv_plays(pbp, match_script_df=mscript)

    # 1) Dual-Track EPV (Train <= 2024, Locked 2025-2026 OOS vs nflfastR)
    epv_mdl = fit_dual_track_epv_model(plays, train_max_season=2024, fit_full_track=True)
    plays = add_epv_vars(plays, epv_mdl)
    epv_oos = evaluate_epv_oos(plays, test_min_season=2025)

    # 2) Dual-Track WP / WPA (Train <= 2024, Locked 2025-2026 OOS vs nflfastR wp & vegas_wp)
    wp_mdl = fit_dual_track_wp_model(plays, train_max_season=2024, fit_full_track=True)
    plays = add_wpa_vars(plays, wp_mdl)
    wp_oos = evaluate_wp_oos(plays, test_min_season=2025)

    # 3) Strictly Agnostic Player EPV + WPA Credit Ledger
    credit = compute_player_epv_wpa_credit(plays, snap_counts=snaps)
    credit_path = cache_dir / "nfl_player_epv_wpa_credit.parquet"
    credit.to_parquet(credit_path, index=False)

    # 4) 22-Man Two-Platoon Bayesian-Prior xRAPM (2018-2025 play-level + 2026 live snap-fraction)
    part = load_participation_tables(cache_dir)
    xrapm_df = fit_nfl_xrapm(
        plays, part, games=games, snap_counts=snaps, player_week=pw,
        players_bio=players, player_credit=credit, config=NFLXRAPMConfig(),
    )
    xrapm_path = cache_dir / "nfl_xrapm_ratings.parquet"
    xrapm_df.to_parquet(xrapm_path, index=False)

    # 4b) Strictly Causal Per-Season xRAPM Snapshots (target_season s fits strictly on <= s - 1)
    asof_df = build_causal_seasonal_xrapm_snapshots(
        plays[plays["season"] < int(plays["season"].max())],
        part,
        games=games,
        snap_counts=snaps,
        player_week=pw,
        players_bio=players,
    )
    asof_path = cache_dir / "nfl_xrapm_by_season_asof.parquet"
    if not asof_df.empty:
        asof_df.to_parquet(asof_path, index=False)

    # 5) Strict Temporal Split Stability (2018-2023 -> Future 2024-2025 Pure RAPM)
    xr_past = fit_nfl_xrapm(
        plays, part, games=games, snap_counts=snaps, player_week=pw,
        players_bio=players, player_credit=credit, max_season=2023,
        config=NFLXRAPMConfig(pass_run_splits=False),
    )
    xr_fut = fit_nfl_xrapm(
        plays[plays["season"].isin([2024, 2025])], part, games=games, snap_counts=snaps,
        player_week=pw, players_bio=players, player_credit=credit[credit["season"].isin([2024, 2025])],
        config=NFLXRAPMConfig(pass_run_splits=False),
    )
    ms = xr_past.merge(xr_fut, on=["player_id", "side"], suffixes=("_past", "_fut"))
    ms = ms[(ms["n_plays_eff_past"] >= 250) & (ms["n_plays_eff_fut"] >= 200)]
    stab = {
        "n_players": int(len(ms)),
        "r_pure_rapm": round(float(np.corrcoef(ms["rapm_epv_past"], ms["rapm_epv_fut"])[0, 1]), 4),
        "r_spm": round(float(np.corrcoef(ms["spm_prior_past"], ms["rapm_epv_fut"])[0, 1]), 4),
        "r_xrapm": round(float(np.corrcoef(ms["xrapm_epv_past"], ms["rapm_epv_fut"])[0, 1]), 4),
        "r_xrapm_off": round(float(np.corrcoef(ms.loc[ms["side"] == "off", "xrapm_epv_past"], ms.loc[ms["side"] == "off", "rapm_epv_fut"])[0, 1]), 4),
        "r_xrapm_qb": round(float(np.corrcoef(ms.loc[ms["position_past"] == "QB", "xrapm_epv_past"], ms.loc[ms["position_past"] == "QB", "rapm_epv_fut"])[0, 1]), 4),
    }

    summary = {
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "market_free": True,
        "n_scrimmage_plays": int(len(plays)),
        "n_participation_rows": int(len(part)),
        "n_xrapm_player_sides": int(len(xrapm_df)),
        "epv_locked_2025_2026": epv_oos,
        "wp_locked_2025_2026": wp_oos,
        "xrapm_temporal_stability_2018_23_to_24_25": stab,
        "artifacts": {
            "credit_parquet": str(credit_path),
            "xrapm_parquet": str(xrapm_path),
            "xrapm_asof_parquet": str(asof_path),
        },
    }
    out_json = cache_dir / "gridiron_epv_wpa_xrapm_oos.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    res = build_epv_wpa_xrapm_artifacts()
    print("=== LOCKED 2025-2026 DUAL-TRACK EPV ===")
    for k, v in res["epv_locked_2025_2026"].items():
        print(f"  {k:26s}: {v}")
    print("\n=== LOCKED 2025-2026 DUAL-TRACK WP/WPA ===")
    for k, v in res["wp_locked_2025_2026"].items():
        print(f"  {k:28s}: {v}")
    print("\n=== 22-MAN TWO-PLATOON xRAPM TEMPORAL STABILITY ===")
    for k, v in res["xrapm_temporal_stability_2018_23_to_24_25"].items():
        print(f"  {k:20s}: {v}")
    print(f"\nCompleted in {res['elapsed_sec']}s -> {res['artifacts']}")


if __name__ == "__main__":
    main()
