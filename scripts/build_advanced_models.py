"""Build & verify advanced NFL modules and cache parquets for /nfl/ & Betting Hub.

Runs strictly causal (Train <= 2024, Locked OOS 2025-2026) verification and writes:
  - ``nfl_qb_pocket_sacks.parquet`` (QB-vs-OL Sack Separation)
  - ``nfl_wr_man_zone.parquet`` (WR/TE Man-vs-Zone & Route-Tree Splits)
  - ``nfl_qb_coverage_shells.parquet`` (QB vs Man/Zone/Two-High/Blitz)
  - ``nfl_dc_scheme_dna.parquet`` (DC Coverage Shell & Blitz DNA)
  - ``nfl_player_penalties.parquet`` (Individual Player Penalty Discipline)
  - ``nfl_coach_fourth_down.parquet`` (Head Coach 4th-Down Decision WPA Bot)
  - ``nfl_returners.parquet`` (Dynamic Kickoff & Punt Returner xReturn Ratings)
  - ``nfl_season_futures.parquet`` (10,000-Sim Regular Season + 14-Team Playoff Futures)
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gridiron_py.feature_cache import (
    compute_source_fingerprint,
    gridiron_source_paths,
    load_or_build_table,
    resolve_feature_cache_dir,
)
from gridiron_py.fourth_down_and_returns import (
    evaluate_and_rate_fourth_down_and_2pt,
    evaluate_and_rate_returns,
)
from gridiron_py.match_model import MARGIN_FEATS, build_nfl_match_features, fit_nfl_match_model
from gridiron_py.ratings import build_causal_ridge_team_ratings
from gridiron_py.scheme_and_penalties import (
    evaluate_and_rate_penalties,
    evaluate_and_rate_qb_vs_ol_sacks,
    evaluate_and_rate_scheme_and_routes,
)
from gridiron_py.simulator import (
    NFL_DIVISIONS,
    build_causal_season_team_ratings,
    simulate_nfl_season_and_playoffs,
)

CACHE = pathlib.Path(r"C:\dev\local_odds_cache\nfl")


def _load_pbp_and_part(min_season: int = 2018, max_season: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    pbp_cols = [
        "game_id", "play_id", "season", "week", "game_date", "home_team", "away_team",
        "posteam", "defteam", "play_type", "roof", "surface", "wind", "temp",
        "down", "ydstogo", "yardline_100", "goal_to_go", "half_seconds_remaining", "game_seconds_remaining",
        "score_differential", "shotgun", "qb_dropback", "pass_attempt", "complete_pass",
        "sack", "qb_hit", "qb_scramble", "yards_gained", "return_yards", "kick_distance",
        "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
        "fourth_down_converted", "fourth_down_failed", "field_goal_attempt", "field_goal_result",
        "punt_attempt", "punt_blocked", "punt_in_endzone", "punt_inside_twenty",
        "punt_fair_catch", "punt_downed", "punt_out_of_bounds", "touchback",
        "kickoff_attempt", "kickoff_fair_catch", "two_point_attempt", "two_point_conv_result",
        "kickoff_returner_player_id", "kickoff_returner_player_name",
        "punt_returner_player_id", "punt_returner_player_name",
        "kicker_player_id", "kicker_player_name", "punter_player_id", "punter_player_name",
        "penalty", "penalty_team", "penalty_player_id", "penalty_player_name", "penalty_type", "penalty_yards",
        "epa", "wpa",
    ]
    pbps: list[pd.DataFrame] = []
    parts: list[pd.DataFrame] = []
    for s in range(min_season, max_season + 1):
        bp = CACHE / f"play_by_play_{s}.parquet"
        if bp.exists():
            avail = pd.read_parquet(bp, columns=None)
            keep = [c for c in pbp_cols if c in avail.columns]
            pbps.append(avail[keep])
        pp = CACHE / f"pbp_participation_{s}.parquet"
        if pp.exists():
            p_df = pd.read_parquet(pp)
            if "nflverse_game_id" in p_df.columns and "game_id" not in p_df.columns:
                p_df = p_df.rename(columns={"nflverse_game_id": "game_id"})
            p_keep = [c for c in (
                "game_id", "play_id", "was_pressure", "number_of_pass_rushers",
                "time_to_throw", "offense_formation", "offense_personnel",
                "route", "defense_man_zone_type", "defense_coverage_type",
            ) if c in p_df.columns]
            parts.append(p_df[p_keep])
    return pd.concat(pbps, ignore_index=True), pd.concat(parts, ignore_index=True)


def _load_shared_match_features(
    cache_dir: pathlib.Path,
    *,
    games: pd.DataFrame,
    pw: pd.DataFrame | None,
    pbp_t: pd.DataFrame | None,
    injs: pd.DataFrame | None,
    snaps: pd.DataFrame | None,
    xrapm_asof: pd.DataFrame | None,
    dcharts: pd.DataFrame | None,
    fc_wx: pd.DataFrame | None,
    players_bio: pd.DataFrame | None,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """Load cached ``match_features`` shared with ``export_upcoming.py`` (zero duplicate 20s build)."""
    def _build_raw() -> pd.DataFrame:
        return build_nfl_match_features(
            games, player_week=pw, pbp_team_game=pbp_t, injuries=injs, snap_counts=snaps,
            xrapm_asof=xrapm_asof, depth_charts=dcharts, forecast_weather=fc_wx,
            players_bio=players_bio, min_season=2018, include_upcoming=True,
        )

    if not use_cache:
        return _build_raw(), False

    match_data_paths = [
        cache_dir / name
        for name in (
            "games.parquet",
            "nfl_player_week_all.parquet",
            "nfl_pbp_team_game.parquet",
            "nfl_injuries_all.parquet",
            "nfl_snap_counts_all.parquet",
            "nfl_xrapm_by_season_asof.parquet",
            "nfl_depth_charts_all.parquet",
            "nfl_historical_forecast_weather.parquet",
            "players.parquet",
        )
    ]
    match_src_paths = gridiron_source_paths("match_model.py", "ratings.py", "weather.py", "distributions.py")
    base_fp = compute_source_fingerprint(
        match_src_paths,
        extra_keys={"min_season": 2018, "include_upcoming": True},
        data_paths=match_data_paths,
    )

    # First check if export_upcoming.py already cached match_features for this exact base_fp
    cdir = resolve_feature_cache_dir(cache_dir)
    ptr = cdir / f"match_features_latest__{base_fp}.json"
    if ptr.exists():
        try:
            meta = json.loads(ptr.read_text(encoding="utf-8"))
            full_fp = str(meta.get("full_fp", ""))
            cand = cdir / f"match_features__{full_fp}.parquet"
            if full_fp and cand.exists():
                return pd.read_parquet(cand), True
        except Exception:
            pass

    return load_or_build_table("match_features", base_fp, _build_raw, cache_dir=cache_dir)


def build_season_futures(
    *,
    cache_dir: pathlib.Path = CACHE,
    n_sims: int = 10_000,
    use_cache: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build 10,000-sim NFL Season & 14-Team Playoff Futures using Match v7 healthy neutral ratings."""
    t0 = time.perf_counter()
    games = pd.read_parquet(cache_dir / "games.parquet")
    snaps = pd.read_parquet(cache_dir / "nfl_snap_counts_all.parquet") if (cache_dir / "nfl_snap_counts_all.parquet").exists() else None
    pbp_t = pd.read_parquet(cache_dir / "nfl_pbp_team_game.parquet") if (cache_dir / "nfl_pbp_team_game.parquet").exists() else None
    pw = pd.read_parquet(cache_dir / "nfl_player_week_all.parquet") if (cache_dir / "nfl_player_week_all.parquet").exists() else None
    injs = pd.read_parquet(cache_dir / "nfl_injuries_all.parquet") if (cache_dir / "nfl_injuries_all.parquet").exists() else None
    xrapm_asof = pd.read_parquet(cache_dir / "nfl_xrapm_by_season_asof.parquet") if (cache_dir / "nfl_xrapm_by_season_asof.parquet").exists() else None
    dcharts = pd.read_parquet(cache_dir / "nfl_depth_charts_all.parquet") if (cache_dir / "nfl_depth_charts_all.parquet").exists() else None
    players_bio = pd.read_parquet(cache_dir / "players.parquet") if (cache_dir / "players.parquet").exists() else None
    fc_wx = pd.read_parquet(cache_dir / "nfl_historical_forecast_weather.parquet") if (cache_dir / "nfl_historical_forecast_weather.parquet").exists() else None

    mdf_all, mdf_hit = _load_shared_match_features(
        cache_dir,
        games=games, pw=pw, pbp_t=pbp_t, injs=injs, snaps=snaps,
        xrapm_asof=xrapm_asof, dcharts=dcharts, fc_wx=fc_wx,
        players_bio=players_bio, use_cache=use_cache,
    )
    comp_m = mdf_all[mdf_all["actual_margin"].notna()]
    mm_v7 = fit_nfl_match_model(mdf_all, train_min_season=2018, train_max_season=int(comp_m["season"].max()))

    rr_fp = compute_source_fingerprint(
        gridiron_source_paths("ratings.py"),
        extra_keys={"min_season": 2018, "rating_config": "default"},
        data_paths=[cache_dir / "games.parquet", cache_dir / "nfl_pbp_team_game.parquet"],
    )
    if use_cache:
        rr, rr_hit = load_or_build_table(
            "ridge_ratings_default",
            rr_fp,
            lambda: build_causal_ridge_team_ratings(games, pbp_team_game=pbp_t, min_season=2018),
            cache_dir=cache_dir,
        )
    else:
        rr = build_causal_ridge_team_ratings(games, pbp_team_game=pbp_t, min_season=2018)
        rr_hit = False

    target_season = int(games[games["game_type"] == "REG"]["season"].max())
    latest_t, latest_sd = build_causal_season_team_ratings(
        games, mdf_all, rr, mm_v7,
        target_season=target_season,
        player_week=pw,
        bu_w_max=0.40,
        bu_w_mid=5.0,
    )

    reg_s = games[(games["season"] == target_season) & (games["game_type"] == "REG")].copy()
    up_json = cache_dir / "upcoming_nfl_match_predictions.json"
    if up_json.exists():
        up_list = json.loads(up_json.read_text(encoding="utf-8"))
        if isinstance(up_list, dict):
            up_list = up_list.get("games", up_list.get("matches", []))
        pm_map = {str(x["game_id"]): (float(x["pred_margin"]), float(x.get("margin_sigma", 13.4))) for x in up_list}
        reg_s["pred_margin"] = reg_s["game_id"].map(lambda g: pm_map[str(g)][0] if str(g) in pm_map else np.nan)
        reg_s["margin_sigma"] = reg_s["game_id"].map(lambda g: pm_map[str(g)][1] if str(g) in pm_map else np.nan)

    fut_df = simulate_nfl_season_and_playoffs(
        reg_s, latest_t, team_rating_sd=latest_sd, playoff_hfa_pts=2.4, div_bye_pts=1.0,
        n_sims=n_sims, seed=target_season,
    )
    fut_df["season"] = target_season
    fut_df.to_parquet(cache_dir / "nfl_season_futures.parquet", index=False)

    sb_sum = float(fut_df["win_sb_pct"].sum())
    afc_sum = float(fut_df[fut_df["conference"] == "AFC"]["win_conf_pct"].sum())
    nfc_sum = float(fut_df[fut_df["conference"] == "NFC"]["win_conf_pct"].sum())
    po_sum = float(fut_df["make_playoffs_pct"].sum())
    div_sums = fut_df.groupby("division")["win_div_pct"].sum().to_dict()
    assert abs(sb_sum - 100.0) <= 1.0, f"SB sum drift: {sb_sum}"
    assert abs(afc_sum - 100.0) <= 1.0 and abs(nfc_sum - 100.0) <= 1.0, f"Conf sum drift: {afc_sum}/{nfc_sum}"
    assert abs(po_sum - 1400.0) <= 2.5, f"Playoff sum drift: {po_sum}"
    for dname, dsum in div_sums.items():
        assert abs(float(dsum) - 100.0) <= 0.8, f"Div {dname} sum drift: {dsum}"

    fut_meta = {
        "season": target_season,
        "n_sims": n_sims,
        "n_reg_completed": int(reg_s["home_score"].notna().sum()),
        "n_reg_remaining": int(reg_s["home_score"].isna().sum()),
        "sb_sum_pct": round(sb_sum, 2),
        "playoffs_sum_pct": round(po_sum, 2),
        "cache_hits": {"match_features": mdf_hit, "ridge_ratings": rr_hit},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"\n=== 6) {target_season} NFL {n_sims:,}-SIM SEASON & PLAYOFF FUTURES ===")
    print(" ", fut_meta)
    print(fut_df.head(14)[["team", "division", "team_rating", "locked_wins", "exp_wins", "make_playoffs_pct", "win_div_pct", "seed1_pct", "win_conf_pct", "win_sb_pct", "fair_sb_odds"]].to_string(index=False))
    return fut_df, fut_meta


def build_all_advanced_models(*, cache_dir: pathlib.Path = CACHE, n_sims: int = 10_000, use_cache: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    games = pd.read_parquet(cache_dir / "games.parquet")
    snaps = pd.read_parquet(cache_dir / "nfl_snap_counts_all.parquet")
    coords = pd.read_parquet(cache_dir / "nfl_coordinators_all.parquet") if (cache_dir / "nfl_coordinators_all.parquet").exists() else None
    pbp, part = _load_pbp_and_part(2018, 2026)
    print(f"Loaded PBP={len(pbp):,} rows, Participation={len(part):,} rows in {time.perf_counter() - t0:.1f}s")

    summary: dict[str, Any] = {}

    # 1) QB-vs-OL Sack Separation
    sack_oos, qb_pocket_df = evaluate_and_rate_qb_vs_ol_sacks(pbp, part, train_max_season=2024)
    qb_pocket_df.to_parquet(cache_dir / "nfl_qb_pocket_sacks.parquet", index=False)
    summary["qb_vs_ol_sacks"] = sack_oos
    print("\n=== 1) QB-vs-OL SACK SEPARATION (Locked 2025 OOS) ===")
    print(" ", sack_oos)
    print("  Top 6 Pocket Sack-Avoiders (active >=2025):")
    print(qb_pocket_df[qb_pocket_df["last_season"] >= 2025].head(6)[["player_name", "last_team", "pressures_eff", "raw_p2s_pct", "exp_p2s_pct", "qb_p2s_oe_pct", "qb_pocket_pts_per_game"]].to_string(index=False))
    print("  Bottom 5 Sack-Prone QBs (active >=2025):")
    print(qb_pocket_df[qb_pocket_df["last_season"] >= 2025].tail(5)[["player_name", "last_team", "pressures_eff", "raw_p2s_pct", "exp_p2s_pct", "qb_p2s_oe_pct", "qb_pocket_pts_per_game"]].to_string(index=False))

    # 2) Coverage-Shell, Route-Tree & DC Scheme DNA
    sch_oos, wr_mz_df, qb_sh_df, dc_dna_df = evaluate_and_rate_scheme_and_routes(pbp, part, coordinators=coords, train_max_season=2024)
    wr_mz_df.to_parquet(cache_dir / "nfl_wr_man_zone.parquet", index=False)
    qb_sh_df.to_parquet(cache_dir / "nfl_qb_coverage_shells.parquet", index=False)
    dc_dna_df.to_parquet(cache_dir / "nfl_dc_scheme_dna.parquet", index=False)
    summary["scheme_and_routes"] = sch_oos
    print("\n=== 2) COVERAGE-SHELL, ROUTE-TREE & DC SCHEME DNA ===")
    print(" ", sch_oos)
    print("  Top 6 WR Man-Beaters (active >=2025):")
    print(wr_mz_df[wr_mz_df["last_season"] >= 2025].head(6)[["player_name", "last_team", "tgts_eff", "man_epa_tgt", "zone_epa_tgt", "man_minus_zone_epa", "best_route"]].to_string(index=False))
    print("  Top 6 Blitz-Beater QBs (active >=2025):")
    print(qb_sh_df[qb_sh_df["last_season"] >= 2025].head(6)[["player_name", "last_team", "epa_vs_man", "epa_vs_zone", "epa_vs_two_high", "epa_vs_blitz"]].to_string(index=False))
    print("  Top 6 Man-Heavy DCs (active >=2025):")
    print(dc_dna_df[dc_dna_df["last_season"] >= 2025].head(6)[["dc_name", "last_team", "man_pct", "two_high_pct", "blitz_pct", "def_epa_vs_man", "def_epa_vs_zone"]].to_string(index=False))

    # 3) Individual Player Penalty Discipline
    pen_oos, pen_df = evaluate_and_rate_penalties(pbp, snaps, train_max_season=2024)
    pen_df.to_parquet(cache_dir / "nfl_player_penalties.parquet", index=False)
    summary["penalties"] = pen_oos
    print("\n=== 3) INDIVIDUAL PLAYER PENALTY DISCIPLINE (Locked 2025-2026 OOS) ===")
    print(" ", pen_oos)
    print("  Top 5 Most Disciplined (active >=2025):")
    print(pen_df[pen_df["last_season"] >= 2025].head(5)[["player_name", "position", "pos_grp", "last_team", "pen_raw", "pen_yds_per_game", "pen_discipline_pts_per_game"]].to_string(index=False))
    print("  Bottom 5 Most Flagged (active >=2025):")
    print(pen_df[pen_df["last_season"] >= 2025].tail(5)[["player_name", "position", "pos_grp", "last_team", "pen_raw", "pen_yds_per_game", "pen_discipline_pts_per_game"]].to_string(index=False))

    # 4) 4th-Down & 2PT Coach Decision Bot
    f4_oos, coach_4th_df = evaluate_and_rate_fourth_down_and_2pt(pbp, games, train_max_season=2024)
    coach_4th_df.to_parquet(cache_dir / "nfl_coach_fourth_down.parquet", index=False)
    summary["fourth_down"] = f4_oos
    print("\n=== 4) 4TH-DOWN & 2PT COACH DECISION BOT (Locked 2025-2026 OOS) ===")
    print(" ", f4_oos)
    print("  Top 8 Head Coaches (active >=2025):")
    print(coach_4th_df[coach_4th_df["last_season"] >= 2025].head(8)[["coach_name", "last_team", "n_4th_raw", "go_rate_when_opt_pct", "avg_wp_loss_pct", "decision_wpa_per_season"]].to_string(index=False))
    print("  Bottom 5 Head Coaches (active >=2025):")
    print(coach_4th_df[coach_4th_df["last_season"] >= 2025].tail(5)[["coach_name", "last_team", "n_4th_raw", "go_rate_when_opt_pct", "avg_wp_loss_pct", "decision_wpa_per_season"]].to_string(index=False))

    # 5) Dynamic Kickoff & Punt Returner xReturn Models
    ret_oos, kr_df, pr_df = evaluate_and_rate_returns(pbp, games, train_max_season=2024)
    ret_all = pd.concat([kr_df, pr_df], ignore_index=True)
    ret_all.to_parquet(cache_dir / "nfl_returners.parquet", index=False)
    summary["returns"] = ret_oos
    print("\n=== 5) DYNAMIC KICKOFF & PUNT RETURNERS (Locked 2025-2026 OOS) ===")
    print(" ", ret_oos)
    print("  Top 5 Kickoff Returners (active >=2025):")
    print(kr_df[kr_df["last_season"] >= 2025].head(5)[["player_name", "last_team", "returns_eff", "avg_ret_yds", "ret_yds_oe_per_att", "ret_pts_per_game"]].to_string(index=False))
    print("  Top 5 Punt Returners (active >=2025):")
    print(pr_df[pr_df["last_season"] >= 2025].head(5)[["player_name", "last_team", "returns_eff", "avg_ret_yds", "ret_yds_oe_per_att", "ret_pts_per_game"]].to_string(index=False))

    # 6) 10,000-Sim Vectorized NFL Season & 14-Team Playoff Futures Simulator
    _, summary["futures"] = build_season_futures(cache_dir=cache_dir, n_sims=n_sims, use_cache=use_cache)

    (cache_dir / "nfl_advanced_models_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nAll 6 advanced models built & verified in {time.perf_counter() - t0:.1f}s!")
    return summary


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build & verify advanced NFL modules and season futures.")
    ap.add_argument("--futures-only", action="store_true", help="Only rebuild 10,000-sim nfl_season_futures.parquet")
    ap.add_argument("--n-sims", type=int, default=10_000, help="Monte Carlo simulations (default 10000)")
    ap.add_argument("--no-cache", action="store_true", help="Bypass feature_cache and force full cold rebuild.")
    args = ap.parse_args()
    if args.futures_only:
        build_season_futures(n_sims=args.n_sims, use_cache=(not args.no_cache))
    else:
        build_all_advanced_models(n_sims=args.n_sims, use_cache=(not args.no_cache))
