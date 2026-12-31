"""Export live upcoming NFL Match & 6-Prop Player Projections (Betting Hub / Sportsbet ready).

Fits Champion v4 Match Model and v2 3-Family Player Props Engine (100% market-free) on all
completed games, optionally enriches outdoor fixtures with live Open-Meteo kickoff forecasts,
and writes:
  - ``C:/dev/local_odds_cache/nfl/upcoming_nfl_match_predictions.json``
  - ``C:/dev/local_odds_cache/nfl/upcoming_nfl_player_props.json``
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    NFLPropConfig,
    _build_causal_state_and_features,
    append_nfl_shadow_slate_log,
    build_causal_ridge_team_ratings,
    build_expanding_match_script,
    build_nfl_match_features,
    build_upcoming_player_features,
    estimate_nfl_p_play,
    fetch_espn_nfl_scoreboard_and_inactives,
    fetch_openmeteo_kickoff_forecast,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
    is_stadium_enclosed,
    merge_espn_live_injuries,
    predict_upcoming_props,
    sync_nfl_historical_forecast_weather,
)
from gridiron_py.feature_cache import (
    compute_source_fingerprint,
    dataframe_content_hash,
    gridiron_source_paths,
    load_or_build_checkpoint,
    load_or_build_object,
    load_or_build_table,
    overlay_live_injuries_on_prop_state,
    resolve_feature_cache_dir,
)


def _opt_parquet(cache_dir: pathlib.Path, name: str) -> pd.DataFrame | None:
    p = cache_dir / name
    return pd.read_parquet(p) if p.exists() else None


def _fetch_live_weather_parallel(
    up_mdf: pd.DataFrame,
    *,
    max_days_ahead: int = 14,
    max_workers: int = 8,
    deadline_sec: float = 25.0,
) -> dict[str, dict[str, Any]]:
    """Fetch live Open-Meteo kickoff forecasts concurrently across upcoming games with hard wall-clock bound."""
    if up_mdf.empty:
        return {}
    now_dt = pd.Timestamp.now().normalize()
    jobs: list[tuple[str, str, str, str]] = []
    for r in up_mdf.itertuples(index=False):
        days_out = (pd.Timestamp(r.gameday_dt) - now_dt).days
        if -1 <= days_out <= max_days_ahead:
            jobs.append((
                str(r.game_id),
                str(r.home_team),
                pd.Timestamp(r.gameday_dt).strftime("%Y-%m-%d"),
                str(r.gametime),
            ))
    if not jobs:
        return {}

    # Deduplicate identical (home_team, gameday, gametime) HTTP calls
    unique_keys = list({(ht, gd, gt) for _, ht, gd, gt in jobs})
    by_key: dict[tuple[str, str, str], dict[str, Any] | None] = {}
    workers = max(1, min(max_workers, len(unique_keys)))
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        fut_map = {
            pool.submit(fetch_openmeteo_kickoff_forecast, ht, gd, gt, timeout=8): (ht, gd, gt)
            for ht, gd, gt in unique_keys
        }
        try:
            for fut in as_completed(fut_map, timeout=deadline_sec):
                key = fut_map[fut]
                try:
                    by_key[key] = fut.result(timeout=0.5)
                except Exception:
                    by_key[key] = None
        except TimeoutError:
            pass
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    overrides: dict[str, dict[str, Any]] = {}
    for gid, ht, gd, gt in jobs:
        fc = by_key.get((ht, gd, gt))
        if fc is not None:
            overrides[gid] = fc
    return overrides


def _write_latest_match_features_pointer(
    cache_dir: pathlib.Path,
    base_fp: str,
    full_fp: str,
) -> None:
    """Record latest live-enriched match_features fingerprint for a given base_fp so
    ``build_advanced_models.py --futures-only`` can reuse it on the same refresh run."""
    cdir = resolve_feature_cache_dir(cache_dir)
    ptr = cdir / f"match_features_latest__{base_fp}.json"
    tmp = ptr.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps({"base_fp": base_fp, "full_fp": full_fp}), encoding="utf-8")
    os.replace(tmp, ptr)


def export_upcoming_nfl(
    *,
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    live_weather: bool = False,
    live_espn: bool = True,
    write_shadow_log: bool = True,
    max_days_ahead: int = 14,
    use_cache: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    games = pd.read_parquet(cache_dir / "games.parquet")
    pw = pd.read_parquet(cache_dir / "nfl_player_week_all.parquet")
    snaps = _opt_parquet(cache_dir, "nfl_snap_counts_all.parquet")
    injs = _opt_parquet(cache_dir, "nfl_injuries_all.parquet")
    pbp_t = _opt_parquet(cache_dir, "nfl_pbp_team_game.parquet")
    pbp_p = _opt_parquet(cache_dir, "nfl_pbp_player_game.parquet")
    players = _opt_parquet(cache_dir, "players.parquet")
    ngs_p = _opt_parquet(cache_dir, "ngs_passing.parquet")
    ngs_ru = _opt_parquet(cache_dir, "ngs_rushing.parquet")
    ngs_re = _opt_parquet(cache_dir, "ngs_receiving.parquet")
    dcharts = _opt_parquet(cache_dir, "nfl_depth_charts_all.parquet")
    xrapm_asof = _opt_parquet(cache_dir, "nfl_xrapm_by_season_asof.parquet")
    fc_wx = _opt_parquet(cache_dir, "nfl_historical_forecast_weather.parquet")
    if fc_wx is None and live_weather:
        fc_wx = sync_nfl_historical_forecast_weather(games, cache_dir=cache_dir)

    espn_live = fetch_espn_nfl_scoreboard_and_inactives() if live_espn else {
        "games": {}, "inactives_by_team": {}, "injuries_by_team": {}
    }

    # Inject live ESPN Wed-Sun injury reports & T-90m inactives into `injs` BEFORE feature building
    # so Match v7 (xRAPM missing starters, backup QB swaps) and Props v2.5 (teammate-out usage
    # redistribution, rb1_inj_promo, self_questionable) reflect live availability with exact parity!
    up_games_for_inj = games[games["home_score"].isna()].copy()
    injs_live = merge_espn_live_injuries(
        injs, espn_live, up_games_for_inj, players_bio=players, player_week=pw
    )

    # Fingerprints for shared deterministic feature/model caches (auto-invalidate on any code/data edit)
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
    match_base_fp = compute_source_fingerprint(
        match_src_paths,
        extra_keys={"min_season": 2018, "include_upcoming": True},
        data_paths=match_data_paths,
    )
    injs_live_hash = dataframe_content_hash(
        injs_live,
        cols=("season", "week", "team", "gsis_id", "report_status", "practice_status"),
        order_invariant=True,
    )
    match_full_fp = compute_source_fingerprint(
        match_src_paths,
        extra_keys={"min_season": 2018, "include_upcoming": True, "injs_live_hash": injs_live_hash},
        data_paths=match_data_paths,
    )

    cache_hits: dict[str, bool] = {}

    # 0) Shared causal Ridge ratings (reused by both Match v9 & Player Props v2.7!)
    rr_fp = compute_source_fingerprint(
        gridiron_source_paths("ratings.py"),
        extra_keys={"min_season": 2018, "rating_config": "default"},
        data_paths=[cache_dir / "games.parquet", cache_dir / "nfl_pbp_team_game.parquet"],
    )
    if use_cache:
        rr, cache_hits["ridge_ratings"] = load_or_build_table(
            "ridge_ratings_default",
            rr_fp,
            lambda: build_causal_ridge_team_ratings(games, pbp_team_game=pbp_t, min_season=2018),
            cache_dir=cache_dir,
        )
    else:
        rr = build_causal_ridge_team_ratings(games, pbp_team_game=pbp_t, min_season=2018)
        cache_hits["ridge_ratings"] = False

    # 1) Build match features including upcoming unplayed games (Match v9 + Season-Boundary Checkpoint)
    def _build_mdf() -> pd.DataFrame:
        return build_nfl_match_features(
            games, player_week=pw, pbp_team_game=pbp_t,
            injuries=injs_live, snap_counts=snaps, xrapm_asof=xrapm_asof,
            depth_charts=dcharts, forecast_weather=fc_wx, players_bio=players,
            ridge_ratings=rr,
            min_season=2018, include_upcoming=True,
            checkpoint_cache_dir=cache_dir if use_cache else None,
        )

    if use_cache:
        mdf_all, cache_hits["match_features"] = load_or_build_table(
            "match_features", match_full_fp, _build_mdf, cache_dir=cache_dir
        )
        _write_latest_match_features_pointer(cache_dir, match_base_fp, match_full_fp)
    else:
        mdf_all = _build_mdf()
        cache_hits["match_features"] = False

    comp = mdf_all[mdf_all["actual_margin"].notna()].copy()
    max_season = int(comp["season"].max())
    up_mask = mdf_all["actual_margin"].isna()
    up_mdf = mdf_all[up_mask].copy()

    # Optional live Open-Meteo kickoff forecasts for outdoor fixtures (parallelized!)
    wx_overrides: dict[str, dict[str, Any]] = {}
    if live_weather and not up_mdf.empty:
        wx_overrides = _fetch_live_weather_parallel(up_mdf, max_days_ahead=max_days_ahead)
        for gid, fc in wx_overrides.items():
            idx = up_mdf.index[up_mdf["game_id"] == gid]
            if len(idx) == 0:
                continue
            r0 = up_mdf.loc[idx[0]]
            if not is_stadium_enclosed(r0["roof"], str(r0["home_team"])):
                w = float(np.clip(fc["wind_mph"], 0.0, 35.0))
                t_f = float(fc["temp_f"])
                cold_v = max(0.0, 40.0 - t_f)
                up_mdf.loc[idx, "outdoor_wind"] = w
                up_mdf.loc[idx, "wind_excess"] = max(0.0, w - 10.0)
                up_mdf.loc[idx, "outdoor_cold"] = cold_v
                if "wind_cold_int" in up_mdf.columns:
                    up_mdf.loc[idx, "wind_cold_int"] = (w * cold_v) / 100.0
                if "outdoor_precip" in up_mdf.columns and fc.get("precip_mm") is not None:
                    up_mdf.loc[idx, "outdoor_precip"] = math.log1p(float(np.clip(fc["precip_mm"], 0.0, 20.0)))

    # Fit Champion v4 Match Model on ALL completed games through max_season
    mm = fit_nfl_match_model(mdf_all, train_min_season=2018, train_max_season=max_season)

    # Load latest 10k-sim playoff futures (when available) to flag Week 17-18 resting/dead-rubber risk
    fut_p = cache_dir / "nfl_season_futures.parquet"
    fut_by_tm: dict[str, dict[str, float]] = {}
    if fut_p.exists():
        try:
            fdf = pd.read_parquet(fut_p)
            for fr in fdf.itertuples(index=False):
                fut_by_tm[str(fr.team).upper()] = {
                    "make_po": float(getattr(fr, "make_playoffs_pct", 50.0)),
                    "seed1": float(getattr(fr, "seed1_pct", 0.0)),
                    "win_div": float(getattr(fr, "win_div_pct", 0.0)),
                }
        except Exception:
            pass

    def _resting_risk(week_v: int, tm_code: str) -> str:
        if week_v < 17:
            return "active"
        fi = fut_by_tm.get(tm_code.upper())
        if not fi:
            return "active"
        if fi["make_po"] >= 99.5 and (fi["seed1"] >= 99.0 or (fi["seed1"] <= 0.5 and (fi["win_div"] >= 99.0 or fi["win_div"] <= 0.5))):
            return "clinched_seed"
        if fi["make_po"] <= 0.5:
            return "eliminated"
        return "active"

    match_records: list[dict[str, Any]] = []
    up_script_rows: list[dict[str, Any]] = []
    game_meta_by_id: dict[str, dict[str, Any]] = {}
    if not up_mdf.empty:
        comp_up = mm.predict_components(up_mdf)
        for i, r in enumerate(up_mdf.itertuples(index=False)):
            gid = str(r.game_id)
            ptot = float(comp_up["pred_total"][i])
            pmgn = float(comp_up["pred_margin"][i])
            pwp = float(comp_up["home_win_prob"][i])
            msd = float(comp_up["margin_sigma"][i])
            tsd = float(comp_up["total_sigma"][i])
            up_script_rows.append({"game_id": gid, "pred_total": ptot, "pred_margin": pmgn})

            tl = float(r.total_line) if pd.notna(r.total_line) else None
            sl = float(r.spread_line) if pd.notna(r.spread_line) else None
            p_over = float(mm.predict_over_prob(up_mdf.iloc[i : i + 1], tl)[0]) if tl is not None else None
            p_cov = float(mm.predict_cover_prob(up_mdf.iloc[i : i + 1], sl)[0]) if sl is not None else None

            wx_info = wx_overrides.get(gid) or {
                "wind_mph": round(float(r.outdoor_wind), 1),
                "temp_f": None,
                "source": "dome_fixed" if r.is_dome > 0.5 else "nflverse_default",
            }
            espn_g = espn_live["games"].get((str(r.away_team), str(r.home_team)), {})
            inact_conf = bool(espn_g.get("inactives_confirmed", False))
            h_rest_risk = _resting_risk(int(r.week), str(r.home_team))
            a_rest_risk = _resting_risk(int(r.week), str(r.away_team))
            game_meta_by_id[gid] = {
                "inactives_confirmed": inact_conf,
                "minutes_to_kickoff": espn_g.get("minutes_to_kickoff"),
                "resting_by_team": {str(r.home_team).upper(): h_rest_risk, str(r.away_team).upper(): a_rest_risk},
            }
            match_records.append({
                "game_id": gid,
                "season": int(r.season),
                "week": int(r.week),
                "game_type": str(r.game_type),
                "gameday": pd.Timestamp(r.gameday_dt).strftime("%Y-%m-%d"),
                "gametime_et": str(r.gametime),
                "home_team": str(r.home_team),
                "away_team": str(r.away_team),
                "market_free": True,
                "minutes_to_kickoff": espn_g.get("minutes_to_kickoff"),
                "inactives_confirmed": inact_conf,
                "home_resting_risk": h_rest_risk,
                "away_resting_risk": a_rest_risk,
                "pred_margin": round(pmgn, 2),
                "margin_sigma": round(msd, 2),
                "pred_total": round(ptot, 2),
                "total_sigma": round(tsd, 2),
                "home_win_prob": round(pwp, 4),
                "away_win_prob": round(1.0 - pwp, 4),
                "fair_home_ml": round(1.0 / max(0.005, pwp), 2),
                "fair_away_ml": round(1.0 / max(0.005, 1.0 - pwp), 2),
                "vegas_spread_line": sl,
                "vegas_total_line": tl,
                "vegas_home_wp": round(float(r.vegas_home_wp), 4) if pd.notna(r.vegas_home_wp) else None,
                "model_home_cover_prob": round(p_cov, 4) if p_cov is not None else None,
                "model_over_prob": round(p_over, 4) if p_over is not None else None,
                "is_dome": bool(r.is_dome > 0.5),
                "weather": wx_info,
            })

    # 2) Build historical player features + latest causal state, fit 6-prop 3-family ensemble on all completed games
    mscript_fp = compute_source_fingerprint(
        match_src_paths,
        extra_keys={"min_season": 2018, "n_completed": int(len(comp))},
        data_paths=match_data_paths,
    )
    if use_cache:
        mscript_hist, cache_hits["match_script_hist"] = load_or_build_table(
            "match_script_hist",
            mscript_fp,
            lambda: build_expanding_match_script(comp),
            cache_dir=cache_dir,
        )
    else:
        mscript_hist = build_expanding_match_script(comp)
        cache_hits["match_script_hist"] = False
    mscript_full = pd.concat([mscript_hist, pd.DataFrame(up_script_rows)], ignore_index=True)

    prop_cfg = NFLPropConfig(script_source="model", model_family="ensemble3")
    prop_data_paths = [
        cache_dir / name
        for name in (
            "games.parquet",
            "nfl_player_week_all.parquet",
            "nfl_snap_counts_all.parquet",
            "nfl_injuries_all.parquet",
            "nfl_pbp_player_game.parquet",
            "nfl_pbp_team_game.parquet",
            "players.parquet",
            "ngs_passing.parquet",
            "ngs_rushing.parquet",
            "ngs_receiving.parquet",
            "nfl_depth_charts_all.parquet",
            "nfl_xrapm_by_season_asof.parquet",
            "nfl_historical_forecast_weather.parquet",
        )
    ]
    prop_src_paths = gridiron_source_paths(
        "player_props.py", "match_model.py", "ratings.py", "weather.py", "distributions.py"
    )
    # Match merge_espn_live_injuries' dedup on historical completed games so historical feat_hist
    # is 100% bit-exact AND completely invariant to live ESPN upcoming-week updates!
    injs_base_dedup = (
        injs.drop_duplicates(subset=["season", "week", "team", "gsis_id"], keep="last").reset_index(drop=True)
        if (injs is not None and not injs.empty and {"season", "week", "team", "gsis_id"}.issubset(injs.columns))
        else injs
    )
    prop_feat_fp = compute_source_fingerprint(
        prop_src_paths,
        extra_keys={
            "config": prop_cfg,
            "mscript_hist_fp": mscript_fp,
            "injs_dedup": True,
        },
        data_paths=prop_data_paths,
    )

    def _build_prop_hist_and_base_state() -> tuple[pd.DataFrame, dict[str, Any]]:
        out = _build_causal_state_and_features(
            pw, games, snap_counts=snaps, injuries=injs_base_dedup,
            config=prop_cfg,
            pbp_player_game=pbp_p, pbp_team_game=pbp_t, ridge_ratings=rr,
            match_script_df=mscript_hist, players_bio=players,
            ngs_passing=ngs_p, ngs_rushing=ngs_ru, ngs_receiving=ngs_re,
            depth_charts=dcharts, xrapm_asof=xrapm_asof,
            return_state=True,
            checkpoint_cache_dir=cache_dir if use_cache else None,
        )
        assert isinstance(out, tuple)
        return out

    if use_cache:
        feat_hist, base_state, cache_hits["prop_features"] = load_or_build_checkpoint(
            "prop_causal_state_and_features",
            prop_feat_fp,
            _build_prop_hist_and_base_state,
            cache_dir=cache_dir,
        )
        causal_state = overlay_live_injuries_on_prop_state(base_state, injs_live)
    else:
        feat_hist, causal_state = _build_causal_state_and_features(
            pw, games, snap_counts=snaps, injuries=injs_live,
            config=prop_cfg,
            pbp_player_game=pbp_p, pbp_team_game=pbp_t, ridge_ratings=rr,
            match_script_df=mscript_full, players_bio=players,
            ngs_passing=ngs_p, ngs_rushing=ngs_ru, ngs_receiving=ngs_re,
            depth_charts=dcharts, xrapm_asof=xrapm_asof,
            return_state=True,
        )
        cache_hits["prop_features"] = False

    prop_model_fp = compute_source_fingerprint(
        gridiron_source_paths("player_props.py", "distributions.py"),
        extra_keys={
            "prop_feat_fp": prop_feat_fp,
            "train_min_season": 2019,
            "train_max_season": max_season,
            "config": prop_cfg,
        },
    )
    if use_cache:
        prop_models, cache_hits["prop_models"] = load_or_build_object(
            "prop_models_ensemble3",
            prop_model_fp,
            lambda: fit_nfl_player_prop_models(
                feat_hist, train_min_season=2019, train_max_season=max_season, config=prop_cfg
            ),
            cache_dir=cache_dir,
        )
    else:
        prop_models = fit_nfl_player_prop_models(
            feat_hist, train_min_season=2019, train_max_season=max_season, config=prop_cfg
        )
        cache_hits["prop_models"] = False

    up_games_raw = games[(games["season"] >= max_season) & games["home_score"].isna()].copy()
    up_pfeat = build_upcoming_player_features(
        up_games_raw, causal_state, ridge_ratings=rr,
        match_script_df=mscript_full, weather_overrides=wx_overrides,
        depth_charts=dcharts,
    )
    prop_records = predict_upcoming_props(prop_models, up_pfeat)

    # Enrich upcoming player props with empirical Wed/Thu/Fri p_play + ESPN T-90m official inactives
    inj_lookup: dict[tuple[int, int, str], tuple[str, str]] = {}
    if injs_live is not None and not injs_live.empty and "gsis_id" in injs_live.columns:
        for ir in injs_live[injs_live["season"] >= max_season].itertuples(index=False):
            if pd.notna(ir.gsis_id) and pd.notna(ir.week):
                inj_lookup[(int(ir.season), int(ir.week), str(ir.gsis_id))] = (
                    str(getattr(ir, "report_status", "") or ""),
                    str(getattr(ir, "practice_status", "") or ""),
                )

    enriched_props: list[dict[str, Any]] = []
    espn_inact = espn_live.get("inactives_by_team", {})
    espn_inj = espn_live.get("injuries_by_team", {})
    for rec in prop_records:
        tm_u = str(rec["team"]).upper()
        pn_l = str(rec["player_name"]).strip().lower()
        rep_st, prac_st = inj_lookup.get((int(rec["season"]), int(rec["week"]), str(rec["player_id"])), ("", ""))
        espn_st = espn_inj.get(tm_u, {}).get(pn_l, "")
        if espn_st:
            rep_st = espn_st
        is_inact = pn_l in espn_inact.get(tm_u, set())
        p_play = estimate_nfl_p_play(rep_st, prac_st, is_confirmed_inactive=is_inact)
        if is_inact or p_play <= 0.02:
            continue
        rec["injury_status"] = rep_st.lower() if rep_st else "active"
        rec["practice_status"] = prac_st or "none"
        rec["p_play"] = round(p_play, 3)
        rec["is_confirmed_inactive"] = False
        gm_m = game_meta_by_id.get(str(rec.get("game_id", "")), {})
        rec["inactives_confirmed"] = bool(gm_m.get("inactives_confirmed", False))
        rec["resting_risk"] = gm_m.get("resting_by_team", {}).get(tm_u, _resting_risk(int(rec.get("week", 1)), tm_u))
        enriched_props.append(rec)
    prop_records = enriched_props

    generated_at = pd.Timestamp.now("UTC").isoformat()
    match_payload = {
        "generated_at": generated_at,
        "model_version": "gridiron_match_v7_bu_wx_parity_market_free",
        "market_free": True,
        "n_games": len(match_records),
        "games": match_records,
    }
    prop_payload = {
        "generated_at": generated_at,
        "model_version": "gridiron_props_v2.6_ensemble3_market_free",
        "market_free": True,
        "n_games": int(up_games_raw["game_id"].nunique()) if not up_games_raw.empty else 0,
        "n_projections": len(prop_records),
        "projections": prop_records,
    }

    match_out = cache_dir / "upcoming_nfl_match_predictions.json"
    prop_out = cache_dir / "upcoming_nfl_player_props.json"
    for out_p, pay in ((match_out, match_payload), (prop_out, prop_payload)):
        tmp = out_p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pay, indent=2), encoding="utf-8")
        tmp.replace(out_p)

    shadow_out = cache_dir / "shadow_slate_log.jsonl"
    if write_shadow_log and (match_records or prop_records):
        append_nfl_shadow_slate_log(match_payload, prop_payload, shadow_out)

    return {
        "match_out": str(match_out),
        "prop_out": str(prop_out),
        "shadow_log": str(shadow_out) if write_shadow_log else None,
        "n_games": len(match_records),
        "n_prop_projections": len(prop_records),
        "n_live_weather": len(wx_overrides),
        "n_espn_games": len(espn_live["games"]),
        "cache_hits": cache_hits,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Export upcoming NFL match and player-prop projections.")
    ap.add_argument("--live-weather", action="store_true", help="Fetch live Open-Meteo kickoff forecasts for outdoor games.")
    ap.add_argument("--no-espn", action="store_true", help="Skip live ESPN T-90m inactives & kickoff countdown fetch.")
    ap.add_argument("--no-shadow-log", action="store_true", help="Do not append to shadow_slate_log.jsonl.")
    ap.add_argument("--no-cache", action="store_true", help="Bypass feature_cache and force full cold rebuild.")
    ap.add_argument("--cache-dir", type=pathlib.Path, default=NFL_CACHE_DIR)
    args = ap.parse_args()

    res = export_upcoming_nfl(
        cache_dir=args.cache_dir,
        live_weather=args.live_weather,
        live_espn=(not args.no_espn),
        write_shadow_log=(not args.no_shadow_log),
        use_cache=(not args.no_cache),
    )
    for k, v in res.items():
        print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
