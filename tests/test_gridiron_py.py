"""Comprehensive test suite for gridiron_py.

Verifies:
  1. Strict zero-leakage causality (mutating Week N outcomes leaves Week <= N pre-game features bit-identical).
  2. Strict market-free guarantee (mutating Vegas lines/odds leaves market-free Match & Prop predictions bit-identical).
  3. Exact orientation symmetry of NFLMatchModel on neutral sites (margin antisymmetry, total invariance, WP sum == 1).
  4. Domain-physics predictive distributions (NegBin, Zero-aware Gamma, Student-t, 7-pt GH quadrature, Power devigging).
  5. Stadium roof/altitude/travel physics and live upcoming player prop exporter (excluding Out/Doubtful players).
  6. Real local nflverse E2E OOS verification gate (all 6 props beat baseline, Match v4 physics invariants).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridiron_py import (
    EP_CLASSES,
    MARGIN_FEATS,
    NFL_CACHE_DIR,
    NFLMatchConfig,
    NFLPropConfig,
    PROP_SPECS,
    TOTAL_FEATS,
    _build_causal_state_and_features,
    add_epv_vars,
    add_wpa_vars,
    alt_line_ladder,
    american_to_decimal,
    build_causal_nfl_player_features,
    build_nfl_match_features,
    build_unified_rb_depth_lookup,
    build_upcoming_player_features,
    compute_player_epv_wpa_credit,
    devig_power_pair,
    evaluate_and_rate_kickers,
    evaluate_and_rate_punters,
    evaluate_nfl_match_oos,
    evaluate_nfl_player_props_oos,
    fit_dual_track_epv_model,
    fit_dual_track_wp_model,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
    fit_nfl_xrapm,
    gamma_over_prob,
    gh_integrated_win_prob,
    is_stadium_enclosed,
    negbin_over_prob,
    normal_gamma_crps,
    normal_gamma_over_prob,
    predict_over_prob,
    predict_upcoming_props,
    prepare_epv_plays,
    travel_context,
)


def _synthetic_nfl():
    games = pd.DataFrame([
        {
            "game_id": f"2024_0{w}_KC_BUF", "season": 2024, "week": w, "game_type": "REG",
            "gameday": f"2024-09-{1 + 7 * (w - 1):02d}", "gametime": "13:00",
            "home_team": "KC", "away_team": "BUF", "location": "Home",
            "home_score": 27.0, "away_score": 21.0,
            "roof": "outdoors", "wind": 18.0 if w == 3 else 4.0, "temp": 35.0 if w == 3 else 70.0,
            "total_line": 48.5, "spread_line": 3.5, "home_moneyline": -180.0, "away_moneyline": 155.0,
            "home_rest": 7, "away_rest": 7, "div_game": 0,
            "home_qb_id": "QB1", "away_qb_id": "QB2", "home_qb_name": "QB One", "away_qb_name": "QB Two",
        }
        for w in range(1, 5)
    ])
    pw = []
    for w in range(1, 5):
        gid = f"2024_0{w}_KC_BUF"
        pw.extend([
            {
                "game_id": gid, "season": 2024, "week": w, "player_id": "QB1", "player_display_name": "QB One",
                "position": "QB", "team": "KC", "opponent_team": "BUF", "passing_yards": 280.0, "passing_tds": 2.0,
                "rushing_yards": 20.0, "receiving_yards": 0.0, "receptions": 0.0, "targets": 0.0, "carries": 4.0,
                "attempts": 34.0, "sacks_suffered": 2.0, "rushing_tds": 0.0, "receiving_tds": 0.0,
                "target_share": 0.0, "air_yards_share": 0.0, "wopr": 0.0, "passing_epa": 8.0, "rushing_epa": 1.0,
            },
            {
                "game_id": gid, "season": 2024, "week": w, "player_id": "WR1", "player_display_name": "WR One",
                "position": "WR", "team": "KC", "opponent_team": "BUF", "passing_yards": 0.0, "passing_tds": 0.0,
                "rushing_yards": 0.0, "receiving_yards": 95.0, "receptions": 7.0, "targets": 10.0, "carries": 0.0,
                "attempts": 0.0, "sacks_suffered": 0.0, "rushing_tds": 0.0, "receiving_tds": 1.0,
                "target_share": 0.30, "air_yards_share": 0.38, "wopr": 0.65, "passing_epa": 0.0, "rushing_epa": 0.0,
            },
            {
                "game_id": gid, "season": 2024, "week": w, "player_id": "WR2", "player_display_name": "WR Two",
                "position": "WR", "team": "KC", "opponent_team": "BUF", "passing_yards": 0.0, "passing_tds": 0.0,
                "rushing_yards": 0.0, "receiving_yards": 45.0, "receptions": 4.0, "targets": 6.0, "carries": 0.0,
                "attempts": 0.0, "sacks_suffered": 0.0, "rushing_tds": 0.0, "receiving_tds": 0.0,
                "target_share": 0.18, "air_yards_share": 0.22, "wopr": 0.38, "passing_epa": 0.0, "rushing_epa": 0.0,
            },
        ])
    inj = pd.DataFrame([
        {"season": 2024, "week": 4, "team": "KC", "gsis_id": "WR1", "report_status": "Out", "practice_status": "Did Not Participate In Practice"}
    ])
    return pd.DataFrame(pw), games, inj


def test_strict_causality_and_teammate_out_redistribution() -> None:
    pw, games, inj = _synthetic_nfl()
    f1 = build_causal_nfl_player_features(pw, games, injuries=inj)

    # Mutate Week 4 outcomes heavily -> Week 1..3 & Week 4 pre-game features MUST be bit-for-bit identical!
    pw_mut = pw.copy()
    pw_mut.loc[pw_mut["week"] == 4, "receiving_yards"] = 999.0
    pw_mut.loc[pw_mut["week"] == 4, "passing_yards"] = 888.0
    f2 = build_causal_nfl_player_features(pw_mut, games, injuries=inj)
    w4_1 = f1[(f1["week"] == 4) & (f1["player_id"] == "WR2")].iloc[0]
    w4_2 = f2[(f2["week"] == 4) & (f2["player_id"] == "WR2")].iloc[0]
    assert w4_1["receiving_yards_fast"] == w4_2["receiving_yards_fast"]
    assert w4_1["passing_yards_fast"] == w4_2["passing_yards_fast"]
    # WR1 played recently & is Out in Week 4 -> WR2 must see newly-out missing_team_tshare > 0.10!
    assert w4_1["missing_team_tshare_recent"] > 0.10
    assert f1[(f1["week"] == 3) & (f1["player_id"] == "WR2")].iloc[0]["missing_team_tshare_recent"] == 0.0


def test_match_causality_and_market_free_invariance() -> None:
    pw, games, _ = _synthetic_nfl()
    m1 = build_nfl_match_features(games, player_week=pw, min_season=2024)

    # Mutate Week 4 score AND all Vegas closing lines -> pre-game model features MUST be bit-identical!
    g_mut = games.copy()
    g_mut.loc[g_mut["week"] == 4, "home_score"] = 99.0
    g_mut["total_line"] = 99.5
    g_mut["spread_line"] = -25.0
    g_mut["home_moneyline"] = 500.0
    m2 = build_nfl_match_features(g_mut, player_week=pw, min_season=2024)

    for col in (*MARGIN_FEATS, *TOTAL_FEATS):
        np.testing.assert_allclose(m1[col].to_numpy(float), m2[col].to_numpy(float), rtol=0, atol=1e-12)


def test_match_model_exact_orientation_symmetry() -> None:
    # Build synthetic multi-game dataset and fit NFLMatchModel, then verify H<->A swap on neutral site!
    rng = np.random.default_rng(7)
    n = 120
    rows = []
    teams = ["KC", "BUF", "BAL", "SF", "DET", "PHI"]
    for i in range(n):
        ht = teams[i % len(teams)]
        at = teams[(i + 1 + (i // len(teams))) % len(teams)]
        if ht == at:
            at = teams[(teams.index(at) + 1) % len(teams)]
        rows.append({
            "game_id": f"2024_{i:03d}_{at}_{ht}", "season": 2024, "week": 1 + (i % 16), "game_type": "REG",
            "gameday": (pd.Timestamp("2024-09-01") + pd.Timedelta(days=int(i // 6) * 7)).strftime("%Y-%m-%d"),
            "gametime": "13:00", "home_team": ht, "away_team": at, "location": "Home",
            "home_score": float(max(0, round(24 + rng.normal(0, 9)))),
            "away_score": float(max(0, round(21 + rng.normal(0, 9)))),
            "roof": "outdoors", "wind": float(rng.uniform(0, 20)), "temp": float(rng.uniform(30, 80)),
            "total_line": 45.0, "spread_line": 2.5, "home_moneyline": -135.0, "away_moneyline": 115.0,
            "home_rest": 7, "away_rest": 7, "div_game": 0, "home_qb_id": f"QB_{ht}", "away_qb_id": f"QB_{at}",
        })
    gdf = pd.DataFrame(rows)
    mdf = build_nfl_match_features(gdf, min_season=2024)
    mdl = fit_nfl_match_model(mdf, train_min_season=2024, train_max_season=2024)

    # Create a neutral-site pair (A vs B) and its exact mirror (B vs A)
    r_ab = mdf.iloc[-1:].copy()
    r_ab["is_home_adv"] = 0.0
    r_ba = r_ab.copy()
    for c in MARGIN_FEATS:
        r_ba[c] = -r_ab[c]

    c_ab = mdl.predict_components(r_ab)
    c_ba = mdl.predict_components(r_ba)
    assert abs(float(c_ab["pred_margin"][0]) + float(c_ba["pred_margin"][0])) < 1e-10
    assert abs(float(c_ab["pred_total"][0]) - float(c_ba["pred_total"][0])) < 1e-10
    assert abs(float(c_ab["home_win_prob"][0]) + float(c_ba["home_win_prob"][0]) - 1.0) < 1e-10


def test_distributions_and_power_devigging() -> None:
    assert predict_over_prob(70.0, 25.0, 55.5) > predict_over_prob(70.0, 25.0, 70.5) > predict_over_prob(70.0, 25.0, 85.5)
    assert float(gamma_over_prob(55.0, 28.0, 24.5)) > float(gamma_over_prob(55.0, 28.0, 49.5)) > float(gamma_over_prob(55.0, 28.0, 74.5))
    assert float(normal_gamma_over_prob(60.0, 30.0, 39.5)) > float(normal_gamma_over_prob(60.0, 30.0, 59.5)) > float(normal_gamma_over_prob(60.0, 30.0, 79.5))
    assert float(normal_gamma_crps(np.array([62.0]), np.array([60.0]), np.array([28.0]))[0]) > 0.0
    assert float(negbin_over_prob(4.5, 8.0, 2.5)) > float(negbin_over_prob(4.5, 8.0, 4.5)) > float(negbin_over_prob(4.5, 8.0, 6.5))

    lad = alt_line_ladder("receiving_yards", 62.0, 30.0)
    vals = list(lad.values())
    assert len(vals) >= 5 and all(vals[i] >= vals[i + 1] for i in range(len(vals) - 1))

    # GH quadrature symmetry around 0 margin
    p0 = float(gh_integrated_win_prob(np.array([0.0]), np.array([12.0]), np.array([3.0]), df=14.0, line=0.0)[0])
    assert abs(p0 - 0.5) < 1e-9

    # Power devigging sums to 1.0 and removes vig cleanly
    d_h = american_to_decimal(-110.0)
    d_a = american_to_decimal(-110.0)
    p_h = float(devig_power_pair(d_h, d_a))
    assert abs(p_h - 0.5) < 1e-6
    p_fav = float(devig_power_pair(american_to_decimal(-200.0), american_to_decimal(170.0)))
    p_dog = float(devig_power_pair(american_to_decimal(170.0), american_to_decimal(-200.0)))
    assert abs((p_fav + p_dog) - 1.0) < 1e-6 and 0.60 < p_fav < 0.67


def test_weather_and_upcoming_exporter_smoke() -> None:
    assert is_stadium_enclosed("dome", "DET") is True
    assert is_stadium_enclosed("closed", "DAL") is True
    assert is_stadium_enclosed("outdoors", "BUF") is False
    tc = travel_context("DEN", "MIA", "Home")
    assert tc["altitude_km"] > 1.5 and tc["travel_miles"] > 1.5 and tc["is_neutral"] == 0.0

    # Upcoming player features must exclude players listed Out for the upcoming week
    pw, games, inj = _synthetic_nfl()
    _, state = _build_causal_state_and_features(pw, games, injuries=inj, return_state=True)
    up_g = pd.DataFrame([{
        "game_id": "2024_05_BUF_KC", "season": 2024, "week": 5, "gameday": "2024-09-29",
        "home_team": "KC", "away_team": "BUF", "roof": "outdoors", "wind": 8.0, "temp": 65.0,
        "home_rest": 7, "away_rest": 7, "home_qb_id": "QB1", "away_qb_id": "QB2",
    }])
    state["out_by_swt"][(2024, 5, "KC")].add("WR1")
    up_f = build_upcoming_player_features(up_g, state)
    assert "WR2" in set(up_f["player_id"])
    assert "WR1" not in set(up_f["player_id"])


def test_epv_wpa_and_player_credit_invariants() -> None:
    # Synthetic multi-play games verifying 7-class simplex, delta_epv_geo sign, wp_neutral monotonicity, and air/YAC credit split
    rng = np.random.default_rng(123)
    rows = []
    for g in range(1, 35):
        gid = f"2024_01_A{g}_B{g}"
        h_won = 1 if g % 2 == 0 else 0
        hs, as_ = (24.0, 17.0) if h_won else (14.0, 27.0)
        for pid in range(1, 25):
            is_h = (pid % 6) < 3
            pos = f"B{g}" if is_h else f"A{g}"
            dfn = f"A{g}" if is_h else f"B{g}"
            sd = float((pid - 12) * (1 if h_won else -1)) * (1 if is_h else -1)
            scored_td = (pid == 24)
            rows.append({
                "game_id": gid, "play_id": float(pid * 10), "season": 2024, "week": 1,
                "qtr": 1 + (pid // 7), "game_half": "Half1" if pid <= 12 else "Half2",
                "home_team": f"B{g}", "away_team": f"A{g}", "posteam": pos, "defteam": dfn,
                "play_type": "pass" if pid % 2 == 0 else "run",
                "down": 1 + (pid % 4), "ydstogo": float(rng.integers(1, 16)),
                "yardline_100": float(rng.integers(5, 90)), "goal_to_go": 0.0,
                "yards_gained": 20.0 if scored_td else float(rng.integers(-3, 18)),
                "half_seconds_remaining": float(max(10, 1800 - (pid % 12) * 140)),
                "game_seconds_remaining": float(max(10, 3600 - pid * 140)),
                "posteam_timeouts_remaining": 3.0, "defteam_timeouts_remaining": 3.0,
                "score_differential": sd, "posteam_score": 10.0, "defteam_score": 10.0 - sd,
                "posteam_score_post": 16.0 if scored_td else 10.0, "defteam_score_post": 10.0 - sd,
                "home_score": hs, "away_score": as_, "total_home_score": hs, "total_away_score": as_,
                "home_opening_kickoff": 1.0, "roof": "outdoors", "wind": 5.0, "temp": 65.0,
                "complete_pass": 1.0 if pid % 2 == 0 else 0.0, "sack": 0.0, "interception": 0.0,
                "air_yards": 10.0, "passer_player_id": f"QB_{pos}", "receiver_player_id": f"WR_{pos}",
                "rusher_player_id": f"RB_{pos}", "solo_tackle_1_player_id": f"LB_{dfn}",
            })
    pbp = pd.DataFrame(rows)
    plays = prepare_epv_plays(pbp)
    epv_m = fit_dual_track_epv_model(plays, train_max_season=2024, fit_full_track=False)
    plays = add_epv_vars(plays, epv_m)
    prob_sums = plays[[f"epv_p_{c}" for c in EP_CLASSES]].sum(axis=1).to_numpy(float)
    np.testing.assert_allclose(prob_sums, 1.0, atol=1e-6)
    # Scoring a TD on the last play must yield positive delta_epv_geo (epv_after == +7)
    td_plays = plays[plays["_play_pos_pts"] == 7.0]
    assert (td_plays["epv_geo_after"] == 7.0).all() and (td_plays["delta_epv_geo"] > 0.0).all()

    wp_m = fit_dual_track_wp_model(plays, train_max_season=2024, fit_full_track=False)
    plays = add_wpa_vars(plays, wp_m)
    assert plays["wp_neutral"].between(0.001, 0.999).all()
    # Monotonicity check: +14 score lead must have >= WP than -14 deficit in identical state!
    probe = plays.iloc[:2].copy()
    probe["score_differential"] = [-14.0, 14.0]
    probe["exp_score_diff"] = probe["score_differential"] + probe["epv_geo"]
    probe["exp_score_diff_time_ratio"] = probe["exp_score_diff"] / np.sqrt((probe["game_seconds_remaining"] + 60.0) / 3600.0)
    wp_pair = wp_m.predict_wp_neutral(probe)
    assert wp_pair[1] >= wp_pair[0]

    # Air/YAC credit split must sum exactly to total offensive delta_epv_geo on pass+run plays!
    cred = compute_player_epv_wpa_credit(plays)
    off_sum = cred["epv_pass"].sum() + cred["epv_rec"].sum() + cred["epv_rush"].sum()
    np.testing.assert_allclose(off_sum, plays["delta_epv_geo"].sum(), rtol=1e-5, atol=1e-5)


def test_unified_rb_depth_chart_schema_and_causality() -> None:
    games = pd.DataFrame([
        {"game_id": "2024_05_SF_ARI", "season": 2024, "week": 5, "gameday": "2024-10-06", "home_team": "SF", "away_team": "ARI"},
        {"game_id": "2025_01_SF_SEA", "season": 2025, "week": 1, "gameday": "2025-09-07", "home_team": "SEA", "away_team": "SF"},
    ])
    dc = pd.DataFrame([
        # 2018-2024 schema (must ignore KR rank=1 and keep RB rank=1/2!)
        {"season": 2024.0, "week": 5.0, "club_code": "SF", "depth_position": "KR", "depth_team": "1", "gsis_id": "RB_RET", "dt": None, "team": None, "pos_abb": None, "pos_rank": np.nan},
        {"season": 2024.0, "week": 5.0, "club_code": "SF", "depth_position": "RB", "depth_team": "1", "gsis_id": "RB_1", "dt": None, "team": None, "pos_abb": None, "pos_rank": np.nan},
        {"season": 2024.0, "week": 5.0, "club_code": "SF", "depth_position": "RB", "depth_team": "2", "gsis_id": "RB_2", "dt": None, "team": None, "pos_abb": None, "pos_rank": np.nan},
        # 2025-2026 schema: snapshot BEFORE gameday must be used; snapshot ON/AFTER gameday must be ignored!
        {"season": np.nan, "week": np.nan, "club_code": None, "depth_position": None, "depth_team": None, "gsis_id": "RB_1", "dt": "2025-09-05T12:00:00Z", "team": "SF", "pos_abb": "RB", "pos_rank": 1.0},
        {"season": np.nan, "week": np.nan, "club_code": None, "depth_position": None, "depth_team": None, "gsis_id": "RB_2", "dt": "2025-09-05T12:00:00Z", "team": "SF", "pos_abb": "RB", "pos_rank": 2.0},
        {"season": np.nan, "week": np.nan, "club_code": None, "depth_position": None, "depth_team": None, "gsis_id": "RB_LEAK", "dt": "2025-09-08T12:00:00Z", "team": "SF", "pos_abb": "RB", "pos_rank": 1.0},
    ])
    lk = build_unified_rb_depth_lookup(dc, games)
    assert lk[("2024_05_SF_ARI", "SF")] == {"RB_1": 1, "RB_2": 2}
    assert lk[("2025_01_SF_SEA", "SF")] == {"RB_1": 1, "RB_2": 2}
    assert "RB_LEAK" not in lk[("2025_01_SF_SEA", "SF")]


def test_xfg_and_xpunt_skill_rating_physics() -> None:
    # Synthetic FG + Punt test verifying distance/altitude physics and that perfect kicker/punter rank #1
    from gridiron_py.skill_models import _enrich_env_columns

    rng = np.random.default_rng(99)
    rows = []
    for i in range(180):
        sea = 2024 if i < 140 else 2025
        dist = float(rng.integers(24, 58))
        is_elite = (i % 2 == 0)
        p_true = 1.0 / (1.0 + np.exp((dist - (54.0 if is_elite else 42.0)) / 6.0))
        made = "made" if rng.random() < p_true else "missed"
        rows.append({
            "game_id": f"{sea}_01_A_B_{i}", "play_id": float(i), "season": sea, "week": 1,
            "game_date": f"{sea}-10-01", "home_team": "DEN" if i % 3 == 0 else "KC", "away_team": "BUF",
            "posteam": "KC", "defteam": "BUF", "play_type": "field_goal",
            "roof": "outdoors", "surface": "grass", "wind": 5.0, "temp": 65.0,
            "kick_distance": dist, "field_goal_result": made,
            "kicker_player_id": "K_ELITE" if is_elite else "K_AVG",
            "kicker_player_name": "Elite Kicker" if is_elite else "Avg Kicker",
            "score_differential": 0.0, "game_seconds_remaining": 1200.0,
        })
    for i in range(180):
        sea = 2024 if i < 140 else 2025
        yl = float(rng.integers(45, 90))
        is_elite = (i % 2 == 0)
        kdist = float(np.clip((52.0 if is_elite else 42.0) + rng.normal(0, 4.0), 25.0, min(72.0, yl - 3.0)))
        rows.append({
            "game_id": f"{sea}_01_A_B_P{i}", "play_id": float(i + 500), "season": sea, "week": 1,
            "game_date": f"{sea}-10-01", "home_team": "KC", "away_team": "BUF",
            "posteam": "KC", "defteam": "BUF", "play_type": "punt",
            "roof": "outdoors", "surface": "grass", "wind": 5.0, "temp": 65.0,
            "yardline_100": yl, "kick_distance": kdist, "return_yards": 3.0,
            "punt_blocked": 0.0, "touchback": 0.0, "punt_inside_twenty": 1.0 if (yl - kdist) <= 20.0 else 0.0,
            "punter_player_id": "P_ELITE" if is_elite else "P_AVG",
            "punter_player_name": "Elite Punter" if is_elite else "Avg Punter",
        })
    pbp_s = _enrich_env_columns(pd.DataFrame(rows))
    fg_m, fg_oos, k_df = evaluate_and_rate_kickers(pbp_s, train_max_season=2024)
    assert fg_oos["n_kicks"] == 40
    # 30-yard FG must have higher make probability than 55-yard FG!
    probe = pbp_s[pbp_s["play_type"] == "field_goal"].iloc[:2].copy()
    probe["kick_distance"] = [30.0, 55.0]
    probe["kick_dist_sq"] = (probe["kick_distance"] - 40.0) ** 2
    probe["is_late_close"] = 0.0
    p_fg = fg_m.predict_prob(probe)
    assert p_fg[0] > p_fg[1]
    assert k_df.iloc[0]["player_id"] == "K_ELITE"

    _, pu_oos, p_df = evaluate_and_rate_punters(pbp_s, train_max_season=2024)
    assert pu_oos["n_punts"] == 40
    assert p_df.iloc[0]["player_id"] == "P_ELITE"

    # Empirical-Bayes DerSimonian-Laird k_prior physics: strong true skill spread -> smaller k_prior than pure noise!
    from gridiron_py.skill_models import estimate_eb_k_prior
    eb_sig = pd.DataFrame({
        "pid": np.repeat([f"P{i}" for i in range(12)], 40),
        "val": np.concatenate([rng.normal(loc=(i - 5.5) * 0.6, scale=1.0, size=40) for i in range(12)]),
    })
    eb_noise = pd.DataFrame({
        "pid": np.repeat([f"P{i}" for i in range(12)], 40),
        "val": rng.normal(loc=0.0, scale=1.0, size=480),
    })
    k_sig = estimate_eb_k_prior(eb_sig, "pid", "val", min_n=15)
    k_noise = estimate_eb_k_prior(eb_noise, "pid", "val", min_n=15)
    assert k_sig < k_noise and k_sig < 15.0 and k_noise > 80.0

    # Directional OL gap-weighting physics: sum(weights) == 5.0 and left-end run loads heaviest on LT > LG > C > RG > RT!
    from gridiron_py.skill_models import _ol_gap_weights, build_position_slot_maps
    ol_ids = ["OL_LT", "OL_LG", "OL_C", "OL_RG", "OL_RT"]
    car_slots = {"OL_LT": "LT", "OL_LG": "LG", "OL_C": "C", "OL_RG": "RG", "OL_RT": "RT"}
    w_left = _ol_gap_weights(ol_ids, 2024, "left", "end", {}, car_slots, alpha=1.2)
    np.testing.assert_allclose(sum(w_left), 5.0, atol=1e-6)
    assert w_left[0] > w_left[1] > w_left[2] > w_left[3] > w_left[4]
    # EDGE vs OFFBALL_LB empirical separation on OLB/LB base positions
    bio = pd.DataFrame([
        {"gsis_id": "P_EDGE", "display_name": "Star Edge", "position": "LB"},
        {"gsis_id": "P_ILB", "display_name": "Star ILB", "position": "LB"},
        {"gsis_id": "P_CB", "display_name": "Star CB", "position": "CB"},
    ])
    pw_s = pd.DataFrame([
        {"player_id": "P_EDGE", "def_sacks": 18.0, "def_qb_hits": 35.0, "def_tackles_solo": 35.0, "def_pass_defended": 2.0},
        {"player_id": "P_ILB", "def_sacks": 2.0, "def_qb_hits": 5.0, "def_tackles_solo": 95.0, "def_pass_defended": 10.0},
        {"player_id": "P_CB", "def_sacks": 0.0, "def_qb_hits": 0.0, "def_tackles_solo": 45.0, "def_pass_defended": 18.0},
    ])
    _, _, role_m, _ = build_position_slot_maps(None, bio, pw_s)
    assert role_m["P_EDGE"] == "EDGE" and role_m["P_ILB"] == "OFFBALL_LB" and role_m["P_CB"] == "CB"


def test_real_nflverse_e2e_oos() -> None:
    pw_p = NFL_CACHE_DIR / "nfl_player_week_all.parquet"
    g_p = NFL_CACHE_DIR / "games.parquet"
    if not (pw_p.exists() and g_p.exists()):
        pytest.skip("local nflverse cache absent")
    pw = pd.read_parquet(pw_p)
    games = pd.read_parquet(g_p)
    snaps = pd.read_parquet(NFL_CACHE_DIR / "nfl_snap_counts_all.parquet") if (NFL_CACHE_DIR / "nfl_snap_counts_all.parquet").exists() else None
    injs = pd.read_parquet(NFL_CACHE_DIR / "nfl_injuries_all.parquet") if (NFL_CACHE_DIR / "nfl_injuries_all.parquet").exists() else None
    pbp_t = pd.read_parquet(NFL_CACHE_DIR / "nfl_pbp_team_game.parquet") if (NFL_CACHE_DIR / "nfl_pbp_team_game.parquet").exists() else None
    pbp_p = pd.read_parquet(NFL_CACHE_DIR / "nfl_pbp_player_game.parquet") if (NFL_CACHE_DIR / "nfl_pbp_player_game.parquet").exists() else None
    dcharts = pd.read_parquet(NFL_CACHE_DIR / "nfl_depth_charts_all.parquet") if (NFL_CACHE_DIR / "nfl_depth_charts_all.parquet").exists() else None
    xrapm_asof = pd.read_parquet(NFL_CACHE_DIR / "nfl_xrapm_by_season_asof.parquet") if (NFL_CACHE_DIR / "nfl_xrapm_by_season_asof.parquet").exists() else None

    # Match model v6 E2E check (causal xRAPM injury-replacement + W1-6 Sigmoid Bottom-Up 22-Man Roster Blend)
    mdf = build_nfl_match_features(
        games, player_week=pw, pbp_team_game=pbp_t,
        injuries=injs, snap_counts=snaps, xrapm_asof=xrapm_asof, depth_charts=dcharts, min_season=2018,
    )
    mm = fit_nfl_match_model(mdf, train_min_season=2018, train_max_season=2024)
    mev = evaluate_nfl_match_oos(mm, mdf, test_min_season=2025)
    assert mev["n_games"] >= 200
    assert mev["wind_coef_pts"] < 0.0
    assert mev["ml_ll_model"] < 0.64

    # Fast linear 6-prop market-free E2E check (all 6 props beat rolling baseline AND proper dist beats homoscedastic Normal!)
    feat = build_causal_nfl_player_features(
        pw[pw["season"] >= 2021], games, snap_counts=snaps, injuries=injs,
        config=NFLPropConfig(model_family="linear", script_source="model"),
        pbp_player_game=pbp_p, pbp_team_game=pbp_t,
        depth_charts=dcharts, xrapm_asof=xrapm_asof,
    )
    models = fit_nfl_player_prop_models(
        feat, train_min_season=2021, train_max_season=2024,
        config=NFLPropConfig(model_family="linear", script_source="model"),
    )
    assert models.market_free is True
    ev = evaluate_nfl_player_props_oos(models, feat, test_min_season=2025)
    assert len(ev) == len(PROP_SPECS)
    assert (ev["delta"] < 0.0).all(), f"Expected all 6 props to beat baseline:\n{ev}"
    # Proper Gamma / NegBin / Heteroscedastic Student-t distributions must beat homoscedastic Normal CRPS on skewed/count props!
    skew_cnt = ev[ev["prop"].isin(["passing_tds", "rushing_yards", "receiving_yards", "receptions"])]
    assert (skew_cnt["crps_gain"] < 0.0).all(), f"Expected proper distributions to beat homoscedastic Normal CRPS:\n{skew_cnt}"


def test_nfl_season_simulator_invariants() -> None:
    from gridiron_py.simulator import NFL_DIVISIONS, simulate_nfl_season_and_playoffs

    teams = sorted(NFL_DIVISIONS.keys())
    # Build a balanced synthetic 17-week schedule (half completed, half upcoming)
    rows = []
    for wk in range(1, 17):
        order = teams[(wk * 3) % 32 :] + teams[: (wk * 3) % 32]
        for i in range(0, 32, 2):
            ht, at = order[i], order[i + 1]
            done = wk <= 8
            rows.append({
                "game_id": f"2026_{wk:02d}_{at}_{ht}",
                "season": 2026,
                "week": wk,
                "game_type": "REG",
                "home_team": ht,
                "away_team": at,
                "home_score": 24.0 if done else np.nan,
                "away_score": 17.0 if done else np.nan,
            })
    sched = pd.DataFrame(rows)
    ratings = {t: 0.0 for t in teams}
    ratings["BUF"] = 6.5
    ratings["NYJ"] = -6.5

    fut = simulate_nfl_season_and_playoffs(sched, ratings, n_sims=2_000, seed=42)
    assert len(fut) == 32
    assert abs(float(fut["win_sb_pct"].sum()) - 100.0) <= 1.2
    assert abs(float(fut[fut["conference"] == "AFC"]["win_conf_pct"].sum()) - 100.0) <= 1.2
    assert abs(float(fut[fut["conference"] == "NFC"]["win_conf_pct"].sum()) - 100.0) <= 1.2
    assert abs(float(fut["make_playoffs_pct"].sum()) - 1400.0) <= 2.5
    for _, grp in fut.groupby("division"):
        assert abs(float(grp["win_div_pct"].sum()) - 100.0) <= 0.8
    buf_sb = float(fut.loc[fut["team"] == "BUF", "win_sb_pct"].iloc[0])
    nyj_sb = float(fut.loc[fut["team"] == "NYJ", "win_sb_pct"].iloc[0])
    assert buf_sb > nyj_sb + 5.0

    # Playoff HFA + #1-seed Divisional Bye monotonicity check (with identical seed for paired comparison)
    fut_nobye = simulate_nfl_season_and_playoffs(sched, ratings, playoff_hfa_pts=1.9, div_bye_pts=0.0, n_sims=2_000, seed=42)
    fut_bye = simulate_nfl_season_and_playoffs(sched, ratings, playoff_hfa_pts=3.0, div_bye_pts=2.5, n_sims=2_000, seed=42)
    assert float(fut_bye.loc[fut_bye["team"] == "BUF", "win_sb_pct"].iloc[0]) > float(fut_nobye.loc[fut_nobye["team"] == "BUF", "win_sb_pct"].iloc[0])


def test_nfl_simulator_exact_h2h_and_sov_tiebreakers() -> None:
    from gridiron_py.simulator import NFL_DIVISIONS, simulate_nfl_season_and_playoffs

    teams = sorted(NFL_DIVISIONS.keys())
    ratings = {t: 0.0 for t in teams}

    # Case 1: Exact Rule #1 Head-to-Head beats Division Record & Point Differential!
    # CHI & DET finish tied 3-1; CHI swept DET 2-0 H2H (by +1 each), while DET went 2-0 vs GB/MIN (+30 each)
    # and CHI went 1-1 vs GB/MIN (losing by -40 to GB -> DET has better div_pct if H2H wasn't first? Wait:
    # make both 3-1 overall where CHI beats DET twice (+1) & beats AFC team (+1), loses to MIN (-40) -> div 2-1, PD -37;
    # DET beats GB (+30), MIN (+30), AFC team (+30), loses to CHI twice -> wait to tie 3-2 overall:
    # CHI beats DET (2-0) + beats NYJ (1-0), loses to GB (-40) & MIN (-40) -> 3-2 overall, 2-2 div, PD -77
    # DET beats GB (+30), MIN (+30), GB (+30), loses to CHI twice (-1 each) -> 3-2 overall, 3-2 div, PD +88!
    # Even though DET has BETTER div_pct (3/5 vs 2/4? Make same div_games=4: DET beats GB, MIN, MIN -> 3-1 div? Wait 2 losses to CHI = 3-2 div = 0.60 > CHI 2-2 div = 0.50!)
    # NFL Rule #1 H2H (CHI 2-0 vs DET) MUST give CHI 100.0% NFC North!
    g_h2h = pd.DataFrame([
        {"game_id": "1", "season": 2026, "week": 1, "game_type": "REG", "home_team": "CHI", "away_team": "DET", "home_score": 21.0, "away_score": 20.0},
        {"game_id": "2", "season": 2026, "week": 2, "game_type": "REG", "home_team": "DET", "away_team": "CHI", "home_score": 20.0, "away_score": 21.0},
        {"game_id": "3", "season": 2026, "week": 3, "game_type": "REG", "home_team": "CHI", "away_team": "GB", "home_score": 0.0, "away_score": 40.0},
        {"game_id": "4", "season": 2026, "week": 4, "game_type": "REG", "home_team": "CHI", "away_team": "MIN", "home_score": 0.0, "away_score": 40.0},
        {"game_id": "5", "season": 2026, "week": 5, "game_type": "REG", "home_team": "CHI", "away_team": "NYJ", "home_score": 14.0, "away_score": 13.0},
        {"game_id": "6", "season": 2026, "week": 3, "game_type": "REG", "home_team": "DET", "away_team": "GB", "home_score": 37.0, "away_score": 7.0},
        {"game_id": "7", "season": 2026, "week": 4, "game_type": "REG", "home_team": "DET", "away_team": "MIN", "home_score": 37.0, "away_score": 7.0},
        {"game_id": "8", "season": 2026, "week": 5, "game_type": "REG", "home_team": "DET", "away_team": "GB", "home_score": 37.0, "away_score": 7.0},
        # Give GB/MIN losses so neither ties CHI/DET at 3-2 (0.600)
        {"game_id": "9", "season": 2026, "week": 6, "game_type": "REG", "home_team": "SF", "away_team": "GB", "home_score": 30.0, "away_score": 0.0},
        {"game_id": "10", "season": 2026, "week": 6, "game_type": "REG", "home_team": "SF", "away_team": "MIN", "home_score": 30.0, "away_score": 0.0},
        {"game_id": "11", "season": 2026, "week": 7, "game_type": "REG", "home_team": "LA", "away_team": "MIN", "home_score": 30.0, "away_score": 0.0},
    ])
    fut_h2h = simulate_nfl_season_and_playoffs(g_h2h, ratings, n_sims=200, seed=7)
    assert float(fut_h2h.loc[fut_h2h["team"] == "CHI", "win_div_pct"].iloc[0]) == 100.0
    assert float(fut_h2h.loc[fut_h2h["team"] == "DET", "win_div_pct"].iloc[0]) == 0.0

    # Case 2: Exact Rule #5 Strength of Victory (SOV) beats Point Differential!
    # DEN & KC split H2H 1-1, both 2-1 in AFC West (both beat LV), both 2-1 in AFC, no other common games;
    # DEN beats 2-0 SF (by +1), KC beats 0-2 ARI (by +50) -> identical wins (3-1), H2H (1-1), div (2-1), common (1-0), conf (2-1),
    # KC has huge PD (+50 vs +1), BUT DEN beat SF (1.000) vs KC beat ARI (0.000) -> DEN MUST win AFC West 100.0% on SOV!
    g_sov = pd.DataFrame([
        {"game_id": "1", "season": 2026, "week": 1, "game_type": "REG", "home_team": "DEN", "away_team": "KC", "home_score": 21.0, "away_score": 20.0},
        {"game_id": "2", "season": 2026, "week": 2, "game_type": "REG", "home_team": "KC", "away_team": "DEN", "home_score": 21.0, "away_score": 20.0},
        {"game_id": "3", "season": 2026, "week": 3, "game_type": "REG", "home_team": "DEN", "away_team": "LV", "home_score": 21.0, "away_score": 20.0},
        {"game_id": "4", "season": 2026, "week": 3, "game_type": "REG", "home_team": "KC", "away_team": "LV", "home_score": 50.0, "away_score": 0.0},
        {"game_id": "5", "season": 2026, "week": 4, "game_type": "REG", "home_team": "DEN", "away_team": "SF", "home_score": 21.0, "away_score": 20.0},
        {"game_id": "6", "season": 2026, "week": 4, "game_type": "REG", "home_team": "KC", "away_team": "ARI", "home_score": 60.0, "away_score": 0.0},
        # Make SF strong (2-1) and ARI weak (0-3)
        {"game_id": "7", "season": 2026, "week": 5, "game_type": "REG", "home_team": "SF", "away_team": "ARI", "home_score": 30.0, "away_score": 0.0},
        {"game_id": "8", "season": 2026, "week": 6, "game_type": "REG", "home_team": "SF", "away_team": "ARI", "home_score": 30.0, "away_score": 0.0},
    ])
    fut_sov = simulate_nfl_season_and_playoffs(g_sov, ratings, n_sims=200, seed=7)
    assert float(fut_sov.loc[fut_sov["team"] == "DEN", "win_div_pct"].iloc[0]) == 100.0
    assert float(fut_sov.loc[fut_sov["team"] == "KC", "win_div_pct"].iloc[0]) == 0.0

    # Case 3: build_causal_season_team_ratings applies W1-6 BU roster blend at Week 1 and disables BU at Week 15+!
    from types import SimpleNamespace
    from gridiron_py.match_model import BU_MARGIN_FEATS, MARGIN_FEATS
    from gridiron_py.simulator import build_causal_season_team_ratings

    m_coef = np.zeros(len(MARGIN_FEATS)); m_sd = np.ones(len(MARGIN_FEATS))
    m_coef[MARGIN_FEATS.index("ridge_mgn_pure_slow")] = 1.0
    m_coef[MARGIN_FEATS.index("qb_epa_diff")] = 10.0
    b_coef = np.zeros(len(BU_MARGIN_FEATS)); b_sd = np.ones(len(BU_MARGIN_FEATS))
    b_coef[BU_MARGIN_FEATS.index("bu_nonqb_diff")] = 1.0
    b_coef[BU_MARGIN_FEATS.index("qb_epa_diff")] = 10.0
    fake_mm = SimpleNamespace(mgn_coef=m_coef, mgn_sd=m_sd, bu_mgn_coef=b_coef, bu_mgn_sd=b_sd)

    g_syn = pd.DataFrame([
        {"game_id": "2026_01_B_A", "season": 2026, "week": 1, "game_type": "REG", "gameday": "2026-09-10", "home_team": "TB", "away_team": "NO", "home_score": np.nan, "away_score": np.nan},
        {"game_id": "2026_15_B_A", "season": 2026, "week": 15, "game_type": "REG", "gameday": "2026-12-20", "home_team": "TB", "away_team": "NO", "home_score": np.nan, "away_score": np.nan},
    ])
    rr_syn = pd.DataFrame([
        {"game_id": gid, "h_ridge_mgn_slow": 0.0, "a_ridge_mgn_slow": 0.0, "h_ridge_epa_off_slow": 0.0, "h_ridge_epa_def_slow": 0.0, "a_ridge_epa_off_slow": 0.0, "a_ridge_epa_def_slow": 0.0, "h_ridge_epa_off_fast": 0.0, "h_ridge_epa_def_fast": 0.0, "a_ridge_epa_off_fast": 0.0, "a_ridge_epa_def_fast": 0.0, "ridge_epistemic_sd": 2.0}
        for gid in ("2026_01_B_A", "2026_15_B_A")
    ])
    mdf_syn = pd.DataFrame([
        {"game_id": "2026_01_B_A", "h_qb_epa": 0.15, "a_qb_epa": -0.05, "h_bu_qb": 0.0, "a_bu_qb": 0.0, "h_bu_nonqb": 4.0, "a_bu_nonqb": -4.0},
        {"game_id": "2026_15_B_A", "h_qb_epa": 0.15, "a_qb_epa": -0.05, "h_bu_qb": 0.0, "a_bu_qb": 0.0, "h_bu_nonqb": 4.0, "a_bu_nonqb": -4.0},
    ])
    r_w1, _ = build_causal_season_team_ratings(g_syn, mdf_syn, rr_syn, fake_mm, target_season=2026, asof_week=1)
    r_w15, _ = build_causal_season_team_ratings(g_syn, mdf_syn, rr_syn, fake_mm, target_season=2026, asof_week=15)
    # At Week 1, TB gets extra BU roster edge (+4 vs -4 -> +8 * ~0.393 = +3.14 pts) on top of QB (+2.0); at Week 15, BU weight == 0.0!
    assert (r_w1["TB"] - r_w1["NO"]) > (r_w15["TB"] - r_w15["NO"]) + 2.5
    assert abs((r_w15["TB"] - r_w15["NO"]) - 2.0) < 1e-6


def test_fourth_down_wp_surface_monotonicity() -> None:
    from gridiron_py.fourth_down_and_returns import _approx_wp_from_state

    # Monotonic in score differential
    sds = np.array([-14.0, -7.0, 0.0, 7.0, 14.0])
    wp_sd = _approx_wp_from_state(sds, np.full(5, 900.0), np.full(5, 50.0), np.ones(5), np.full(5, 10.0), np.ones(5))
    assert np.all(np.diff(wp_sd) > 0.0)
    assert np.all((wp_sd > 0.0) & (wp_sd < 1.0))

    # Monotonic in field position (closer to opponent end zone = higher WP when possessing)
    yls = np.array([90.0, 70.0, 50.0, 30.0, 10.0])
    wp_yl = _approx_wp_from_state(np.zeros(5), np.full(5, 900.0), yls, np.ones(5), np.full(5, 10.0), np.ones(5))
    assert np.all(np.diff(wp_yl) > 0.0)


def test_match_v7_draft_capital_prior_and_props_v25_cols() -> None:
    from gridiron_py import PASS_TDS_COLS, RECEPTIONS_COLS, build_nfl_match_features

    assert "exp_rec_vol" in RECEPTIONS_COLS
    assert "rz_pass_att_ewma" in PASS_TDS_COLS
    # Synthetic 1-game check: #1 pick rookie QB must get higher cold-start qb_epa than UDFA rookie QB
    g = pd.DataFrame([{
        "game_id": "2026_01_NYJ_CHI", "season": 2026, "week": 1, "game_type": "REG",
        "gameday": "2026-09-10", "gametime": "13:00", "home_team": "CHI", "away_team": "NYJ",
        "home_score": 21.0, "away_score": 14.0, "home_qb_id": "QB_PICK1", "away_qb_id": "QB_UDFA",
        "home_rest": 7, "away_rest": 7, "location": "Home", "div_game": 0, "roof": "outdoors", "temp": 70.0, "wind": 5.0,
        "spread_line": 3.0, "total_line": 44.0, "home_moneyline": -150, "away_moneyline": 130,
        "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
    }])
    bio = pd.DataFrame([
        {"gsis_id": "QB_PICK1", "draft_pick": 1.0},
        {"gsis_id": "QB_UDFA", "draft_pick": 300.0},
    ])
    mdf = build_nfl_match_features(g, players_bio=bio, min_season=2026)
    assert float(mdf["qb_epa_diff"].iloc[0]) > 0.05


def test_sgp_copula_positive_negative_correlation_and_symmetry() -> None:
    from gridiron_py import NFLSGPCopulaModel, SGP_SLOTS

    n = len(SGP_SLOTS)
    S = np.eye(n)
    C = np.zeros((n, n))
    idx = {s: i for i, s in enumerate(SGP_SLOTS)}
    S[idx["QB_py"], idx["WR1_rcy"]] = S[idx["WR1_rcy"], idx["QB_py"]] = 0.35
    S[idx["WR1_rcy"], idx["WR1_rec"]] = S[idx["WR1_rec"], idx["WR1_rcy"]] = 0.72
    S[idx["QB_py"], idx["WR1_rec"]] = S[idx["WR1_rec"], idx["QB_py"]] = 0.28
    S[idx["QB_py"], idx["RB1_ry"]] = S[idx["RB1_ry"], idx["QB_py"]] = -0.15
    G = np.block([[S, C], [C.T, S]])
    cop = NFLSGPCopulaModel(SGP_SLOTS, S, C, G, 0.08, {}, 2024)

    # Positive correlation: joint > independent
    pos = cop.price_joint_prob([0.50, 0.50], ["QB_py", "WR1_rcy"], ["BUF", "BUF"])
    assert pos["p_joint"] > pos["p_indep"] + 0.04
    assert pos["corr_multiplier"] > 1.15

    # Direction flip (QB Over + WR1 Under): negative correlation -> joint < independent
    opp = cop.price_joint_prob([0.50, 0.50], ["QB_py", "WR1_rcy"], ["BUF", "BUF"], leg_directions=["over", "under"])
    assert opp["p_joint"] < opp["p_indep"] - 0.04
    assert abs((pos["p_joint"] + opp["p_joint"]) - 0.50) < 1e-4

    # Negative native correlation (QB Over + RB1 Rush Over): joint < independent
    neg = cop.price_joint_prob([0.50, 0.50], ["QB_py", "RB1_ry"], ["BUF", "BUF"])
    assert neg["p_joint"] < neg["p_indep"] - 0.01

    # 3-leg correlated stack (QB_py + WR1_rcy + WR1_rec) must dramatically beat 0.125 indep
    tri = cop.price_joint_prob([0.50, 0.50, 0.50], ["QB_py", "WR1_rcy", "WR1_rec"], ["BUF", "BUF", "BUF"], n_mc=12_000)
    assert tri["p_joint"] > 0.20 and tri["corr_multiplier"] > 1.60


def test_live_espn_injury_injection_and_backup_qb_swap() -> None:
    from gridiron_py import build_nfl_match_features, merge_espn_live_injuries

    today = pd.Timestamp.now().normalize()
    g = pd.DataFrame([
        {
            "game_id": "2026_15_BUF_KC", "season": 2026, "week": 15, "game_type": "REG",
            "gameday": (today - pd.Timedelta(days=14)).strftime("%Y-%m-%d"), "gametime": "13:00",
            "home_team": "KC", "away_team": "BUF", "home_score": 28.0, "away_score": 21.0,
            "home_qb_id": "QB_STARTER", "away_qb_id": "QB_BUF", "home_rest": 7, "away_rest": 7,
            "location": "Home", "div_game": 0, "roof": "outdoors", "temp": 55.0, "wind": 5.0,
            "spread_line": 3.0, "total_line": 46.0, "home_moneyline": -150, "away_moneyline": 130,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
        {
            "game_id": "2026_16_LAC_KC", "season": 2026, "week": 16, "game_type": "REG",
            "gameday": (today - pd.Timedelta(days=7)).strftime("%Y-%m-%d"), "gametime": "13:00",
            "home_team": "KC", "away_team": "LAC", "home_score": 24.0, "away_score": 17.0,
            "home_qb_id": "QB_STARTER", "away_qb_id": "QB_LAC", "home_rest": 7, "away_rest": 7,
            "location": "Home", "div_game": 1, "roof": "outdoors", "temp": 55.0, "wind": 5.0,
            "spread_line": 3.0, "total_line": 45.0, "home_moneyline": -150, "away_moneyline": 130,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
        {
            "game_id": "2026_17_DEN_KC", "season": 2026, "week": 17, "game_type": "REG",
            "gameday": (today - pd.Timedelta(days=2)).strftime("%Y-%m-%d"), "gametime": "13:00",
            "home_team": "KC", "away_team": "DEN", "home_score": 27.0, "away_score": 17.0,
            "home_qb_id": "QB_STARTER", "away_qb_id": "QB_DEN", "home_rest": 7, "away_rest": 7,
            "location": "Home", "div_game": 1, "roof": "outdoors", "temp": 55.0, "wind": 5.0,
            "spread_line": 3.0, "total_line": 44.0, "home_moneyline": -150, "away_moneyline": 130,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
        {
            "game_id": "2026_18_LV_KC", "season": 2026, "week": 18, "game_type": "REG",
            "gameday": (today + pd.Timedelta(days=3)).strftime("%Y-%m-%d"), "gametime": "13:00",
            "home_team": "KC", "away_team": "LV", "home_score": np.nan, "away_score": np.nan,
            "home_qb_id": None, "away_qb_id": "QB_LV", "home_rest": 7, "away_rest": 7,
            "location": "Home", "div_game": 1, "roof": "outdoors", "temp": 55.0, "wind": 5.0,
            "spread_line": 3.0, "total_line": 43.0, "home_moneyline": -150, "away_moneyline": 130,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
    ])
    bio = pd.DataFrame([
        {"gsis_id": "QB_STARTER", "display_name": "Patrick Mahomes", "latest_team": "KC", "draft_pick": 10.0},
        {"gsis_id": "QB_BACKUP", "display_name": "Carson Wentz", "latest_team": "KC", "draft_pick": 2.0},
    ])
    espn_live = {
        "games": {},
        "injuries_by_team": {"KC": {"patrick mahomes": "Out"}},
        "inactives_by_team": {"KC": {"patrick mahomes"}},
    }
    injs_merged = merge_espn_live_injuries(None, espn_live, g[g["home_score"].isna()], players_bio=bio)
    assert len(injs_merged) == 1
    assert injs_merged.iloc[0]["gsis_id"] == "QB_STARTER"
    assert injs_merged.iloc[0]["report_status"] == "Out"

    mdf_healthy = build_nfl_match_features(g, injuries=None, players_bio=bio, min_season=2026, include_upcoming=True)
    mdf_out = build_nfl_match_features(g, injuries=injs_merged, players_bio=bio, min_season=2026, include_upcoming=True)
    # When home primary QB is ruled Out via live ESPN injuries, backup_qb_diff = -(h_bk - a_bk) flips to -1.0!
    assert float(mdf_healthy.iloc[-1]["backup_qb_diff"]) == 0.0
    assert float(mdf_out.iloc[-1]["backup_qb_diff"]) == -1.0

    # Match v8 calendar-time QB decay: a QB inactive for 5 years decays strongly back toward cold-start prior
    from gridiron_py.match_model import _ewma_fast
    recent_q = _ewma_fast([(1000.0, 0.25)] * 10, 10.0, -0.09, 4.0, cur_day=1007.0, hl_days=540.0)
    stale_q = _ewma_fast([(1000.0, 0.25)] * 10, 10.0, -0.09, 4.0, cur_day=1000.0 + 1825.0, hl_days=540.0)
    assert recent_q > stale_q + 0.12


def test_shadow_clv_alt_line_side_inference() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "grade_nfl_shadow_clv",
        str(Path(__file__).resolve().parents[1] / "scripts" / "grade_nfl_shadow_clv.py"),
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert mod._infer_side("", "Xavier Worthy 25+ Yards", "receiving_yards") == "over"
    assert mod._infer_side("", "Jaxon Smith-Njigba 6+ Receptions", "receptions") == "over"
    assert mod._infer_side("", "Under 68.5", "receiving_yards") == "under"
    assert mod._infer_side("", "Emmett Johnson", "anytime_td") == "yes"
    assert mod._infer_side("", "Bijan Robinson & Falcons Win", "td_match_double") == "yes"
    assert mod._infer_odds_tier("", 1.90, "Jalen McMillan - Receiving Yds", "Over 38.5") == "main_2way"
    assert mod._infer_odds_tier("", 3.50, "Jalen McMillan - Alt Receiving Yds", "Jalen McMillan 25+ Yards") == "near_alt"
    assert mod._infer_odds_tier("", 7.00, "Jalen McMillan - Alt Receiving Yds", "Jalen McMillan 40+ Yards") == "longshot_alt"

    # Apostrophe, period, and suffix NFKD name normalization parity (live.py + grader)
    from gridiron_py.live import _norm_player_key

    for raw_a, raw_b in [
        ("Amon-Ra St. Brown", "Amon-Ra St Brown"),
        ("D'Andre Swift", "DAndre Swift"),
        ("De'Von Achane", "DeVon Achane"),
        ("Ja'Marr Chase", "JaMarr Chase"),
        ("T.J. Hockenson", "TJ Hockenson"),
        ("A.J. Brown", "AJ Brown"),
        ("D.J. Moore", "DJ Moore"),
        ("Brian Thomas Jr.", "Brian Thomas"),
        ("Kenneth Walker III", "Kenneth Walker"),
    ]:
        assert _norm_player_key(raw_a) == _norm_player_key(raw_b), f"Mismatch: {raw_a} vs {raw_b}"
        assert mod._norm_name(raw_a) == mod._norm_name(raw_b), f"Grader mismatch: {raw_a} vs {raw_b}"


def test_weibull_sgp_parity_and_feature_cache(tmp_path) -> None:
    from gridiron_py import weibull_crps, weibull_over_prob
    from gridiron_py.feature_cache import (
        compute_source_fingerprint,
        dataframe_content_hash,
        load_or_build_table,
    )
    from gridiron_py.player_props import compute_gamma_p_zero

    # 1. Zero-Aware Weibull monotonicity, bounds, and positive CRPS
    p25 = float(weibull_over_prob(60.0, 30.0, 24.5, p_zero=0.05))
    p50 = float(weibull_over_prob(60.0, 30.0, 49.5, p_zero=0.05))
    p80 = float(weibull_over_prob(60.0, 30.0, 79.5, p_zero=0.05))
    assert 0.005 <= p80 < p50 < p25 <= 0.995
    crps = weibull_crps(np.array([58.0, 0.0]), np.array([60.0, 15.0]), np.array([30.0, 12.0]), p_zero=np.array([0.04, 0.20]))
    assert np.all(np.isfinite(crps)) and np.all(crps > 0.0)

    # 2. Shared OOF logistic p_zero decreases monotonically with mu
    pz_lo = float(compute_gamma_p_zero(5.0, p_zero_base=0.2, pz_intercept=-0.5, pz_slope=-0.8))
    pz_hi = float(compute_gamma_p_zero(70.0, p_zero_base=0.2, pz_intercept=-0.5, pz_slope=-0.8))
    assert 0.0 <= pz_hi < pz_lo <= 0.50

    # 3. feature_cache fingerprint determinism & round-trip hit
    src_f = tmp_path / "dummy.py"
    src_f.write_text("x = 1\n", encoding="utf-8")
    fp1 = compute_source_fingerprint([src_f], {"k": 1})
    fp2 = compute_source_fingerprint([src_f], {"k": 1})
    assert fp1 == fp2
    src_f.write_text("x = 2\n", encoding="utf-8")
    assert compute_source_fingerprint([src_f], {"k": 1}) != fp1

    df_in = pd.DataFrame({"a": [1, 2, 3], "b": [1.5, 2.5, 3.5]})
    assert dataframe_content_hash(df_in, order_invariant=True) == dataframe_content_hash(df_in.iloc[::-1], order_invariant=True)
    calls = {"n": 0}
    def _build() -> pd.DataFrame:
        calls["n"] += 1
        return df_in.copy()
    d1, hit1 = load_or_build_table("unit_tbl", fp2, _build, cache_dir=tmp_path)
    d2, hit2 = load_or_build_table("unit_tbl", fp2, _build, cache_dir=tmp_path)
    assert (not hit1) and hit2 and calls["n"] == 1
    assert np.allclose(d1["b"].to_numpy(), d2["b"].to_numpy())

    # 4. Season-boundary checkpoint preserves bit-exact parity across seasons
    from gridiron_py import build_nfl_match_features
    g_2s = pd.DataFrame([
        {
            "game_id": "2025_01_NYJ_BUF", "season": 2025, "week": 1, "game_type": "REG",
            "gameday": "2025-09-07", "gametime": "13:00", "home_team": "BUF", "away_team": "NYJ",
            "home_score": 28.0, "away_score": 14.0, "home_qb_id": "QB_A", "away_qb_id": "QB_B",
            "home_rest": 7, "away_rest": 7, "location": "Home", "div_game": 1, "roof": "outdoors", "temp": 68.0, "wind": 6.0,
            "spread_line": 6.5, "total_line": 44.5, "home_moneyline": -250, "away_moneyline": 210,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
        {
            "game_id": "2026_01_NYJ_BUF", "season": 2026, "week": 1, "game_type": "REG",
            "gameday": "2026-09-06", "gametime": "13:00", "home_team": "BUF", "away_team": "NYJ",
            "home_score": 24.0, "away_score": 20.0, "home_qb_id": "QB_A", "away_qb_id": "QB_B",
            "home_rest": 7, "away_rest": 7, "location": "Home", "div_game": 1, "roof": "outdoors", "temp": 70.0, "wind": 5.0,
            "spread_line": 4.5, "total_line": 45.5, "home_moneyline": -200, "away_moneyline": 170,
            "home_spread_odds": -110, "away_spread_odds": -110, "over_odds": -110, "under_odds": -110,
        },
    ])
    m_plain = build_nfl_match_features(g_2s, min_season=2025)
    m_cold = build_nfl_match_features(g_2s, min_season=2025, checkpoint_cache_dir=tmp_path)
    m_warm = build_nfl_match_features(g_2s, min_season=2025, checkpoint_cache_dir=tmp_path)
    for col in ("ridge_mgn_pure_slow", "qb_epa_diff", "ridge_total_slow", "qb_unc_sum"):
        assert np.allclose(m_plain[col].to_numpy(), m_cold[col].to_numpy(), atol=1e-12)
        assert np.allclose(m_plain[col].to_numpy(), m_warm[col].to_numpy(), atol=1e-12)


def test_props_v28_pre_csh_norm_anti_leakage_and_live_parity() -> None:
    """Verify pre_csh_norm has zero realized-boxscore leakage & upgrades cleanly on Out/T-90m inactives."""
    import importlib.util
    from pathlib import Path

    # 1) Verify export_upcoming.py imports math (guards live outdoor_precip log1p path)
    spec = importlib.util.spec_from_file_location(
        "export_upcoming",
        str(Path(__file__).resolve().parents[1] / "scripts" / "export_upcoming.py"),
    )
    assert spec is not None and spec.loader is not None
    exp_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp_mod)
    assert hasattr(exp_mod, "math")

    # 2) Build 4-week synthetic RB room (RB1 + RB2)
    games = pd.DataFrame([
        {
            "game_id": f"2025_0{w}_KC_BUF", "season": 2025, "week": w, "game_type": "REG",
            "gameday": f"2025-09-{1 + 7 * (w - 1):02d}", "gametime": "13:00",
            "home_team": "KC", "away_team": "BUF", "location": "Home",
            "home_score": 24.0, "away_score": 20.0,
            "roof": "outdoors", "wind": 5.0, "temp": 68.0,
            "total_line": 44.5, "spread_line": 3.0, "home_moneyline": -150.0, "away_moneyline": 130.0,
            "home_rest": 7, "away_rest": 7, "div_game": 0,
            "home_qb_id": "QB1", "away_qb_id": "QB2",
        }
        for w in range(1, 5)
    ])
    pw_rows = []
    for w in range(1, 5):
        gid = f"2025_0{w}_KC_BUF"
        pw_rows.extend([
            {
                "game_id": gid, "season": 2025, "week": w, "player_id": "RB1", "player_display_name": "RB One",
                "position": "RB", "team": "KC", "opponent_team": "BUF", "rushing_yards": 75.0, "carries": 18.0,
                "receiving_yards": 10.0, "receptions": 1.0, "targets": 2.0, "rushing_tds": 1.0, "receiving_tds": 0.0,
                "passing_yards": 0.0, "passing_tds": 0.0, "attempts": 0.0, "sacks_suffered": 0.0,
                "target_share": 0.06, "air_yards_share": 0.01, "wopr": 0.1,
            },
            {
                "game_id": gid, "season": 2025, "week": w, "player_id": "RB2", "player_display_name": "RB Two",
                "position": "RB", "team": "KC", "opponent_team": "BUF", "rushing_yards": 25.0, "carries": 6.0,
                "receiving_yards": 15.0, "receptions": 2.0, "targets": 2.0, "rushing_tds": 0.0, "receiving_tds": 0.0,
                "passing_yards": 0.0, "passing_tds": 0.0, "attempts": 0.0, "sacks_suffered": 0.0,
                "target_share": 0.06, "air_yards_share": 0.01, "wopr": 0.1,
            },
        ])
    pw_full = pd.DataFrame(pw_rows)
    # Drop RB1 from Week 4 realized boxscore WITHOUT marking RB1 Out in injuries ->
    # pre_csh_norm for RB2 MUST remain bit-identical (zero realized-boxscore leakage!).
    pw_drop = pw_full[~((pw_full["week"] == 4) & (pw_full["player_id"] == "RB1"))].copy()
    f_full, st_full = _build_causal_state_and_features(pw_full, games, return_state=True)
    f_drop = build_causal_nfl_player_features(pw_drop, games)
    v_full = float(f_full[(f_full["week"] == 4) & (f_full["player_id"] == "RB2")]["pre_csh_norm"].iloc[0])
    v_drop = float(f_drop[(f_drop["week"] == 4) & (f_drop["player_id"] == "RB2")]["pre_csh_norm"].iloc[0])
    assert abs(v_full - v_drop) < 1e-12

    # Explicitly mark RB1 Out in Week 4 injuries -> pre_csh_norm for RB2 MUST jump sharply!
    inj_out = pd.DataFrame([{"season": 2025, "week": 4, "team": "KC", "gsis_id": "RB1", "report_status": "Out", "practice_status": "Did Not Participate"}])
    f_out = build_causal_nfl_player_features(pw_drop, games, injuries=inj_out)
    v_out = float(f_out[(f_out["week"] == 4) & (f_out["player_id"] == "RB2")]["pre_csh_norm"].iloc[0])
    assert v_out > v_full + 0.15

    # Upcoming live serve parity: marking RB1 Out in out_by_swt boosts RB2's pre_csh_norm!
    up_g = pd.DataFrame([{
        "game_id": "2025_05_BUF_KC", "season": 2025, "week": 5, "gameday": "2025-09-29",
        "home_team": "KC", "away_team": "BUF", "roof": "outdoors", "wind": 5.0, "temp": 68.0,
        "home_rest": 7, "away_rest": 7, "home_qb_id": "QB1", "away_qb_id": "QB2",
    }])
    up_healthy = build_upcoming_player_features(up_g, st_full)
    st_out = dict(st_full)
    st_out["out_by_swt"] = dict(st_full["out_by_swt"])
    st_out["out_by_swt"][(2025, 5, "KC")] = {"RB1"}
    up_rb1_out = build_upcoming_player_features(up_g, st_out)
    c_h = float(up_healthy[up_healthy["player_id"] == "RB2"]["pre_csh_norm"].iloc[0])
    c_o = float(up_rb1_out[up_rb1_out["player_id"] == "RB2"]["pre_csh_norm"].iloc[0])
    assert c_o > c_h + 0.15 and {"pred_tm_pa", "opp_pa_allow", "exp_py_sh"}.issubset(up_healthy.columns)


def test_wave4_yardage_normgamma_sd_mult_and_p_zero() -> None:
    """Verify rushing_yards & receiving_yards use normal_gamma with p_zero=0.0 and 1.12x OOS SD multiplier."""
    from gridiron_py import NFLPropConfig, PROP_SPECS, PropHead, alt_line_ladder, normal_gamma_over_prob

    for prop in ("rushing_yards", "receiving_yards"):
        assert PROP_SPECS[prop]["dist"] == "normal_gamma"
        assert abs(float(PROP_SPECS[prop]["sd_mult"]) - 1.12) < 1e-12

    cfg = NFLPropConfig()
    assert abs(cfg.yardage_sd_mult - 1.12) < 1e-12

    head = PropHead(
        prop="receiving_yards",
        kind="continuous",
        dist="normal_gamma",
        feature_cols=("receiving_yards_fast",),
        coef=np.array([1.0]),
        intercept=50.0,
        feat_mu=np.array([50.0]),
        feat_sd=np.array([10.0]),
        resid_sd=25.0,
        p_zero_base=0.15,
        sd_mult=1.12,
    )
    mu = np.array([20.0, 60.0])
    n_prev = np.array([8.0, 12.0])
    sig_raw = head.predict_sigma(mu, n_prev, apply_sd_mult=False)
    sig_cal = head.predict_sigma(mu, n_prev, apply_sd_mult=True)
    np.testing.assert_allclose(sig_cal, sig_raw * 1.12, rtol=1e-12, atol=1e-12)
    # Active-line normal_gamma enforces p_zero == 0.0
    np.testing.assert_allclose(head.compute_p_zero(mu), 0.0, atol=1e-12)

    p_head = head.predict_over_prob(mu, sig_cal, 49.5)
    p_ref = normal_gamma_over_prob(mu, sig_cal, 49.5, w_norm=0.50, p_zero=0.0)
    np.testing.assert_allclose(p_head, p_ref, rtol=1e-12, atol=1e-12)

    # alt_line_ladder parity with normal_gamma(w=0.5, p_zero=0.0) for both yardage props
    for prop in ("rushing_yards", "receiving_yards"):
        lad = alt_line_ladder(prop, 62.0, 28.0 * 1.12, p_zero=0.0)
        expected_49 = round(float(normal_gamma_over_prob(62.0, 28.0 * 1.12, 49.5, w_norm=0.50, p_zero=0.0)), 4)
        assert lad["49.5+"] == expected_49


def test_wave4_qb_anytime_td_excludes_snap_and_preserves_skill_ensemble() -> None:
    """Verify dedicated QB rushing-TD head excludes snap_ewma_* so pocket QBs don't inherit bellcow-RB TD probs."""
    from gridiron_py import ANYTIME_TD_COLS, ANYTIME_TD_SKILL_COLS, NFLPropConfig, QB_ANYTIME_TD_COLS, fit_nfl_player_prop_models
    from gridiron_py.player_props import _prop_feature_matrix

    assert not any("snap" in c for c in QB_ANYTIME_TD_COLS)
    for req in ("rz_carries_ewma", "qb_scrambles_ewma", "rushing_yards_fast", "rushing_yards_slow"):
        assert req in QB_ANYTIME_TD_COLS
    assert set(QB_ANYTIME_TD_COLS).issubset(set(ANYTIME_TD_COLS))
    assert set(ANYTIME_TD_SKILL_COLS).issubset(set(ANYTIME_TD_COLS))

    # Build synthetic training table where bellcow RBs (snap~0.90) score frequently,
    # pocket QBs (snap=1.0, rz_carries=0, scrambles=0) rarely rush for TDs, and rushing QBs do.
    rng = np.random.default_rng(42)
    rows: list[dict[str, float | int | str]] = []
    # Need all columns required across PROP_SPECS filters + feature matrices
    from gridiron_py.player_props import PASS_TDS_COLS, PASS_YARDS_COLS, RECEPTIONS_COLS, REC_YARDS_COLS, RUSH_YARDS_COLS

    all_cols = sorted(
        set(ANYTIME_TD_COLS)
        | set(PASS_YARDS_COLS)
        | set(PASS_TDS_COLS)
        | set(REC_YARDS_COLS)
        | set(RECEPTIONS_COLS)
        | set(RUSH_YARDS_COLS)
        | {"outdoor_wind", "role_surge_abs"}
    )

    def _base_row(pos: str, season: int) -> dict[str, float | int | str]:
        r: dict[str, float | int | str] = {c: 0.0 for c in all_cols}
        r.update({
            "season": season,
            "week": 5,
            "position": pos,
            "n_prev_games": 10,
            "is_starting_qb": 1.0 if pos == "QB" else 0.0,
            "att_ewma_fast": 32.0 if pos == "QB" else 0.0,
            "carry_ewma_fast": 16.0 if pos == "RB" else 2.0,
            "tshare_ewma_fast": 0.22 if pos in ("WR", "TE") else 0.08,
            "pos_is_qb": 1.0 if pos == "QB" else 0.0,
            "pos_is_rb": 1.0 if pos == "RB" else 0.0,
            "pos_is_wr": 1.0 if pos == "WR" else 0.0,
            "pos_is_te": 1.0 if pos == "TE" else 0.0,
            "script_total": 45.0,
            "opp_td_allow": 1.0,
            "passing_yards": 250.0 if pos == "QB" else 0.0,
            "passing_tds": 2.0 if pos == "QB" else 0.0,
            "rushing_yards": 65.0 if pos == "RB" else 15.0,
            "receiving_yards": 55.0 if pos in ("WR", "TE") else 15.0,
            "receptions": 4.0 if pos in ("WR", "TE") else 1.0,
            "anytime_td": 0.0,
        })
        return r

    for i in range(180):
        sea = 2023 if i < 90 else 2024
        # Bellcow RB (high snap -> high TD) vs backup RB (low snap -> low TD)
        rb_bell = _base_row("RB", sea)
        rb_bell["snap_ewma_fast"] = 0.88
        rb_bell["snap_ewma_slow"] = 0.85
        rb_bell["rz_carries_ewma"] = 2.8
        rb_bell["anytime_td_fast"] = 0.55
        rb_bell["anytime_td_slow"] = 0.50
        rb_bell["anytime_td"] = float(rng.random() < 0.60)
        rows.append(rb_bell)

        rb_bak = _base_row("RB", sea)
        rb_bak["snap_ewma_fast"] = 0.25
        rb_bak["snap_ewma_slow"] = 0.25
        rb_bak["rz_carries_ewma"] = 0.3
        rb_bak["anytime_td_fast"] = 0.08
        rb_bak["anytime_td_slow"] = 0.08
        rb_bak["anytime_td"] = float(rng.random() < 0.10)
        rows.append(rb_bak)

        # WR
        wr = _base_row("WR", sea)
        wr["snap_ewma_fast"] = 0.85
        wr["snap_ewma_slow"] = 0.85
        wr["anytime_td"] = float(rng.random() < 0.30)
        rows.append(wr)

        # Pocket QB: snap=1.0, ZERO red-zone carries / scrambles / rushing yards -> ~2% rushing TD!
        pqb = _base_row("QB", sea)
        pqb["snap_ewma_fast"] = 1.0
        pqb["snap_ewma_slow"] = 1.0
        pqb["snap_last2"] = 1.0
        pqb["rz_carries_ewma"] = 0.0
        pqb["qb_scrambles_ewma"] = 0.1
        pqb["rushing_yards_fast"] = 2.0
        pqb["rushing_yards_slow"] = 2.0
        pqb["car_last2"] = 0.5
        pqb["car_last3"] = 0.5
        pqb["anytime_td_fast"] = 0.02
        pqb["anytime_td_slow"] = 0.02
        pqb["anytime_td"] = float(rng.random() < 0.02)
        rows.append(pqb)

        # Rushing QB: snap=1.0, high red-zone carries / scrambles / rushing yards -> ~48% rushing TD!
        rqb = _base_row("QB", sea)
        rqb["snap_ewma_fast"] = 1.0
        rqb["snap_ewma_slow"] = 1.0
        rqb["snap_last2"] = 1.0
        rqb["rz_carries_ewma"] = 2.4
        rqb["qb_scrambles_ewma"] = 4.5
        rqb["rushing_yards_fast"] = 58.0
        rqb["rushing_yards_slow"] = 52.0
        rqb["car_last2"] = 9.0
        rqb["car_last3"] = 8.5
        rqb["anytime_td_fast"] = 0.45
        rqb["anytime_td_slow"] = 0.42
        rqb["anytime_td"] = float(rng.random() < 0.48)
        rows.append(rqb)

    df_syn = pd.DataFrame(rows)
    models = fit_nfl_player_prop_models(
        df_syn,
        train_min_season=2023,
        train_max_season=2024,
        config=NFLPropConfig(model_family="linear", use_oof_nnls=False),
    )
    td_head = models.heads["anytime_td"]
    assert td_head.qb_td_coef is not None and len(td_head.qb_td_idx) == len(QB_ANYTIME_TD_COLS)

    # Probe pocket QB (snap=1.0 vs snap=0.10), rushing QB, and bellcow RB
    probe_pqb_hi = _base_row("QB", 2025)
    probe_pqb_hi.update({"snap_ewma_fast": 1.0, "snap_ewma_slow": 1.0, "snap_last2": 1.0, "rz_carries_ewma": 0.0, "qb_scrambles_ewma": 0.0, "rushing_yards_fast": 1.0, "rushing_yards_slow": 1.0, "anytime_td_fast": 0.02, "anytime_td_slow": 0.02})
    probe_pqb_lo = dict(probe_pqb_hi)
    probe_pqb_lo.update({"snap_ewma_fast": 0.10, "snap_ewma_slow": 0.10, "snap_last2": 0.10})
    probe_rqb = dict(probe_pqb_hi)
    probe_rqb.update({"rz_carries_ewma": 2.4, "qb_scrambles_ewma": 4.5, "rushing_yards_fast": 58.0, "rushing_yards_slow": 52.0, "car_last2": 9.0, "car_last3": 8.5, "anytime_td_fast": 0.45, "anytime_td_slow": 0.42})
    probe_rb_hi = _base_row("RB", 2025)
    probe_rb_hi.update({"snap_ewma_fast": 0.90, "snap_ewma_slow": 0.90, "rz_carries_ewma": 2.8, "anytime_td_fast": 0.55, "anytime_td_slow": 0.50})
    probe_rb_lo = dict(probe_rb_hi)
    probe_rb_lo.update({"snap_ewma_fast": 0.20, "snap_ewma_slow": 0.20})

    probe_df = pd.DataFrame([probe_pqb_hi, probe_pqb_lo, probe_rqb, probe_rb_hi, probe_rb_lo])
    preds = td_head.predict(_prop_feature_matrix(probe_df, "anytime_td"))
    p_pqb_hi, p_pqb_lo, p_rqb, p_rb_hi, p_rb_lo = [float(x) for x in preds]

    # Exact snap invariance on QBs (0.000e+00) while RBs still respond to snap_ewma_*!
    assert abs(p_pqb_hi - p_pqb_lo) < 1e-12
    assert p_rb_hi > p_rb_lo + 0.02
    # Pocket QB stays low (< 0.12) and far below rushing QB and bellcow RB!
    assert p_pqb_hi < 0.12
    assert p_rqb > p_pqb_hi + 0.20
    assert p_rb_hi > p_pqb_hi + 0.25


def test_wave4_match_v10_recency_offset_wx_l2_and_line_sd_symmetry() -> None:
    """Verify match_model v10 recency decay, causal lg_tot_90d offset, weather L2, and exact < 1e-12 symmetry."""
    from gridiron_py import NFLMatchConfig, TOTAL_WEATHER_FEATS, WeightedHuberTotalModel, build_nfl_match_features, fit_nfl_match_model

    rng = np.random.default_rng(17)
    teams = ["KC", "BUF", "BAL", "SF", "DET", "PHI"]
    rows = []
    # Two-season dataset with scoring shift (2023 low-scoring ~38, 2024 high-scoring ~50) + strong wind effect!
    idx_g = 0
    for sea, base_pts in ((2022, 38.0), (2023, 42.0), (2024, 50.0)):
        for wk in range(1, 15):
            for k in range(3):
                ht = teams[(idx_g + k) % len(teams)]
                at = teams[(idx_g + k + 1) % len(teams)]
                wind = 22.0 if (wk % 3 == 0 and k == 0) else 4.0
                tot_true = base_pts - 0.35 * wind + rng.normal(0.0, 5.0)
                mgn_true = 2.0 + rng.normal(0.0, 9.0)
                hs = max(0.0, round(0.5 * (tot_true + mgn_true)))
                as_ = max(0.0, round(0.5 * (tot_true - mgn_true)))
                rows.append({
                    "game_id": f"{sea}_{wk:02d}_{at}_{ht}_{k}",
                    "season": sea,
                    "week": wk,
                    "game_type": "REG",
                    "gameday": (pd.Timestamp(f"{sea}-09-07") + pd.Timedelta(days=(wk - 1) * 7)).strftime("%Y-%m-%d"),
                    "gametime": "13:00",
                    "home_team": ht,
                    "away_team": at,
                    "location": "Home",
                    "home_score": hs,
                    "away_score": as_,
                    "roof": "outdoors",
                    "wind": wind,
                    "temp": 55.0,
                    "total_line": 44.5,
                    "spread_line": 2.5,
                    "home_moneyline": -135.0,
                    "away_moneyline": 115.0,
                    "home_rest": 7,
                    "away_rest": 7,
                    "div_game": 0,
                    "home_qb_id": f"QB_{ht}",
                    "away_qb_id": f"QB_{at}",
                })
                idx_g += 1

    gdf = pd.DataFrame(rows)
    mdf = build_nfl_match_features(gdf, min_season=2022)
    assert "lg_tot_90d" in mdf.columns

    # 1. Strict causality of lg_tot_90d: mutating the final week's scores must NOT change final week's lg_tot_90d!
    g_mut = gdf.copy()
    last_mask = (g_mut["season"] == 2024) & (g_mut["week"] == 14)
    g_mut.loc[last_mask, "home_score"] = 99.0
    mdf_mut = build_nfl_match_features(g_mut, min_season=2022)
    np.testing.assert_allclose(mdf["lg_tot_90d"].to_numpy(float), mdf_mut["lg_tot_90d"].to_numpy(float), rtol=0, atol=1e-12)
    # 2024 late-season lg_tot_90d must exceed 2022 late-season lg_tot_90d!
    assert float(mdf[(mdf["season"] == 2024) & (mdf["week"] == 14)]["lg_tot_90d"].mean()) > float(
        mdf[(mdf["season"] == 2022) & (mdf["week"] == 14)]["lg_tot_90d"].mean()
    ) + 2.0

    # 2. Fit v10 model and check weather L2 (l2_wx=20 preserves stronger wind penalty than uniform l2_wx=180!)
    cfg_v10 = NFLMatchConfig()
    assert cfg_v10.tot_season_hl == 2.0 and cfg_v10.tot_l2_wx == 20.0
    assert cfg_v10.tot_line_sd_mult == 2.0 and cfg_v10.ats_line_sd_mult == 2.2
    assert "outdoor_wind" in TOTAL_WEATHER_FEATS

    mdl_v10 = fit_nfl_match_model(mdf, train_min_season=2022, train_max_season=2024, config=cfg_v10)
    assert isinstance(mdl_v10.tot_huber, WeightedHuberTotalModel)
    mdl_heavy_wx = fit_nfl_match_model(
        mdf, train_min_season=2022, train_max_season=2024, config=NFLMatchConfig(tot_l2_wx=180.0)
    )
    w_idx = TOTAL_FEATS.index("outdoor_wind")
    wex_idx = TOTAL_FEATS.index("wind_excess")
    wind_v10 = float(mdl_v10.tot_huber.coef_[w_idx] + mdl_v10.tot_huber.coef_[wex_idx])
    wind_heavy = float(mdl_heavy_wx.tot_huber.coef_[w_idx] + mdl_heavy_wx.tot_huber.coef_[wex_idx])
    assert wind_v10 < 0.0 and abs(wind_v10) > abs(wind_heavy)

    # 3. OOS line-calibration SD (2.0x Totals / 2.2x ATS) damps extreme probs vs 1.0x AND preserves exact < 1e-12 symmetry!
    r_ab = mdf.iloc[-4:].copy()
    r_ab["is_home_adv"] = 0.0
    r_ba = r_ab.copy()
    for c in MARGIN_FEATS:
        r_ba[c] = -r_ab[c]

    p_cov_ab = mdl_v10.predict_cover_prob(r_ab, spread_line=3.5)
    p_cov_ba = mdl_v10.predict_cover_prob(r_ba, spread_line=-3.5)
    assert float(np.max(np.abs((p_cov_ab + p_cov_ba) - 1.0))) < 1e-12

    p_ov_ab = mdl_v10.predict_over_prob(r_ab, total_line=44.5)
    p_ov_ba = mdl_v10.predict_over_prob(r_ba, total_line=44.5)
    assert float(np.max(np.abs(p_ov_ab - p_ov_ba))) < 1e-12

    # 2.0x / 2.2x SD pulls line probabilities strictly closer to 0.5 than 1.0x SD when pred != line!
    p_cov_raw = mdl_v10.predict_cover_prob(r_ab, spread_line=12.5, sd_mult=1.0)
    p_cov_cal = mdl_v10.predict_cover_prob(r_ab, spread_line=12.5)
    assert np.all(np.abs(p_cov_cal - 0.5) < np.abs(p_cov_raw - 0.5))

    p_ov_raw = mdl_v10.predict_over_prob(r_ab, total_line=32.5, sd_mult=1.0)
    p_ov_cal = mdl_v10.predict_over_prob(r_ab, total_line=32.5)
    assert np.all(np.abs(p_ov_cal - 0.5) < np.abs(p_ov_raw - 0.5))


def test_wpa_victory_formation_kneel_lock_physics() -> None:
    """Verify wpa.py victory-formation kneel lock handles exact clock-burn & own-1-yd-line safety boundary."""
    from types import SimpleNamespace
    from gridiron_py.wpa import DualTrackWPModel, _compute_kneel_clock_arrays

    df = pd.DataFrame([
        # 0: 1st down, up +3, 100s left, def 0 TOs, midfield -> 3 kneels burn 114s >= 100s -> LOCKED!
        {"qtr": 4, "score_differential": 3.0, "down": 1, "yardline_100": 50.0, "game_seconds_remaining": 100.0, "defteam_timeouts_remaining": 0},
        # 1: 1st down, up +4, 49s left, def 1 TO, OWN 1-yd line (yardline_100=99, 2022_10_MIN_BUF) -> NOT locked (safety risk)!
        {"qtr": 4, "score_differential": 4.0, "down": 1, "yardline_100": 99.0, "game_seconds_remaining": 49.0, "defteam_timeouts_remaining": 1},
        # 2: 2nd down, up +1, 60s left, def 1 TO, own 30 -> 2 kneels - 1 TO = 38s < 60s -> NOT locked!
        {"qtr": 4, "score_differential": 1.0, "down": 2, "yardline_100": 70.0, "game_seconds_remaining": 60.0, "defteam_timeouts_remaining": 1},
        # 3: 3rd down, up +1, 35s left, def 0 TOs, own 25 -> 1 kneel = 38s >= 35s -> LOCKED!
        {"qtr": 4, "score_differential": 1.0, "down": 3, "yardline_100": 75.0, "game_seconds_remaining": 35.0, "defteam_timeouts_remaining": 0},
        # 4: 4th down, up +1, 20s left, def 0 TOs -> 4th down cannot kneel out -> NOT locked!
        {"qtr": 4, "score_differential": 1.0, "down": 4, "yardline_100": 50.0, "game_seconds_remaining": 20.0, "defteam_timeouts_remaining": 0},
        # 5: Trailing -1, 1st down, 30s left -> NOT locked!
        {"qtr": 4, "score_differential": -1.0, "down": 1, "yardline_100": 50.0, "game_seconds_remaining": 30.0, "defteam_timeouts_remaining": 0},
    ])
    klock, kmargin = _compute_kneel_clock_arrays(df)
    assert list(klock) == [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert kmargin[0] > 0.0 and kmargin[3] > 0.0 and kmargin[2] < 0.0

    # Dummy neutral classifier returning 0.85 everywhere -> predict_wp_neutral MUST floor locked rows to 0.999!
    for c, v in [
        ("half_seconds_remaining", 60.0), ("epv_geo", 0.5), ("exp_score_diff", 2.0),
        ("exp_score_diff_time_ratio", 5.0), ("receive_2h_ko", 0.0), ("ydstogo", 10.0),
        ("posteam_timeouts_remaining", 1.0),
    ]:
        df[c] = v
    dummy = SimpleNamespace(predict_proba=lambda X: np.column_stack([np.full(len(X), 0.15), np.full(len(X), 0.85)]))
    mdl = DualTrackWPModel(neutral_model=dummy, full_residual_model=None)
    wp = mdl.predict_wp_neutral(df)
    assert abs(wp[0] - 0.999) < 1e-9 and abs(wp[3] - 0.999) < 1e-9
    assert abs(wp[1] - 0.85) < 1e-9 and abs(wp[2] - 0.85) < 1e-9 and abs(wp[4] - 0.85) < 1e-9


def test_nfl_futures_shadow_ledger_decomposition_and_grading() -> None:
    """Verify Sportsbet NFL Futures shadow ledger canonicalization, edge decomposition, CLV & grading."""
    import importlib.util
    import pathlib

    script_path = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "log_nfl_futures_shadow.py"
    spec = importlib.util.spec_from_file_location("log_nfl_futures_shadow", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1) Canonicalization accepts main futures and rejects novelties / awards / win totals
    assert mod.canonicalize_sb_futures_market("NFC North Winner 2026-27") == "NFC_NORTH_WINNER"
    assert mod.canonicalize_sb_futures_market("AFC Championship Winner 2026-27") == "AFC_CONF_WINNER"
    assert mod.canonicalize_sb_futures_market("Super Bowl LXI Winner") == "SUPER_BOWL_WINNER"
    assert mod.canonicalize_sb_futures_market("Chicago Bears - Regular Season Wins 2026-27") is None
    assert mod.canonicalize_sb_futures_market("Super Bowl LXI MVP") is None
    assert mod.canonicalize_sb_futures_market("Jay-Z First Song Performed") is None

    # 2) Power devig sums to 1.0 and compresses longshot more than favorite
    p_dv = mod.power_devig_probs(np.array([1.30, 3.00]))
    assert abs(float(p_dv.sum()) - 1.0) < 1e-9
    assert p_dv[1] < (1.0 / 3.00) / (1.0 / 1.30 + 1.0 / 3.00)

    # 3) Match Betting extraction + edge decomposition + 2-snapshot CLV + settlement grading
    sb_s1 = pd.DataFrame([
        {
            "fetched_utc": "2027-01-02T03:22:00Z", "competition": "NFL",
            "event_name": "Detroit Lions At Chicago Bears", "market_name": "Match Betting",
            "selection_name": "Chicago Bears", "win_price": 1.37, "sel_status": "A",
        },
        {
            "fetched_utc": "2027-01-02T03:22:00Z", "competition": "NFL",
            "event_name": "Detroit Lions At Chicago Bears", "market_name": "Match Betting",
            "selection_name": "Detroit Lions", "win_price": 3.13, "sel_status": "A",
        },
        {
            "fetched_utc": "2027-01-02T03:22:00Z", "competition": "NFL Futures",
            "event_name": "NFL Futures 2026-27", "market_name": "NFC North Winner 2026-27",
            "selection_name": "Chicago Bears", "win_price": 1.30, "sel_status": "A",
        },
        {
            "fetched_utc": "2027-01-02T03:22:00Z", "competition": "NFL Futures",
            "event_name": "NFL Futures 2026-27", "market_name": "NFC North Winner 2026-27",
            "selection_name": "Detroit Lions", "win_price": 3.00, "sel_status": "A",
        },
    ])
    mprobs = mod.extract_sb_match_home_probs(sb_s1)
    assert ("DET", "CHI") in mprobs and 0.65 < mprobs[("DET", "CHI")] < 0.74

    pure_fut = pd.DataFrame([
        {"team": "CHI", "win_div_pct": 58.0, "win_conf_pct": 13.0, "win_sb_pct": 5.5},
        {"team": "DET", "win_div_pct": 42.0, "win_conf_pct": 16.0, "win_sb_pct": 7.5},
    ])
    mkt_fut = pd.DataFrame([
        {"team": "CHI", "win_div_pct": 71.5, "win_conf_pct": 14.0, "win_sb_pct": 6.0},
        {"team": "DET", "win_div_pct": 28.5, "win_conf_pct": 14.5, "win_sb_pct": 6.5},
    ])
    r1 = mod.build_snapshot_rows(
        sb_s1, pure_fut, mkt_fut, season=2026, stage="pre_wk17",
        n_reg_completed=241, n_reg_remaining=31, n_po_completed=0, n_mkt_overridden=15, sb_file="sb1.parquet",
    )
    assert len(r1) == 2
    det_r1 = r1[r1["team"] == "DET"].iloc[0]
    # Exact decomposition: edge_devig_pp == pure_futures_edge_pp + game_line_view_pp (within rounding)
    assert abs(det_r1["edge_devig_pp"] - (det_r1["pure_futures_edge_pp"] + det_r1["game_line_view_pp"])) <= 0.05
    assert det_r1["ev_raw_pct"] > 20.0 and 0.0 < det_r1["kelly_quarter_stake"] <= 0.02

    # Second snapshot where DET shortens from 3.00 -> 2.40 (positive CLV!)
    sb_s2 = sb_s1.copy()
    sb_s2["fetched_utc"] = "2027-01-03T03:00:00Z"
    sb_s2.loc[sb_s2["selection_name"] == "Detroit Lions", "win_price"] = 2.40
    sb_s2.loc[(sb_s2["selection_name"] == "Chicago Bears") & (sb_s2["competition"] == "NFL Futures"), "win_price"] = 1.55
    r2 = mod.build_snapshot_rows(
        sb_s2, pure_fut, mkt_fut, season=2026, stage="pre_wk17",
        n_reg_completed=241, n_reg_remaining=31, n_po_completed=0, n_mkt_overridden=15, sb_file="sb2.parquet",
    )
    graded, summary = mod.grade_ledger(
        pd.concat([r1, r2], ignore_index=True),
        settled_winners={(2026, "NFC_NORTH_WINNER"): "DET"},
    )
    assert summary["n_snapshots"] == 2
    assert summary["clv"]["mean_ev_clv_pp"] > 5.0
    assert summary["settled_first_seen"]["n_markets_settled"] == 1
    assert summary["settled_first_seen"]["n_ev_bets"] == 1
    assert abs(summary["settled_first_seen"]["flat_pnl_u"] - 2.0) < 1e-6  # won at 3.00 -> +2.0u
    assert summary["settled_first_seen"]["model_brier"] < summary["settled_first_seen"]["sb_devig_brier"]


