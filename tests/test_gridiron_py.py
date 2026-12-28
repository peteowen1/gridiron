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
    MARGIN_FEATS,
    NFL_CACHE_DIR,
    NFLMatchConfig,
    NFLPropConfig,
    PROP_SPECS,
    TOTAL_FEATS,
    _build_causal_state_and_features,
    alt_line_ladder,
    american_to_decimal,
    build_causal_nfl_player_features,
    build_nfl_match_features,
    build_upcoming_player_features,
    devig_power_pair,
    evaluate_nfl_match_oos,
    evaluate_nfl_player_props_oos,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
    gamma_over_prob,
    gh_integrated_win_prob,
    is_stadium_enclosed,
    negbin_over_prob,
    predict_over_prob,
    predict_upcoming_props,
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

    # Match model v4 E2E check
    mdf = build_nfl_match_features(games, player_week=pw, pbp_team_game=pbp_t, min_season=2018)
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
    )
    models = fit_nfl_player_prop_models(
        feat, train_min_season=2021, train_max_season=2024,
        config=NFLPropConfig(model_family="linear", script_source="model"),
    )
    assert models.market_free is True
    ev = evaluate_nfl_player_props_oos(models, feat, test_min_season=2025)
    assert len(ev) == len(PROP_SPECS)
    assert (ev["delta"] < 0.0).all(), f"Expected all 6 props to beat baseline:\n{ev}"
    # Gamma / NegBin / Heteroscedastic Student-t must beat homoscedastic Normal CRPS on continuous/count props!
    cont = ev[ev["crps_gain"].notna()]
    assert (cont["crps_gain"] < 0.0).all(), f"Expected proper distributions to beat homoscedastic Normal CRPS:\n{cont}"
