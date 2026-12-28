"""Unit tests for gridiron_py (strict causality, weather physics, teammate-out redistribution, E2E)."""
from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd
import pytest

from gridiron_py import (
    NFL_CACHE_DIR,
    build_causal_nfl_player_features,
    build_nfl_match_features,
    evaluate_nfl_match_oos,
    evaluate_nfl_player_props_oos,
    fit_nfl_match_model,
    fit_nfl_player_prop_models,
    predict_over_prob,
)


def _synthetic_nfl():
    games = pd.DataFrame([
        {"game_id": f"2024_0{w}_KC_BUF", "season": 2024, "week": w, "gameday": f"2024-09-{1+7*(w-1):02d}",
         "home_team": "KC", "away_team": "BUF", "home_score": 27, "away_score": 21,
         "roof": "outdoors", "wind": 18.0 if w == 3 else 4.0, "temp": 35.0 if w == 3 else 70.0,
         "total_line": 48.5, "spread_line": 3.5, "home_rest": 7, "away_rest": 7, "div_game": 0,
         "home_qb_id": "QB1", "away_qb_id": "QB2"}
        for w in range(1, 5)
    ])
    pw = []
    for w in range(1, 5):
        gid = f"2024_0{w}_KC_BUF"
        pw.extend([
            {"game_id": gid, "season": 2024, "week": w, "player_id": "QB1", "player_display_name": "QB One",
             "position": "QB", "team": "KC", "opponent_team": "BUF", "passing_yards": 280.0, "rushing_yards": 20.0,
             "receiving_yards": 0.0, "receptions": 0.0, "targets": 0.0, "carries": 4.0, "attempts": 34.0,
             "rushing_tds": 0.0, "receiving_tds": 0.0, "target_share": 0.0, "wopr": 0.0, "passing_epa": 8.0},
            {"game_id": gid, "season": 2024, "week": w, "player_id": "WR1", "player_display_name": "WR One",
             "position": "WR", "team": "KC", "opponent_team": "BUF", "passing_yards": 0.0, "rushing_yards": 0.0,
             "receiving_yards": 95.0, "receptions": 7.0, "targets": 10.0, "carries": 0.0, "attempts": 0.0,
             "rushing_tds": 0.0, "receiving_tds": 1.0, "target_share": 0.30, "wopr": 0.65, "passing_epa": 0.0},
            {"game_id": gid, "season": 2024, "week": w, "player_id": "WR2", "player_display_name": "WR Two",
             "position": "WR", "team": "KC", "opponent_team": "BUF", "passing_yards": 0.0, "rushing_yards": 0.0,
             "receiving_yards": 45.0, "receptions": 4.0, "targets": 6.0, "carries": 0.0, "attempts": 0.0,
             "rushing_tds": 0.0, "receiving_tds": 0.0, "target_share": 0.18, "wopr": 0.38, "passing_epa": 0.0},
        ])
    inj = pd.DataFrame([
        {"season": 2024, "week": 4, "team": "KC", "gsis_id": "WR1", "report_status": "Out"}
    ])
    return pd.DataFrame(pw), games, inj


def test_strict_causality_and_teammate_out_redistribution() -> None:
    pw, games, inj = _synthetic_nfl()
    f1 = build_causal_nfl_player_features(pw, games, injuries=inj)

    # Mutate Week 4 outcomes heavily -> Week 1..3 & Week 4 pre-game features MUST be bit-for-bit identical!
    pw_mut = pw.copy()
    pw_mut.loc[pw_mut["week"] == 4, "receiving_yards"] = 999.0
    f2 = build_causal_nfl_player_features(pw_mut, games, injuries=inj)
    w4_1 = f1[(f1["week"] == 4) & (f1["player_id"] == "WR2")].iloc[0]
    w4_2 = f2[(f2["week"] == 4) & (f2["player_id"] == "WR2")].iloc[0]
    assert w4_1["receiving_yards_fast"] == w4_2["receiving_yards_fast"]
    # WR1 is Out in Week 4 -> WR2 must see missing_team_tshare > 0!
    assert w4_1["missing_team_tshare"] > 0.10
    assert f1[(f1["week"] == 3) & (f1["player_id"] == "WR2")].iloc[0]["missing_team_tshare"] == 0.0


def test_over_prob_monotonicity() -> None:
    assert predict_over_prob(70.0, 25.0, 55.5) > predict_over_prob(70.0, 25.0, 70.5) > predict_over_prob(70.0, 25.0, 85.5)


def test_real_nflverse_e2e_oos() -> None:
    pw_p = NFL_CACHE_DIR / "nfl_player_week_all.parquet"
    g_p = NFL_CACHE_DIR / "games.parquet"
    if not (pw_p.exists() and g_p.exists()):
        pytest.skip("local nflverse cache absent")
    pw = pd.read_parquet(pw_p)
    games = pd.read_parquet(g_p)
    snaps = pd.read_parquet(NFL_CACHE_DIR / "nfl_snap_counts_all.parquet") if (NFL_CACHE_DIR / "nfl_snap_counts_all.parquet").exists() else None
    injs = pd.read_parquet(NFL_CACHE_DIR / "nfl_injuries_all.parquet") if (NFL_CACHE_DIR / "nfl_injuries_all.parquet").exists() else None

    feat = build_causal_nfl_player_features(pw, games, snap_counts=snaps, injuries=injs)
    models = fit_nfl_player_prop_models(feat, train_max_season=2024)
    ev = evaluate_nfl_player_props_oos(models, feat, test_min_season=2025)
    assert len(ev) == 5
    # Every single player prop model must beat simple rolling baseline OOS on 2025-26!
    assert (ev["delta"] < 0.0).all(), f"Expected all 5 props to beat baseline:\n{ev}"

    mdf = build_nfl_match_features(games, player_week=pw)
    mm = fit_nfl_match_model(mdf, train_max_season=2024)
    mev = evaluate_nfl_match_oos(mm, mdf, test_min_season=2025)
    assert mev["n_games"] >= 200
    assert mev["wind_coef_pts"] < 0.0
