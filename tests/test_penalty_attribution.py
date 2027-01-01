"""Comprehensive tests for the 3 strictly-OOS-validated NFL Player-Rating Penalty Attribution upgrades.

Covers:
  1. WR DPI Drawn `desc` regex parsing (`no_play` DPIs resolved, edge-case names like `A.St. Brown` /
     `Mi.Wilson` / `intended for`, WR credit positive, DB penalty negative, graceful fallback when
     `desc` or `no_play` rows are absent, zero double-counting of live `pass` plays).
  2. CB/DB DPI + Defensive Holding + Illegal Contact integration into `cb_coverage` & `xrapm` credit
     (high-DPI CB rating drops below disciplined peer with identical scrimmage coverage).
  3. OL False Start + Offensive Holding integration into `ol_combined` (high-penalty OL rating drops).
  4. QB passing skill (`evaluate_and_rate_passing`) & `xrapm` credit strip live `Roughing the Passer`
     (`play_type == "pass"`) EPA inflation completely.
  5. Strict zero-leakage / causal pre-game Empirical Bayes checks (`train_max_season` & `as_of_date`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from gridiron_py import (
    WR_DPI_SHARE,
    build_ol_combined_ratings,
    compute_player_epv_wpa_credit,
    evaluate_and_rate_coverage,
    evaluate_and_rate_passing,
    extract_dpi_drawn_plays,
    rate_db_coverage_penalties,
    rate_ol_penalties,
    rate_wr_dpi_drawn,
)
from gridiron_py.skill_models import _enrich_env_columns


def _make_dpi_pbp() -> pd.DataFrame:
    """Synthetic PBP with normal passes + `no_play` DPIs (standard, two-letter initial, St. Brown, INT-negated)."""
    rows = [
        # Observed passes to seed static (season, posteam, short_name) -> gsis_id lookup
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 10.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "pass", "pass_attempt": 1.0,
            "complete_pass": 1.0, "sack": 0.0, "interception": 0.0, "air_yards": 12.0, "yards_gained": 18.0,
            "passer_player_id": "QB_BUF", "passer_player_name": "J.Allen",
            "receiver_player_id": "WR_ALPHA", "receiver_player_name": "K.Coleman",
            "penalty": 0.0, "penalty_type": None, "penalty_player_id": None, "penalty_yards": 0.0,
            "epa": 1.2, "wpa": 0.04, "delta_epv_geo": 1.2, "wpa_neutral": 0.04,
            "desc": "(10:00) 17-J.Allen pass short right to 0-K.Coleman for 18 yards.",
        },
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 20.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "pass", "pass_attempt": 1.0,
            "complete_pass": 1.0, "sack": 0.0, "interception": 0.0, "air_yards": 10.0, "yards_gained": 14.0,
            "passer_player_id": "QB_BUF", "passer_player_name": "J.Allen",
            "receiver_player_id": "WR_STBROWN", "receiver_player_name": "A.St. Brown",
            "penalty": 0.0, "penalty_type": None, "penalty_player_id": None, "penalty_yards": 0.0,
            "epa": 0.8, "wpa": 0.03, "delta_epv_geo": 0.8, "wpa_neutral": 0.03,
            "desc": "(9:00) 17-J.Allen pass short middle to 14-A.St. Brown for 14 yards.",
        },
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 30.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "pass", "pass_attempt": 1.0,
            "complete_pass": 1.0, "sack": 0.0, "interception": 0.0, "air_yards": 15.0, "yards_gained": 20.0,
            "passer_player_id": "QB_BUF", "passer_player_name": "J.Allen",
            "receiver_player_id": "WR_MI", "receiver_player_name": "Mi.Wilson",
            "penalty": 0.0, "penalty_type": None, "penalty_player_id": None, "penalty_yards": 0.0,
            "epa": 1.0, "wpa": 0.03, "delta_epv_geo": 1.0, "wpa_neutral": 0.03,
            "desc": "(8:00) 17-J.Allen pass deep left to 14-Mi.Wilson for 20 yards.",
        },
        # 1) Standard no_play DPI drawn by K.Coleman against CB_FLAGGY
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 40.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "no_play", "pass_attempt": 0.0,
            "complete_pass": 0.0, "sack": 0.0, "interception": 0.0, "air_yards": np.nan, "yards_gained": 0.0,
            "passer_player_id": None, "passer_player_name": None,
            "receiver_player_id": None, "receiver_player_name": None,
            "penalty": 1.0, "penalty_type": "Defensive Pass Interference",
            "penalty_player_id": "CB_FLAGGY", "penalty_yards": 28.0,
            "epa": 2.4, "wpa": 0.09, "delta_epv_geo": 2.4, "wpa_neutral": 0.09,
            "desc": "(5:07) (Shotgun) 17-J.Allen pass incomplete deep right to 0-K.Coleman. PENALTY on NYJ-2-C.Flaggy, Defensive Pass Interference, 28 yards - No Play.",
        },
        # 2) Multi-word surname ("A.St. Brown") no_play DPI
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 50.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "no_play", "pass_attempt": 0.0,
            "complete_pass": 0.0, "sack": 0.0, "interception": 0.0, "air_yards": np.nan, "yards_gained": 0.0,
            "passer_player_id": None, "passer_player_name": None,
            "receiver_player_id": None, "receiver_player_name": None,
            "penalty": 1.0, "penalty_type": "Defensive Pass Interference",
            "penalty_player_id": "CB_FLAGGY", "penalty_yards": 14.0,
            "epa": 1.5, "wpa": 0.05, "delta_epv_geo": 1.5, "wpa_neutral": 0.05,
            "desc": "(4:10) (Shotgun) 17-J.Allen pass incomplete short middle to 14-A.St. Brown. PENALTY on NYJ-2-C.Flaggy, Defensive Pass Interference, 14 yards - No Play.",
        },
        # 3) Two-letter first initial ("Mi.Wilson") + "intended for" INTERCEPTED-negated no_play DPI
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 60.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "no_play", "pass_attempt": 0.0,
            "complete_pass": 0.0, "sack": 0.0, "interception": 0.0, "air_yards": np.nan, "yards_gained": 0.0,
            "passer_player_id": None, "passer_player_name": None,
            "receiver_player_id": None, "receiver_player_name": None,
            "penalty": 1.0, "penalty_type": "Defensive Pass Interference",
            "penalty_player_id": "CB_FLAGGY", "penalty_yards": 20.0,
            "epa": 1.8, "wpa": 0.06, "delta_epv_geo": 1.8, "wpa_neutral": 0.06,
            "desc": "(3:00) (Shotgun) 17-J.Allen pass deep left intended for 14-Mi.Wilson INTERCEPTED by 2-C.Flaggy. PENALTY on NYJ-2-C.Flaggy, Defensive Pass Interference, 20 yards - No Play.",
        },
        # 4) Defensive Holding no_play committed by CB_FLAGGY
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 70.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "no_play", "pass_attempt": 0.0,
            "complete_pass": 0.0, "sack": 0.0, "interception": 0.0, "air_yards": np.nan, "yards_gained": 0.0,
            "passer_player_id": None, "passer_player_name": None,
            "receiver_player_id": None, "receiver_player_name": None,
            "penalty": 1.0, "penalty_type": "Defensive Holding",
            "penalty_player_id": "CB_FLAGGY", "penalty_yards": 5.0,
            "epa": 1.1, "wpa": 0.04, "delta_epv_geo": 1.1, "wpa_neutral": 0.04,
            "desc": "(2:00) PENALTY on NYJ-2-C.Flaggy, Defensive Holding, 5 yards - No Play.",
        },
        # 5) Live-play Roughing the Passer (play_type == "pass") inflating QB EPA
        {
            "game_id": "2024_01_NYJ_BUF", "play_id": 80.0, "season": 2024, "week": 1,
            "game_date": "2024-09-08", "home_team": "BUF", "away_team": "NYJ",
            "posteam": "BUF", "defteam": "NYJ", "play_type": "pass", "pass_attempt": 1.0,
            "complete_pass": 1.0, "sack": 0.0, "interception": 0.0, "air_yards": 8.0, "yards_gained": 10.0,
            "passer_player_id": "QB_BUF", "passer_player_name": "J.Allen",
            "receiver_player_id": "WR_ALPHA", "receiver_player_name": "K.Coleman",
            "penalty": 1.0, "penalty_type": "Roughing the Passer",
            "penalty_player_id": "DL_ROUGH", "penalty_yards": 15.0,
            "epa": 3.2, "wpa": 0.12, "delta_epv_geo": 3.2, "wpa_neutral": 0.12,
            "desc": "(1:00) 17-J.Allen pass short right to 0-K.Coleman for 10 yards. PENALTY on NYJ-99-D.Rough, Roughing the Passer, 15 yards.",
        },
    ]
    return pd.DataFrame(rows)


def test_wr_dpi_desc_parsing_xrapm_credit_and_graceful_fallback() -> None:
    pbp = _make_dpi_pbp()

    # 1) All 3 no_play DPI rows must resolve exact WR GSIS IDs (including A.St. Brown & Mi.Wilson!)
    dpi_df = extract_dpi_drawn_plays(pbp)
    assert len(dpi_df) == 3
    assert set(dpi_df["receiver_player_id"]) == {"WR_ALPHA", "WR_STBROWN", "WR_MI"}
    assert set(dpi_df["passer_player_id"]) == {"QB_BUF"}
    np.testing.assert_allclose(dpi_df["dpi_epa"].sum(), 2.4 + 1.5 + 1.8, atol=1e-6)

    # 2) Graceful fallback when `desc` column is absent -> empty DataFrame, zero errors!
    dpi_no_desc = extract_dpi_drawn_plays(pbp.drop(columns=["desc"]))
    assert dpi_no_desc.empty

    # 3) xRAPM player EPV credit: WR gets +0.48 * dpi_epa, DB gets negative DPI+DefHold cost, QB strips live RTP!
    cred_with_pen = compute_player_epv_wpa_credit(pbp)
    cred_scrim_clean = compute_player_epv_wpa_credit(
        pbp[(pbp["play_type"] == "pass") & (pbp["penalty"] == 0.0)].drop(columns=["desc", "penalty", "penalty_type", "penalty_player_id", "penalty_yards"])
    )

    c_wr_pen = cred_with_pen.set_index("player_id")
    c_wr_cln = cred_scrim_clean.set_index("player_id")

    # WR_ALPHA drew 2.4 DPI EPA -> +0.48 * 2.4 = +1.152 EPV added to epv_rec!
    np.testing.assert_allclose(
        float(c_wr_pen.loc["WR_ALPHA", "epv_rec"]) - float(c_wr_cln.loc["WR_ALPHA", "epv_rec"]),
        WR_DPI_SHARE * 2.4,
        atol=1e-6,
    )
    # WR_STBROWN drew 1.5 DPI EPA -> +0.48 * 1.5 = +0.72 EPV added
    np.testing.assert_allclose(
        float(c_wr_pen.loc["WR_STBROWN", "epv_rec"]) - float(c_wr_cln.loc["WR_STBROWN", "epv_rec"]),
        WR_DPI_SHARE * 1.5,
        atol=1e-6,
    )
    # CB_FLAGGY committed 3 DPIs (2.4+1.5+1.8) + 1 Def Holding (1.1) = 6.8 EPA -> -6.8 epv_def!
    assert "CB_FLAGGY" in c_wr_pen.index
    np.testing.assert_allclose(float(c_wr_pen.loc["CB_FLAGGY", "epv_def"]), -(2.4 + 1.5 + 1.8 + 1.1), atol=1e-6)
    assert float(c_wr_pen.loc["CB_FLAGGY", "epv_total"]) < 0.0

    # QB_BUF live RTP play (play_id=80, epa=+3.2) MUST be stripped from QB passing EPV credit!
    np.testing.assert_allclose(
        float(c_wr_pen.loc["QB_BUF", "epv_pass"]),
        float(c_wr_cln.loc["QB_BUF", "epv_pass"]),
        atol=1e-6,
    )

    # Graceful fallback when `desc` is missing in xrapm credit: no crash, DB penalty still recorded, WR DPI skipped
    cred_no_desc = compute_player_epv_wpa_credit(pbp.drop(columns=["desc"]))
    assert float(cred_no_desc.set_index("player_id").loc["CB_FLAGGY", "epv_def"]) < -6.0


def _build_synthetic_passing_pbp(*, add_dpi: bool = True, add_live_rtp: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build synthetic multi-season PBP for `evaluate_and_rate_passing` (2 QBs, 2 WRs, identical scrimmage stats)."""
    rng = np.random.default_rng(2026)
    rows = []
    play_id = 1.0
    for sea in (2024, 2025):
        for wk in range(1, 13):
            gid = f"{sea}_{wk:02d}_DEF_OFF"
            gdate = f"{sea}-09-{wk:02d}"
            for qb_i, (qid, qnm) in enumerate([("QB_RTP", "Q.Rtp"), ("QB_CLN", "Q.Clean")]):
                for wr_i, (wid, wnm) in enumerate([("WR_DPI", "W.Dpi"), ("WR_NO", "W.No")]):
                    for k in range(6):
                        ay = float(rng.uniform(4.0, 22.0))
                        comp = 1.0 if ((k + wk) % 3 != 0) else 0.0
                        yac = 4.0 if comp else np.nan
                        yds = (ay + 4.0) if comp else 0.0
                        epa = 0.65 if comp else -0.55
                        rows.append({
                            "game_id": gid, "play_id": play_id, "season": sea, "week": wk,
                            "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                            "posteam": "KC" if qb_i == 0 else "BUF",
                            "defteam": "BUF" if qb_i == 0 else "KC",
                            "play_type": "pass", "down": 1.0 + (k % 3), "ydstogo": 10.0, "yardline_100": 55.0,
                            "roof": "outdoors", "surface": "grass", "wind": 5.0, "temp": 68.0,
                            "shotgun": 1.0, "no_huddle": 0.0, "pass_location": "right",
                            "air_yards": ay, "yards_after_catch": yac, "yards_gained": yds,
                            "complete_pass": comp, "cp": 0.62, "xyac_mean_yardage": 4.2,
                            "qb_hit": 0.0, "sack": 0.0, "interception": 0.0, "qb_spike": 0.0,
                            "epa": epa, "ep": 1.5,
                            "passer_player_id": qid, "passer_player_name": qnm,
                            "receiver_player_id": wid, "receiver_player_name": wnm,
                            "penalty": 0.0, "penalty_yards": 0.0, "penalty_team": None,
                            "penalty_type": None, "penalty_player_id": None, "penalty_player_name": None,
                            "desc": f"({10 - k}:00) 1-{qnm} pass short right to 8-{wnm}.",
                        })
                        play_id += 1.0

            # WR_DPI draws 1 big 25-yard DPI per game (no_play)
            if add_dpi:
                rows.append({
                    "game_id": gid, "play_id": play_id, "season": sea, "week": wk,
                    "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                    "posteam": "KC", "defteam": "BUF",
                    "play_type": "no_play", "down": 2.0, "ydstogo": 10.0, "yardline_100": 55.0,
                    "roof": "outdoors", "surface": "grass", "wind": 5.0, "temp": 68.0,
                    "shotgun": 1.0, "no_huddle": 0.0, "pass_location": None,
                    "air_yards": np.nan, "yards_after_catch": np.nan, "yards_gained": 0.0,
                    "complete_pass": 0.0, "cp": np.nan, "xyac_mean_yardage": np.nan,
                    "qb_hit": 0.0, "sack": 0.0, "interception": 0.0, "qb_spike": 0.0,
                    "epa": 2.2, "ep": 1.5,
                    "passer_player_id": None, "passer_player_name": None,
                    "receiver_player_id": None, "receiver_player_name": None,
                    "penalty": 1.0, "penalty_yards": 25.0, "penalty_team": "BUF",
                    "penalty_type": "Defensive Pass Interference",
                    "penalty_player_id": "CB_FLAG", "penalty_player_name": "C.Flag",
                    "desc": "(4:00) (Shotgun) 1-Q.Rtp pass incomplete deep right to 8-W.Dpi. PENALTY on BUF-21-C.Flag, Defensive Pass Interference, 25 yards - No Play.",
                })
                play_id += 1.0

            # QB_RTP gets 2 inflated live-play Roughing the Passer rows per game (epa = +4.5 each!)
            if add_live_rtp:
                for _ in range(2):
                    rows.append({
                        "game_id": gid, "play_id": play_id, "season": sea, "week": wk,
                        "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                        "posteam": "KC", "defteam": "BUF",
                        "play_type": "pass", "down": 2.0, "ydstogo": 10.0, "yardline_100": 55.0,
                        "roof": "outdoors", "surface": "grass", "wind": 5.0, "temp": 68.0,
                        "shotgun": 1.0, "no_huddle": 0.0, "pass_location": "middle",
                        "air_yards": 8.0, "yards_after_catch": 4.0, "yards_gained": 12.0,
                        "complete_pass": 1.0, "cp": 0.65, "xyac_mean_yardage": 4.2,
                        "qb_hit": 1.0, "sack": 0.0, "interception": 0.0, "qb_spike": 0.0,
                        "epa": 4.5, "ep": 1.5,
                        "passer_player_id": "QB_RTP", "passer_player_name": "Q.Rtp",
                        "receiver_player_id": "WR_NO", "receiver_player_name": "W.No",
                        "penalty": 1.0, "penalty_yards": 15.0, "penalty_team": "BUF",
                        "penalty_type": "Roughing the Passer",
                        "penalty_player_id": "DL_1", "penalty_player_name": "D.One",
                        "desc": "(3:00) 1-Q.Rtp pass short middle to 8-W.No for 12 yards. PENALTY on BUF-90-D.One, Roughing the Passer, 15 yards.",
                    })
                    play_id += 1.0

    pbp = _enrich_env_columns(pd.DataFrame(rows))
    bio = pd.DataFrame([
        {"gsis_id": "QB_RTP", "display_name": "QB RTP", "position": "QB"},
        {"gsis_id": "QB_CLN", "display_name": "QB Clean", "position": "QB"},
        {"gsis_id": "WR_DPI", "display_name": "WR DPI Magnet", "position": "WR"},
        {"gsis_id": "WR_NO", "display_name": "WR No DPI", "position": "WR"},
    ])
    return pbp, bio


def test_wr_dpi_boosts_wr_rating_and_qb_passing_strips_live_rtp() -> None:
    pbp_full, bio = _build_synthetic_passing_pbp(add_dpi=True, add_live_rtp=True)
    pbp_no_rtp, _ = _build_synthetic_passing_pbp(add_dpi=True, add_live_rtp=False)

    _, oos_full, qb_full, wr_full = evaluate_and_rate_passing(pbp_full, train_max_season=2024, players_bio=bio)
    _, _, qb_no_rtp, _ = evaluate_and_rate_passing(pbp_no_rtp, train_max_season=2024, players_bio=bio)

    # 1) WR_DPI drew 24 DPIs (2.2 EPA/g) vs WR_NO (0 DPIs) -> WR_DPI gets positive wr_dpi_pts_per_game and ranks #1!
    wr_idx = wr_full.set_index("player_id")
    assert int(wr_idx.loc["WR_DPI", "dpi_drawn_raw"]) == 24
    assert float(wr_idx.loc["WR_DPI", "wr_dpi_pts_per_game"]) > 0.15
    assert float(wr_idx.loc["WR_NO", "wr_dpi_pts_per_game"]) < 0.0
    assert float(wr_idx.loc["WR_DPI", "wr_rec_pts_per_game"]) > float(wr_idx.loc["WR_NO", "wr_rec_pts_per_game"]) + 0.25

    # 2) QB live-RTP strip: 24 OOS live-RTP plays (+108.0 EPA) stripped -> QB_RTP rating matches clean dataset!
    assert oos_full["n_live_rtp_stripped_oos"] == 24
    np.testing.assert_allclose(oos_full["live_rtp_epa_stripped_oos"], 24 * 4.5, atol=1e-4)
    q_full_idx = qb_full.set_index("player_id")
    q_cln_idx = qb_no_rtp.set_index("player_id")
    np.testing.assert_allclose(
        float(q_full_idx.loc["QB_RTP", "qb_epa_per_db"]),
        float(q_cln_idx.loc["QB_RTP", "qb_epa_per_db"]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        float(q_full_idx.loc["QB_RTP", "qb_pass_pts_per_game"]),
        float(q_cln_idx.loc["QB_RTP", "qb_pass_pts_per_game"]),
        atol=1e-4,
    )

    # 3) Backwards compatibility when `desc` is dropped: runs cleanly with wr_dpi_pts_per_game == 0.0
    _, _, _, wr_nodesc = evaluate_and_rate_passing(pbp_no_rtp.drop(columns=["desc"]), train_max_season=2024, players_bio=bio)
    assert (wr_nodesc["wr_dpi_pts_per_game"] == 0.0).all()


def test_cb_dpi_and_def_holding_lowers_high_penalty_cb_rating() -> None:
    """Two CBs with identical scrimmage coverage: CB_FLAG commits DPI + Def Holding and must rank lower."""
    pbp_rows = []
    part_rows = []
    snap_rows = []
    pid = 1.0
    for sea in (2024, 2025):
        for wk in range(1, 13):
            gid = f"{sea}_{wk:02d}_A_B"
            gdate = f"{sea}-10-{wk:02d}"
            for cb_id in ("CB_CLEAN", "CB_FLAG"):
                snap_rows.append({
                    "game_id": gid, "season": sea, "week": wk, "team": "DEF",
                    "gsis_id": cb_id, "player": cb_id, "position": "CB",
                    "defense_snaps": 55.0, "defense_pct": 0.95,
                })
            for helper_id, pos in [("SAF_1", "FS"), ("SAF_2", "SS"), ("LB_1", "LB")]:
                snap_rows.append({
                    "game_id": gid, "season": sea, "week": wk, "team": "DEF",
                    "gsis_id": helper_id, "player": helper_id, "position": pos,
                    "defense_snaps": 55.0, "defense_pct": 0.95,
                })
            # Identical scrimmage pass plays for both CBs
            for j in range(10):
                pbp_rows.append({
                    "game_id": gid, "play_id": pid, "season": sea, "week": wk,
                    "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                    "posteam": "KC", "defteam": "BUF", "play_type": "pass",
                    "sack": 0.0, "qb_spike": 0.0, "air_yards": 10.0, "pass_location": "right",
                    "interception": 0.0, "pass_defense_1_player_id": None, "solo_tackle_1_player_id": None,
                    "interception_player_id": None, "epa": 0.05,
                    "passer_player_id": "QB_1", "receiver_player_id": "WR_1",
                    "penalty": 0.0, "penalty_type": None, "penalty_player_id": None, "penalty_yards": 0.0,
                })
                part_rows.append({
                    "game_id": gid, "play_id": pid,
                    "defense_players": "CB_CLEAN;CB_FLAG;SAF_1;SAF_2;LB_1",
                })
                pid += 1.0
            # CB_FLAG commits 1 DPI + 1 Defensive Holding (`no_play`) every game!
            for ptype, pyds, pepa in (("Defensive Pass Interference", 22.0, 2.0), ("Defensive Holding", 5.0, 1.0)):
                pbp_rows.append({
                    "game_id": gid, "play_id": pid, "season": sea, "week": wk,
                    "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                    "posteam": "KC", "defteam": "BUF", "play_type": "no_play",
                    "sack": 0.0, "qb_spike": 0.0, "air_yards": np.nan, "pass_location": None,
                    "interception": 0.0, "pass_defense_1_player_id": None, "solo_tackle_1_player_id": None,
                    "interception_player_id": None, "epa": pepa,
                    "passer_player_id": None, "receiver_player_id": None,
                    "penalty": 1.0, "penalty_type": ptype, "penalty_player_id": "CB_FLAG", "penalty_yards": pyds,
                })
                pid += 1.0

    pbp = _enrich_env_columns(pd.DataFrame(pbp_rows))
    part = pd.DataFrame(part_rows)
    snaps = pd.DataFrame(snap_rows)
    bio = pd.DataFrame([
        {"gsis_id": "CB_CLEAN", "display_name": "Clean CB", "position": "CB"},
        {"gsis_id": "CB_FLAG", "display_name": "Flaggy CB", "position": "CB"},
        {"gsis_id": "SAF_1", "display_name": "FS One", "position": "FS"},
        {"gsis_id": "SAF_2", "display_name": "SS Two", "position": "SS"},
        {"gsis_id": "LB_1", "display_name": "LB One", "position": "LB"},
        {"gsis_id": "WR_1", "display_name": "WR One", "position": "WR"},
    ])

    oos_cov, cb_df, _, _ = evaluate_and_rate_coverage(pbp, part, snap_counts=snaps, train_max_season=2024, players_bio=bio)
    cb_idx = cb_df.set_index("player_id")
    assert int(cb_idx.loc["CB_FLAG", "dpi_pen_raw"]) == 24
    assert int(cb_idx.loc["CB_FLAG", "def_hold_pen_raw"]) == 24
    assert float(cb_idx.loc["CB_FLAG", "cov_pen_pts_per_game"]) < -0.75
    assert float(cb_idx.loc["CB_CLEAN", "cov_pen_pts_per_game"]) > 0.25
    assert float(cb_idx.loc["CB_CLEAN", "cov_pts_per_game"]) > float(cb_idx.loc["CB_FLAG", "cov_pts_per_game"]) + 1.00
    assert oos_cov["db_cov_penalties"]["n_flags"] == 48


def test_ol_false_start_and_holding_lowers_ol_combined_rating() -> None:
    """Two OLs with identical run-block & pass-pro ratings: OL_FLAG commits False Starts + Holds and drops."""
    pbp_rows = []
    snap_rows = []
    pid = 1.0
    for sea in (2024, 2025):
        for wk in range(1, 13):
            gid = f"{sea}_{wk:02d}_OFF_DEF"
            gdate = f"{sea}-10-{wk:02d}"
            for ol_id in ("OL_CLEAN", "OL_FLAG"):
                snap_rows.append({
                    "game_id": gid, "season": sea, "week": wk, "team": "OFF",
                    "gsis_id": ol_id, "player": ol_id, "position": "T",
                    "offense_snaps": 60.0, "offense_pct": 1.0,
                })
            # OL_FLAG commits 1 False Start (`no_play`) + 1 Offensive Holding (`no_play`) per game
            for ptype, pyds, pepa in (("False Start", 5.0, -0.55), ("Offensive Holding", 10.0, -0.95)):
                pbp_rows.append({
                    "game_id": gid, "play_id": pid, "season": sea, "week": wk,
                    "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                    "posteam": "KC", "defteam": "BUF", "play_type": "no_play",
                    "penalty": 1.0, "penalty_type": ptype, "penalty_player_id": "OL_FLAG",
                    "penalty_yards": pyds, "epa": pepa,
                })
                pid += 1.0

    pbp = _enrich_env_columns(pd.DataFrame(pbp_rows))
    snaps = pd.DataFrame(snap_rows)

    ol_run = pd.DataFrame([
        {"player_id": "OL_CLEAN", "player_name": "Clean OT", "position": "T", "ol_slot": "LT", "last_season": 2025, "run_snaps_eff": 400.0, "ol_runblock_ryoe_per_snap": 0.05, "ol_runblock_pts_per_game": 0.20},
        {"player_id": "OL_FLAG", "player_name": "Flaggy OT", "position": "T", "ol_slot": "RT", "last_season": 2025, "run_snaps_eff": 400.0, "ol_runblock_ryoe_per_snap": 0.05, "ol_runblock_pts_per_game": 0.20},
    ])
    ol_pass = pd.DataFrame([
        {"player_id": "OL_CLEAN", "player_name": "Clean OT", "position": "T", "ol_slot": "LT", "last_season": 2025, "pass_snaps_eff": 500.0, "ol_passpro_epa_per_snap": 0.005, "ol_passpro_pts_per_game": 0.15},
        {"player_id": "OL_FLAG", "player_name": "Flaggy OT", "position": "T", "ol_slot": "RT", "last_season": 2025, "pass_snaps_eff": 500.0, "ol_passpro_epa_per_snap": 0.005, "ol_passpro_pts_per_game": 0.15},
    ])

    oos_ol, ol_comb = build_ol_combined_ratings(ol_run, ol_pass, pbp=pbp, snap_counts=snaps, train_max_season=2024)
    idx = ol_comb.set_index("player_id")
    assert oos_ol["n_flags"] == 48
    assert int(idx.loc["OL_FLAG", "false_start_raw"]) == 24
    assert int(idx.loc["OL_FLAG", "off_hold_raw"]) == 24
    assert float(idx.loc["OL_FLAG", "ol_pen_pts_per_game"]) < -0.15
    assert float(idx.loc["OL_CLEAN", "ol_pen_pts_per_game"]) > 0.15
    assert float(idx.loc["OL_CLEAN", "ol_total_pts_per_game"]) > float(idx.loc["OL_FLAG", "ol_total_pts_per_game"]) + 0.30
    # Verify exact additive identity: ol_total = ol_block + ol_pen
    np.testing.assert_allclose(
        ol_comb["ol_total_pts_per_game"].to_numpy(float),
        (ol_comb["ol_block_pts_per_game"] + ol_comb["ol_pen_pts_per_game"]).to_numpy(float),
        atol=1e-3,
    )


def test_strict_causal_zero_leakage_pre_game_eb() -> None:
    """Mutating future games (`season > train_max_season` / `gameday >= as_of_date`) must NOT leak into prior EB."""
    pbp_base, _ = _build_synthetic_passing_pbp(add_dpi=True, add_live_rtp=False)

    # Also append OL & DB penalty rows across 2024 and 2025
    extra_rows = []
    snap_rows = []
    pid = 10_000.0
    for sea in (2024, 2025):
        for wk in range(1, 13):
            gid = f"{sea}_{wk:02d}_DEF_OFF"
            gdate = f"{sea}-09-{wk:02d}"
            snap_rows.extend([
                {"game_id": gid, "season": sea, "week": wk, "team": "BUF", "gsis_id": "CB_FLAG", "player": "C.Flag", "position": "CB", "defense_snaps": 50.0, "offense_snaps": 0.0},
                {"game_id": gid, "season": sea, "week": wk, "team": "BUF", "gsis_id": "CB_OK", "player": "C.Ok", "position": "CB", "defense_snaps": 50.0, "offense_snaps": 0.0},
                {"game_id": gid, "season": sea, "week": wk, "team": "KC", "gsis_id": "OL_FLAG", "player": "O.Flag", "position": "T", "defense_snaps": 0.0, "offense_snaps": 55.0},
                {"game_id": gid, "season": sea, "week": wk, "team": "KC", "gsis_id": "OL_OK", "player": "O.Ok", "position": "T", "defense_snaps": 0.0, "offense_snaps": 55.0},
            ])
            extra_rows.append({
                "game_id": gid, "play_id": pid, "season": sea, "week": wk,
                "game_date": gdate, "home_team": "KC", "away_team": "BUF",
                "posteam": "KC", "defteam": "BUF", "play_type": "no_play",
                "penalty": 1.0, "penalty_type": "False Start", "penalty_player_id": "OL_FLAG",
                "penalty_yards": 5.0, "epa": -0.6, "desc": "False Start",
            })
            pid += 1.0
    pbp_1 = _enrich_env_columns(pd.concat([pbp_base, pd.DataFrame(extra_rows)], ignore_index=True))
    snaps = pd.DataFrame(snap_rows)

    # Heavily mutate ALL 2025 penalty EPA values!
    pbp_mut = pbp_1.copy()
    pbp_mut.loc[pbp_mut["season"] == 2025, "epa"] = np.where(
        pbp_mut.loc[pbp_mut["season"] == 2025, "penalty_type"] == "False Start", -3.9, 4.9
    )

    # 1) Training hyperparameters (eb_k_prior, mu) fit on <= 2024 MUST be bit-identical despite 2025 mutation!
    oos_wr_1, _ = rate_wr_dpi_drawn(pbp_1, train_max_season=2024)
    oos_wr_2, _ = rate_wr_dpi_drawn(pbp_mut, train_max_season=2024)
    assert oos_wr_1["eb_k_prior"] == oos_wr_2["eb_k_prior"]
    assert oos_wr_1["mu_dpi_epa_per_game"] == oos_wr_2["mu_dpi_epa_per_game"]

    oos_db_1, _ = rate_db_coverage_penalties(pbp_1, snap_counts=snaps, train_max_season=2024)
    oos_db_2, _ = rate_db_coverage_penalties(pbp_mut, snap_counts=snaps, train_max_season=2024)
    assert oos_db_1["eb_k_prior"] == oos_db_2["eb_k_prior"]
    assert oos_db_1["mu_cov_pen_epa_per_game"] == oos_db_2["mu_cov_pen_epa_per_game"]

    oos_ol_1, _ = rate_ol_penalties(pbp_1, snap_counts=snaps, train_max_season=2024)
    oos_ol_2, _ = rate_ol_penalties(pbp_mut, snap_counts=snaps, train_max_season=2024)
    assert oos_ol_1["eb_k_prior"] == oos_ol_2["eb_k_prior"]
    assert oos_ol_1["mu_ol_pen_epa_per_game"] == oos_ol_2["mu_ol_pen_epa_per_game"]

    # 2) Strictly causal pre-game ratings as of `2025-01-01` MUST be bit-for-bit identical under 2025 mutations!
    _, wr_pre_1 = rate_wr_dpi_drawn(pbp_1, train_max_season=2024, as_of_date="2025-01-01")
    _, wr_pre_2 = rate_wr_dpi_drawn(pbp_mut, train_max_season=2024, as_of_date="2025-01-01")
    pd.testing.assert_frame_equal(wr_pre_1, wr_pre_2)

    _, db_pre_1 = rate_db_coverage_penalties(pbp_1, snap_counts=snaps, train_max_season=2024, as_of_date="2025-01-01")
    _, db_pre_2 = rate_db_coverage_penalties(pbp_mut, snap_counts=snaps, train_max_season=2024, as_of_date="2025-01-01")
    pd.testing.assert_frame_equal(db_pre_1, db_pre_2)

    _, ol_pre_1 = rate_ol_penalties(pbp_1, snap_counts=snaps, train_max_season=2024, as_of_date="2025-01-01")
    _, ol_pre_2 = rate_ol_penalties(pbp_mut, snap_counts=snaps, train_max_season=2024, as_of_date="2025-01-01")
    pd.testing.assert_frame_equal(ol_pre_1, ol_pre_2)
