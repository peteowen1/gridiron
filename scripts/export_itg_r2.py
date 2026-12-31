"""Export compact, hyparquet-ready NFL leaderboards & upcoming match parquets for inthegame.blog R2.

Produces 5 clean, browser-friendly parquets (int32/float64 — zero BigInt int64 traps!) under
``C:/dev/local_odds_cache/nfl/itg_r2/``:
  - ``nfl_xrapm_ratings.parquet``      (22-Man Bayesian xRAPM v2 all-position ratings)
  - ``nfl_skill_players.parquet``      (Unified 13-table EB skill leaderboards: QB..K/P)
  - ``nfl_coaches_ratings.parquet``    (22-Player-controlled HC + OC + DC xRAPM)
  - ``nfl_referees_ratings.parquet``   (Strictly-causal EB Referee penalty profiles)
  - ``nfl_upcoming_matches.parquet``   (Match v6 + Open-Meteo forecast-parity predictions)

Pass ``--upload-r2`` (requires ``CLOUDFLARE_API_TOKEN`` & ``CLOUDFLARE_ACCOUNT_ID``) to push
directly to ``inthegame-data/nfl/`` via parallel Cloudflare R2 REST API ``PUT`` requests
(pass ``--use-wrangler`` to fall back to serial ``wrangler@4 r2 object put --remote``).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import pathlib
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
OUT_DIR = NFL_CACHE_DIR / "itg_r2"
R2_BUCKET = "inthegame-data"
R2_PREFIX = "nfl"


def _downcast_for_browser(df: pd.DataFrame) -> pd.DataFrame:
    """Convert int64 -> int32 (avoids JS BigInt traps in hyparquet) and round floats cleanly."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_integer_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce").fillna(0).astype("int32")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = pd.to_numeric(out[c], errors="coerce").round(4).astype("float64")
    return out


def _read_opt(cache_dir: pathlib.Path, fname: str) -> pd.DataFrame:
    p = cache_dir / fname
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def _build_latest_team_map(cache_dir: pathlib.Path) -> tuple[dict[str, str], dict[str, int]]:
    """Build player_id -> (latest NFL team, latest season) from snap_counts + player_week."""
    tm_map: dict[str, str] = {}
    sea_map: dict[str, int] = {}
    team_alias = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    for fname, id_col in (("nfl_snap_counts_all.parquet", "gsis_id"), ("nfl_player_week_all.parquet", "player_id")):
        p = cache_dir / fname
        if not p.exists():
            continue
        try:
            df = pd.read_parquet(p, columns=[id_col, "team", "season", "week"])
        except Exception:
            continue
        df = df.dropna(subset=[id_col, "team"]).sort_values(["season", "week"]).drop_duplicates(id_col, keep="last")
        for r in df.itertuples(index=False):
            pid = str(getattr(r, id_col))
            tm = team_alias.get(str(r.team), str(r.team))
            sea = int(r.season)
            if sea >= sea_map.get(pid, -1):
                tm_map[pid] = tm
                sea_map[pid] = sea
    return tm_map, sea_map


def build_itg_r2_parquets(
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    out_dir: pathlib.Path = OUT_DIR,
) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}
    tm_map, sea_map = _build_latest_team_map(cache_dir)

    # 1) 22-Man Bayesian xRAPM v2
    xr = _read_opt(cache_dir, "nfl_xrapm_ratings.parquet")
    if not xr.empty:
        xr = xr.copy()
        xr["last_team"] = xr["player_id"].astype(str).map(tm_map).fillna("")
        xr["last_season"] = xr["player_id"].astype(str).map(sea_map).fillna(2025).astype("int32")
        keep_xr = [
            c for c in (
                "player_id", "player_name", "position", "side", "last_team",
                "last_season", "plays_eff", "xrapm_epv", "xrapm_pts_per_game",
                "xrapm_pass", "xrapm_rush", "spm_prior",
            )
            if c in xr.columns
        ]
        xr_c = _downcast_for_browser(xr[keep_xr].sort_values("xrapm_pts_per_game", ascending=False))
        p = out_dir / "xrapm.parquet"
        xr_c.to_parquet(p, index=False, compression="snappy")
        summary[p.name] = {"rows": len(xr_c), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 2) Unified All-Position EB Skill Leaderboards (ALL 11 player skill tables -> 1 tidy table!)
    skill_specs: list[tuple[str, str, str, str | None, str, str, str, str, str, str]] = [
        ("nfl_skill_ratings_qb_passing.parquet", "QB Passing", "QB", None, "db_eff", "qb_pass_pts_per_game", "CPOE %", "cpoe_pct", "EPA/DB", "qb_epa_per_db"),
        ("nfl_skill_ratings_wr_te_receiving.parquet", "WR/TE Receiving", "WR", None, "tgt_eff", "wr_rec_pts_per_game", "Catch OE %", "catch_oe_pct", "YAC OE", "yac_oe_per_rec"),
        ("nfl_skill_ratings_rb_rushing.parquet", "RB Rushing", "RB", None, "carries_eff", "rb_rush_pts_per_game", "OL-Adj RYOE", "ol_adj_ryoe_per_att", "YPC", "ypc"),
        ("nfl_skill_ratings_ol_combined.parquet", "Offensive Line", "OL", "ol_slot", "pass_snaps_eff", "ol_total_pts_per_game", "PassPro pts/g", "ol_passpro_pts_per_game", "RunBlk pts/g", "ol_runblock_pts_per_game"),
        ("nfl_skill_ratings_def_passrush.parquet", "Pass Rush (EDGE/IDL)", "EDGE", "def_slot", "pass_snaps_eff", "def_passrush_pts_per_game", "Sacks (eff)", "sacks_eff", "QB Hits (eff)", "qbhits_eff"),
        ("nfl_skill_ratings_def_runstop.parquet", "Run Defense", "DL", "def_slot", "run_snaps_eff", "def_runstop_pts_per_game", "RYOE/snap", "def_runstop_ryoe_per_snap", "Snap Share", "def_snap_share"),
        ("nfl_skill_ratings_lb_combined.parquet", "Off-Ball LB (3-Part)", "LB", "def_slot", "cov_snaps_eff", "lb_total_pts_per_game", "Cov pts/g", "lb_cov_pts_per_game", "Run pts/g", "lb_runstop_pts_per_game"),
        ("nfl_skill_ratings_cb_coverage.parquet", "Cornerback Coverage", "CB", "def_slot", "cov_snaps_eff", "cov_pts_per_game", "INTs (eff)", "ints_eff", "PDs (eff)", "pds_eff"),
        ("nfl_skill_ratings_saf_combined.parquet", "Safety (Cov + Run)", "SAF", "def_slot", "cov_snaps_eff", "saf_total_pts_per_game", "Cov pts/g", "saf_cov_pts_per_game", "Run pts/g", "saf_runstop_pts_per_game"),
        ("nfl_skill_ratings_kickers.parquet", "Kickers (xFG)", "K", None, "kicks_eff", "fg_pts_oe_per_game", "FGOE %", "fgoe_pct", "Avg Dist", "avg_dist"),
        ("nfl_skill_ratings_punters.parquet", "Punters (xPunt)", "P", None, "punts_eff", "punt_pts_oe_per_game", "Net Yds OE", "net_yds_oe_per_punt", "Avg Net", "avg_net_yds"),
    ]
    skill_frames: list[pd.DataFrame] = []
    for fname, cat, def_pos, slot_col, vol_col, pts_col, m1_lbl, m1_col, m2_lbl, m2_col in skill_specs:
        df = _read_opt(cache_dir, fname)
        if df.empty or pts_col not in df.columns:
            raise ValueError(f"Missing expected skill parquet/column: {fname} ({pts_col})")
        pids = df["player_id"].astype(str) if "player_id" in df.columns else pd.Series("", index=df.index)
        pos_s = df[slot_col].fillna(df["position"]).astype(str) if (slot_col and slot_col in df.columns) else (
            df["position"].astype(str) if "position" in df.columns else pd.Series(def_pos, index=df.index)
        )
        sub = pd.DataFrame({
            "category": cat,
            "player_id": pids,
            "player_name": df["player_name"].astype(str),
            "position": pos_s,
            "last_team": pids.map(tm_map).fillna(""),
            "last_season": pd.to_numeric(df["last_season"], errors="coerce").fillna(2025).astype("int32") if "last_season" in df.columns else np.int32(2025),
            "volume_eff": pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0) if vol_col in df.columns else 0.0,
            "pts_per_game": pd.to_numeric(df[pts_col], errors="coerce").fillna(0.0),
            "metric_1_label": m1_lbl,
            "metric_1_val": pd.to_numeric(df[m1_col], errors="coerce") if m1_col in df.columns else np.nan,
            "metric_2_label": m2_lbl,
            "metric_2_val": pd.to_numeric(df[m2_col], errors="coerce") if m2_col in df.columns else np.nan,
        })
        skill_frames.append(sub)

    # Append Dynamic Kickoff (xKR) & Punt Returners (xPR) directly into skill-players.parquet (13 position categories!)
    ret_df = _read_opt(cache_dir, "nfl_returners.parquet")
    if not ret_df.empty:
        for role_k, cat_name in (("KR", "Kickoff Returners"), ("PR", "Punt Returners")):
            sub_r = ret_df[ret_df["role"] == role_k]
            if not sub_r.empty:
                skill_frames.append(pd.DataFrame({
                    "category": cat_name,
                    "player_id": sub_r["player_id"].astype(str),
                    "player_name": sub_r["player_name"].astype(str),
                    "position": role_k,
                    "last_team": sub_r["last_team"].astype(str),
                    "last_season": pd.to_numeric(sub_r["last_season"], errors="coerce").fillna(2025).astype("int32"),
                    "volume_eff": pd.to_numeric(sub_r["returns_eff"], errors="coerce").fillna(0.0),
                    "pts_per_game": pd.to_numeric(sub_r["ret_pts_per_game"], errors="coerce").fillna(0.0),
                    "metric_1_label": "Yds OE / Ret",
                    "metric_1_val": pd.to_numeric(sub_r["ret_yds_oe_per_att"], errors="coerce"),
                    "metric_2_label": "Avg Ret Yds",
                    "metric_2_val": pd.to_numeric(sub_r["avg_ret_yds"], errors="coerce"),
                }))

    if skill_frames:
        sk_all = _downcast_for_browser(
            pd.concat(skill_frames, ignore_index=True).sort_values(["category", "pts_per_game"], ascending=[True, False])
        )
        p = out_dir / "skill-players.parquet"
        sk_all.to_parquet(p, index=False, compression="snappy")
        summary[p.name] = {"rows": len(sk_all), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 3) Unified Head Coaches + OCs + DCs (22-player controlled xRAPM)
    c_frames: list[pd.DataFrame] = []
    hc = _read_opt(cache_dir, "nfl_skill_ratings_coaches.parquet")
    if not hc.empty:
        c_frames.append(pd.DataFrame({
            "role": "HC",
            "coach_name": hc["coach_name"].astype(str),
            "last_team": hc["last_team"].astype(str) if "last_team" in hc.columns else "",
            "last_season": pd.to_numeric(hc["last_season"], errors="coerce").fillna(2025).astype("int32"),
            "plays_eff": pd.to_numeric(hc["plays_eff"], errors="coerce").fillna(0.0),
            "off_pts_per_game": pd.to_numeric(hc["hc_off_pts_per_game"], errors="coerce").fillna(0.0),
            "def_pts_per_game": pd.to_numeric(hc["hc_def_pts_per_game"], errors="coerce").fillna(0.0),
            "total_pts_per_game": pd.to_numeric(hc["hc_total_pts_per_game"], errors="coerce").fillna(0.0),
        }))
    oc = _read_opt(cache_dir, "nfl_skill_ratings_oc.parquet")
    if not oc.empty:
        c_frames.append(pd.DataFrame({
            "role": "OC",
            "coach_name": oc["coach_name"].astype(str),
            "last_team": oc["last_team"].astype(str) if "last_team" in oc.columns else "",
            "last_season": pd.to_numeric(oc["last_season"], errors="coerce").fillna(2025).astype("int32"),
            "plays_eff": pd.to_numeric(oc["plays_eff"], errors="coerce").fillna(0.0),
            "off_pts_per_game": pd.to_numeric(oc["oc_pts_per_game"], errors="coerce").fillna(0.0),
            "def_pts_per_game": 0.0,
            "total_pts_per_game": pd.to_numeric(oc["oc_pts_per_game"], errors="coerce").fillna(0.0),
        }))
    dc = _read_opt(cache_dir, "nfl_skill_ratings_dc.parquet")
    if not dc.empty:
        c_frames.append(pd.DataFrame({
            "role": "DC",
            "coach_name": dc["coach_name"].astype(str),
            "last_team": dc["last_team"].astype(str) if "last_team" in dc.columns else "",
            "last_season": pd.to_numeric(dc["last_season"], errors="coerce").fillna(2025).astype("int32"),
            "plays_eff": pd.to_numeric(dc["plays_eff"], errors="coerce").fillna(0.0),
            "off_pts_per_game": 0.0,
            "def_pts_per_game": pd.to_numeric(dc["dc_pts_per_game"], errors="coerce").fillna(0.0),
            "total_pts_per_game": pd.to_numeric(dc["dc_pts_per_game"], errors="coerce").fillna(0.0),
        }))
    if c_frames:
        co_all = _downcast_for_browser(
            pd.concat(c_frames, ignore_index=True).sort_values(["role", "total_pts_per_game"], ascending=[True, False])
        )
        p = out_dir / "coaches.parquet"
        co_all.to_parquet(p, index=False, compression="snappy")
        summary[p.name] = {"rows": len(co_all), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 4) Referee EB Profiles
    rf = _read_opt(cache_dir, "nfl_skill_ratings_referees.parquet")
    if not rf.empty:
        rf_c = _downcast_for_browser(rf.sort_values("ref_pen_yds_delta", ascending=False))
        p = out_dir / "referees.parquet"
        rf_c.to_parquet(p, index=False, compression="snappy")
        summary[p.name] = {"rows": len(rf_c), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 5) Upcoming NFL Matches (Match v6 + Open-Meteo Forecast Parity)
    up_m_path = cache_dir / "upcoming_nfl_match_predictions.json"
    if up_m_path.exists():
        pay = json.loads(up_m_path.read_text(encoding="utf-8"))
        gms = pay.get("games") or []
        if gms:
            rows_m = []
            for g in gms:
                wx = g.get("weather") or {}
                rows_m.append({
                    "game_id": g["game_id"],
                    "season": int(g["season"]),
                    "week": int(g["week"]),
                    "gameday": g["gameday"],
                    "gametime_et": g.get("gametime_et", ""),
                    "home_team": g["home_team"],
                    "away_team": g["away_team"],
                    "pred_margin": g["pred_margin"],
                    "margin_sigma": g["margin_sigma"],
                    "pred_total": g["pred_total"],
                    "total_sigma": g["total_sigma"],
                    "home_win_prob": g["home_win_prob"],
                    "away_win_prob": g["away_win_prob"],
                    "fair_home_ml": g["fair_home_ml"],
                    "fair_away_ml": g["fair_away_ml"],
                    "vegas_spread_line": g.get("vegas_spread_line"),
                    "vegas_total_line": g.get("vegas_total_line"),
                    "is_dome": bool(g.get("is_dome", False)),
                    "wind_mph": wx.get("wind_mph"),
                    "temp_f": wx.get("temp_f"),
                })
            um_df = _downcast_for_browser(pd.DataFrame(rows_m))
            p = out_dir / "matches.parquet"
            um_df.to_parquet(p, index=False, compression="snappy")
            summary[p.name] = {"rows": len(um_df), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 6) Weekly Upcoming Player Props (from upcoming_nfl_player_props.json)
    up_p_path = cache_dir / "upcoming_nfl_player_props.json"
    if up_p_path.exists():
        ppay = json.loads(up_p_path.read_text(encoding="utf-8"))
        projs = ppay.get("projections") or []
        if projs:
            rows_p = [
                {
                    "game_id": r["game_id"],
                    "season": int(r["season"]),
                    "week": int(r["week"]),
                    "gameday": r["gameday"],
                    "team": r["team"],
                    "opponent_team": r["opponent_team"],
                    "player_name": r["player_name"],
                    "position": r["position"],
                    "prop": r["prop"],
                    "pred_mean": r.get("pred_mean"),
                    "pred_sd": r.get("pred_sd"),
                    "prob_yes": r.get("prob_yes"),
                    "fair_odds_yes": r.get("fair_odds_yes"),
                    "p_play": r.get("p_play", 0.96),
                    "injury_status": r.get("injury_status", "active"),
                    "script_total": r.get("script_total"),
                    "outdoor_wind": r.get("outdoor_wind"),
                }
                for r in projs
            ]
            pr_df = _downcast_for_browser(pd.DataFrame(rows_p))
            p = out_dir / "props.parquet"
            pr_df.to_parquet(p, index=False, compression="snappy")
            summary[p.name] = {"rows": len(pr_df), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 7) Team Roster + Coaching Strength (Active 22-Man xRAPM + HC/OC/DC across all 32 teams)
    sc = _read_opt(cache_dir, "nfl_snap_counts_all.parquet")
    if not xr.empty and not sc.empty:
        team_alias = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
        sc_c = sc.copy()
        sc_c["team"] = sc_c["team"].astype(str).replace(team_alias)
        sc_c["offense_pct"] = pd.to_numeric(sc_c["offense_pct"], errors="coerce").fillna(0.0)
        sc_c["defense_pct"] = pd.to_numeric(sc_c["defense_pct"], errors="coerce").fillna(0.0)
        sc_c = sc_c.dropna(subset=["gsis_id", "team"])

        # Trailing 4 games per team for active snap-weighted 22-man roster composition
        recent_pairs: set[tuple[str, str]] = set()
        for tm, grp in sc_c.groupby("team"):
            g_ord = grp[["game_id", "season", "week"]].drop_duplicates("game_id").sort_values(["season", "week"])
            tm_s = str(tm)
            for gid_s in g_ord["game_id"].tail(4).astype(str):
                recent_pairs.add((tm_s, gid_s))
        sc_mask = [
            (str(tm_v), str(gid_v)) in recent_pairs
            for tm_v, gid_v in zip(sc_c["team"], sc_c["game_id"])
        ]
        sc_rec = sc_c.loc[sc_mask].copy()

        # Index xRAPM by (side, player_id)
        xr_off_map = dict(zip(xr[xr["side"] == "off"]["player_id"].astype(str), xr[xr["side"] == "off"]["xrapm_pts_per_game"].astype(float)))
        xr_def_map = dict(zip(xr[xr["side"] == "def"]["player_id"].astype(str), xr[xr["side"] == "def"]["xrapm_pts_per_game"].astype(float)))
        xr_name_map = dict(zip(xr["player_id"].astype(str), xr["player_name"].astype(str)))

        # Coach lookup per team (latest season from nfl_coordinators_all.parquet)
        coords = _read_opt(cache_dir, "nfl_coordinators_all.parquet")
        hc_map = dict(zip(hc["coach_name"].astype(str), hc["hc_total_pts_per_game"].astype(float))) if not hc.empty else {}
        oc_map = dict(zip(oc["coach_name"].astype(str), oc["oc_pts_per_game"].astype(float))) if not oc.empty else {}
        dc_map = dict(zip(dc["coach_name"].astype(str), dc["dc_pts_per_game"].astype(float))) if not dc.empty else {}
        tm_staff: dict[str, tuple[str, str, str]] = {}
        if not coords.empty:
            c_lat = coords.sort_values("season").drop_duplicates("team", keep="last")
            for cr in c_lat.itertuples(index=False):
                tm_staff[team_alias.get(str(cr.team), str(cr.team))] = (str(cr.hc or ""), str(cr.oc or ""), str(cr.dc or ""))

        tm_rows: list[dict[str, Any]] = []
        for tm, grp in sc_rec.groupby("team"):
            n_g = max(1, int(grp["game_id"].nunique()))
            # Sum player snap share per game across the trailing 4 games
            agg = grp.groupby(["gsis_id", "position"], as_index=False).agg(
                off_sh=("offense_pct", lambda s: float(s.sum()) / n_g),
                def_sh=("defense_pct", lambda s: float(s.sum()) / n_g),
            )
            qb_sub = agg[agg["position"].astype(str).str.upper() == "QB"].sort_values("off_sh", ascending=False)
            qb_name = xr_name_map.get(str(qb_sub.iloc[0]["gsis_id"]), "") if not qb_sub.empty else ""
            qb_pts = float(sum(float(r.off_sh) * xr_off_map.get(str(r.gsis_id), 0.0) for r in qb_sub.itertuples(index=False)))
            nonqb_sub = agg[(agg["position"].astype(str).str.upper() != "QB") & (agg["off_sh"] >= 0.15)]
            off_nonqb_pts = float(sum(float(r.off_sh) * xr_off_map.get(str(r.gsis_id), 0.0) for r in nonqb_sub.itertuples(index=False)))
            def_sub = agg[agg["def_sh"] >= 0.15]
            def_pts = float(sum(float(r.def_sh) * xr_def_map.get(str(r.gsis_id), 0.0) for r in def_sub.itertuples(index=False)))

            hc_n, oc_n, dc_n = tm_staff.get(str(tm), ("", "", ""))
            hc_v = hc_map.get(hc_n, 0.0)
            oc_v = oc_map.get(oc_n, 0.0) if (oc_n and oc_n.lower() != hc_n.lower()) else 0.0
            dc_v = dc_map.get(dc_n, 0.0) if (dc_n and dc_n.lower() != hc_n.lower()) else 0.0
            coach_pts = hc_v + oc_v + dc_v

            tm_rows.append({
                "team": str(tm),
                "qb_name": qb_name,
                "hc_name": hc_n,
                "oc_name": oc_n or hc_n,
                "dc_name": dc_n or hc_n,
                "qb_pts": qb_pts,
                "off_nonqb_pts": off_nonqb_pts,
                "def_pts": def_pts,
                "coach_pts": coach_pts,
                "roster_pts": qb_pts + off_nonqb_pts + def_pts,
                "total_pts": qb_pts + off_nonqb_pts + def_pts + coach_pts,
            })

        if tm_rows:
            tm_df = _downcast_for_browser(pd.DataFrame(tm_rows).sort_values("total_pts", ascending=False))
            p = out_dir / "teams.parquet"
            tm_df.to_parquet(p, index=False, compression="snappy")
            summary[p.name] = {"rows": len(tm_df), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 8) Advanced NFL Parquets: 10k-Sim Futures, 4th-Down Bot, DC Scheme DNA, WR Man/Zone, QB Pocket, Penalties
    adv_exports: list[tuple[str, str, str]] = [
        ("nfl_season_futures.parquet", "futures.parquet", "win_sb_pct"),
        ("nfl_coach_fourth_down.parquet", "fourth-down.parquet", "decision_wpa_per_season"),
        ("nfl_dc_scheme_dna.parquet", "dc-scheme.parquet", "man_pct"),
        ("nfl_wr_man_zone.parquet", "wr-scheme.parquet", "man_epa_tgt"),
        ("nfl_qb_coverage_shells.parquet", "qb-scheme.parquet", "epa_vs_blitz"),
        ("nfl_qb_pocket_sacks.parquet", "qb-pocket.parquet", "qb_pocket_pts_per_game"),
        ("nfl_player_penalties.parquet", "penalties.parquet", "pen_discipline_pts_per_game"),
    ]
    for src_fn, dst_fn, sort_col in adv_exports:
        adf = _read_opt(cache_dir, src_fn)
        if not adf.empty:
            if sort_col in adf.columns:
                adf = adf.sort_values(sort_col, ascending=False)
            adf_c = _downcast_for_browser(adf)
            p = out_dir / dst_fn
            adf_c.to_parquet(p, index=False, compression="snappy")
            summary[p.name] = {"rows": len(adf_c), "kb": round(p.stat().st_size / 1024.0, 1)}

    return summary


def _upload_one_r2_rest(
    session: requests.Session,
    account_id: str,
    token: str,
    fpath: pathlib.Path,
    fn: str,
    *,
    max_retries: int = 3,
    timeout: int = 30,
) -> tuple[str, str]:
    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/r2/buckets/{R2_BUCKET}/objects/{R2_PREFIX}/{fn}"
    )
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "Cache-Control": "public, max-age=300",
    }
    data = fpath.read_bytes()
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = session.put(url, headers=headers, data=data, timeout=timeout)
            if resp.status_code == 200:
                try:
                    body = resp.json()
                    if body.get("success") is True:
                        return fn, "OK"
                    last_err = f"HTTP 200 success=false: {resp.text[:160]}"
                except ValueError:
                    return fn, "OK"
            elif resp.status_code in (429, 500, 502, 503, 504):
                last_err = f"HTTP {resp.status_code}: {resp.text[:140]}"
            else:
                return fn, f"ERR (HTTP {resp.status_code}): {resp.text[:160]}"
        except requests.RequestException as exc:
            last_err = f"EXC: {str(exc)[:140]}"
        if attempt + 1 < max_retries:
            time.sleep(0.5 * (2 ** attempt))
    return fn, f"ERR ({last_err})"


def upload_to_r2(
    out_dir: pathlib.Path,
    filenames: list[str],
    *,
    max_workers: int = 8,
    use_wrangler: bool = False,
) -> dict[str, str]:
    token = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
    account_id = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
    if not token or not account_id:
        return {fn: "SKIPPED (missing CLOUDFLARE_API_TOKEN/CLOUDFLARE_ACCOUNT_ID)" for fn in filenames}

    if use_wrangler:
        results: dict[str, str] = {}
        for fn in filenames:
            fpath = out_dir / fn
            cmd = [
                "npx", "--yes", "wrangler@4", "r2", "object", "put",
                f"{R2_BUCKET}/{R2_PREFIX}/{fn}",
                "--file", str(fpath),
                "--content-type", "application/octet-stream",
                "--cache-control", "public, max-age=300",
                "--remote",
            ]
            cp = subprocess.run(cmd, capture_output=True, text=True, shell=True, timeout=60)
            results[fn] = "OK" if cp.returncode == 0 else f"ERR ({cp.returncode}): {(cp.stderr or cp.stdout).strip()[:160]}"
        return results

    workers = max(1, min(max_workers, len(filenames)))
    results = {}
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=workers + 2, pool_maxsize=workers + 2)
    session.mount("https://", adapter)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        fut_to_fn = {
            pool.submit(_upload_one_r2_rest, session, account_id, token, out_dir / fn, fn): fn
            for fn in filenames
        }
        try:
            for fut in as_completed(fut_to_fn, timeout=60.0):
                fn, status = fut.result(timeout=1.0)
                results[fn] = status
        except TimeoutError:
            for fut, fn in fut_to_fn.items():
                if fn not in results:
                    results[fn] = "ERR (upload pool timeout)"
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        session.close()
    # Preserve input filename ordering in returned dict
    return {fn: results[fn] for fn in filenames}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export compact NFL leaderboards & matches for inthegame.blog R2.")
    ap.add_argument("--upload-r2", action="store_true", help="Upload parquets to R2 bucket inthegame-data/nfl/.")
    ap.add_argument("--use-wrangler", action="store_true", help="Fall back to serial wrangler@4 CLI upload instead of parallel REST API.")
    ap.add_argument("--workers", type=int, default=8, help="Parallel REST upload workers (default 8).")
    args = ap.parse_args()
    t0 = time.perf_counter()
    summary = build_itg_r2_parquets()
    t_build = time.perf_counter() - t0
    print(f"=== EXPORTED COMPACT ITG R2 PARQUETS ({t_build:.2f}s) ===")
    for fn, meta in summary.items():
        print(f"  {fn:34s} | rows={meta['rows']:5d} | size={meta['kb']:6.1f} KB")
    if args.upload_r2:
        t_up0 = time.perf_counter()
        res = upload_to_r2(OUT_DIR, list(summary.keys()), max_workers=args.workers, use_wrangler=args.use_wrangler)
        t_up = time.perf_counter() - t_up0
        print(f"\n=== R2 UPLOAD RESULTS ({t_up:.2f}s, mode={'wrangler' if args.use_wrangler else 'rest-parallel'}) ===")
        for fn, status in res.items():
            print(f"  {fn:34s} -> {status}")


if __name__ == "__main__":
    main()
