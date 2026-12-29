"""Export compact, hyparquet-ready NFL leaderboards & upcoming match parquets for inthegame.blog R2.

Produces 5 clean, browser-friendly parquets (int32/float64 — zero BigInt int64 traps!) under
``C:/dev/local_odds_cache/nfl/itg_r2/``:
  - ``nfl_xrapm_ratings.parquet``      (22-Man Bayesian xRAPM v2 all-position ratings)
  - ``nfl_skill_players.parquet``      (Unified 13-table EB skill leaderboards: QB..K/P)
  - ``nfl_coaches_ratings.parquet``    (22-Player-controlled HC + OC + DC xRAPM)
  - ``nfl_referees_ratings.parquet``   (Strictly-causal EB Referee penalty profiles)
  - ``nfl_upcoming_matches.parquet``   (Match v6 + Open-Meteo forecast-parity predictions)

Pass ``--upload-r2`` (requires ``CLOUDFLARE_API_TOKEN`` & ``CLOUDFLARE_ACCOUNT_ID``) to push
directly to ``inthegame-data/nfl/`` via ``wrangler@4 r2 object put --remote``.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
from typing import Any

import numpy as np
import pandas as pd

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


def build_itg_r2_parquets(
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    out_dir: pathlib.Path = OUT_DIR,
) -> dict[str, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, Any]] = {}

    # 1) 22-Man Bayesian xRAPM v2
    xr = _read_opt(cache_dir, "nfl_xrapm_ratings.parquet")
    if not xr.empty:
        keep_xr = [
            c for c in (
                "player_id", "player_name", "position", "side", "last_team", "team",
                "last_season", "plays_eff", "xrapm_epv", "xrapm_pts_per_game",
                "xrapm_pass", "xrapm_rush", "spm_prior",
            )
            if c in xr.columns
        ]
        xr_c = _downcast_for_browser(xr[keep_xr].sort_values("xrapm_pts_per_game", ascending=False))
        p = out_dir / "nfl_xrapm_ratings.parquet"
        xr_c.to_parquet(p, index=False, compression="zstd")
        summary[p.name] = {"rows": len(xr_c), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 2) Unified All-Position EB Skill Leaderboards (11 player skill tables -> 1 tidy table!)
    skill_specs: list[tuple[str, str, str, str, str, str, str, str]] = [
        ("nfl_skill_ratings_qb_passing.parquet", "QB Passing", "QB", "db_eff", "qb_pass_pts_per_game", "CPOE %", "cpoe_pct", "qb_epa_per_db"),
        ("nfl_skill_ratings_wr_te_receiving.parquet", "WR/TE Receiving", "WR/TE", "tgt_eff", "rec_pts_per_game", "YAC OE", "yac_oe_per_rec", "wr_epa_per_tgt"),
        ("nfl_skill_ratings_rb_rushing.parquet", "RB Rushing", "RB", "carries_eff", "rb_pts_per_game", "RYOE/car", "ryoe_per_carry", "rb_epa_per_carry"),
        ("nfl_skill_ratings_ol_combined.parquet", "Offensive Line", "OL", "plays_eff", "ol_total_pts_per_game", "PassPro pts/g", "ol_passpro_pts_per_game", "ol_runblock_pts_per_game"),
        ("nfl_skill_ratings_def_passrush.parquet", "Pass Rush (EDGE/IDL)", "DL/EDGE", "plays_eff", "passrush_pts_per_game", "Sack/Hit OE", "disrupt_sh_oe_pct", "hurry_oe_pct"),
        ("nfl_skill_ratings_def_runstop.parquet", "Run Defense", "DEF", "plays_eff", "runstop_pts_per_game", "RYOE Allowed", "ryoe_allowed_per_run", "runstop_epa_per_run"),
        ("nfl_skill_ratings_lb_combined.parquet", "Off-Ball LB (3-Part)", "LB", "plays_eff", "lb_total_pts_per_game", "Coverage pts/g", "lb_cov_pts_per_game", "lb_run_pts_per_game"),
        ("nfl_skill_ratings_cb_coverage.parquet", "Cornerback Coverage", "CB", "plays_eff", "cb_total_pts_per_game", "Zone Cov pts/g", "cb_cov_pts_per_game", "cb_ballhawk_pts_per_game"),
        ("nfl_skill_ratings_saf_combined.parquet", "Safety (Cov + Run)", "SAF", "plays_eff", "saf_total_pts_per_game", "Zone Cov pts/g", "saf_cov_pts_per_game", "saf_run_pts_per_game"),
        ("nfl_skill_ratings_kickers.parquet", "Kickers (xFG)", "K", "kicks_eff", "fg_pts_oe_per_game", "FGOE %", "fgoe_pct", "avg_dist"),
        ("nfl_skill_ratings_punters.parquet", "Punters (xPunt)", "P", "punts_eff", "punt_pts_oe_per_game", "Net Yds OE", "net_yds_oe_per_punt", "avg_net_yds"),
    ]
    skill_frames: list[pd.DataFrame] = []
    for fname, cat, def_pos, vol_col, pts_col, m1_lbl, m1_col, m2_col in skill_specs:
        df = _read_opt(cache_dir, fname)
        if df.empty or pts_col not in df.columns:
            continue
        sub = pd.DataFrame({
            "category": cat,
            "player_id": df["player_id"].astype(str) if "player_id" in df.columns else "",
            "player_name": df["player_name"].astype(str) if "player_name" in df.columns else "",
            "position": df["position"].astype(str) if "position" in df.columns else def_pos,
            "last_team": df["last_team"].astype(str) if "last_team" in df.columns else (df["team"].astype(str) if "team" in df.columns else ""),
            "last_season": pd.to_numeric(df["last_season"], errors="coerce").fillna(2025).astype("int32") if "last_season" in df.columns else np.int32(2025),
            "volume_eff": pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0) if vol_col in df.columns else 0.0,
            "pts_per_game": pd.to_numeric(df[pts_col], errors="coerce").fillna(0.0),
            "metric_1_label": m1_lbl,
            "metric_1_val": pd.to_numeric(df[m1_col], errors="coerce") if m1_col in df.columns else np.nan,
            "metric_2_label": m2_col,
            "metric_2_val": pd.to_numeric(df[m2_col], errors="coerce") if m2_col in df.columns else np.nan,
        })
        skill_frames.append(sub)

    if skill_frames:
        sk_all = _downcast_for_browser(
            pd.concat(skill_frames, ignore_index=True).sort_values(["category", "pts_per_game"], ascending=[True, False])
        )
        p = out_dir / "nfl_skill_players.parquet"
        sk_all.to_parquet(p, index=False, compression="zstd")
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
        p = out_dir / "nfl_coaches_ratings.parquet"
        co_all.to_parquet(p, index=False, compression="zstd")
        summary[p.name] = {"rows": len(co_all), "kb": round(p.stat().st_size / 1024.0, 1)}

    # 4) Referee EB Profiles
    rf = _read_opt(cache_dir, "nfl_skill_ratings_referees.parquet")
    if not rf.empty:
        rf_c = _downcast_for_browser(rf.sort_values("ref_pen_yds_delta", ascending=False))
        p = out_dir / "nfl_referees_ratings.parquet"
        rf_c.to_parquet(p, index=False, compression="zstd")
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
            p = out_dir / "nfl_upcoming_matches.parquet"
            um_df.to_parquet(p, index=False, compression="zstd")
            summary[p.name] = {"rows": len(um_df), "kb": round(p.stat().st_size / 1024.0, 1)}

    return summary


def upload_to_r2(out_dir: pathlib.Path, filenames: list[str]) -> dict[str, str]:
    results: dict[str, str] = {}
    if not os.environ.get("CLOUDFLARE_API_TOKEN") or not os.environ.get("CLOUDFLARE_ACCOUNT_ID"):
        return {fn: "SKIPPED (missing CLOUDFLARE_API_TOKEN/CLOUDFLARE_ACCOUNT_ID)" for fn in filenames}
    for fn in filenames:
        fpath = out_dir / fn
        cmd = [
            "npx", "--yes", "wrangler@4", "r2", "object", "put",
            f"{R2_BUCKET}/{R2_PREFIX}/{fn}",
            "--file", str(fpath),
            "--content-type", "application/octet-stream",
            "--remote",
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, shell=True)
        results[fn] = "OK" if cp.returncode == 0 else f"ERR ({cp.returncode}): {(cp.stderr or cp.stdout).strip()[:160]}"
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Export compact NFL leaderboards & matches for inthegame.blog R2.")
    ap.add_argument("--upload-r2", action="store_true", help="Upload parquets to R2 bucket inthegame-data/nfl/.")
    args = ap.parse_args()
    summary = build_itg_r2_parquets()
    print("=== EXPORTED COMPACT ITG R2 PARQUETS ===")
    for fn, meta in summary.items():
        print(f"  {fn:34s} | rows={meta['rows']:5d} | size={meta['kb']:6.1f} KB")
    if args.upload_r2:
        res = upload_to_r2(OUT_DIR, list(summary.keys()))
        print("\n=== R2 UPLOAD RESULTS ===")
        for fn, status in res.items():
            print(f"  {fn:34s} -> {status}")


if __name__ == "__main__":
    main()
