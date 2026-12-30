"""Free nflverse-data parquet ingestion and PBP distillation for gridironverse.

All downloaded parquets and distilled aggregates live out of git under
``C:/dev/local_odds_cache/nfl`` (or a caller-provided ``cache_dir``).
"""
from __future__ import annotations

import pathlib
from typing import Any, Iterable

import numpy as np
import pandas as pd
import requests

NFL_CACHE_DIR = pathlib.Path(r"C:\dev\local_odds_cache\nfl")
NFLVERSE_BASE = "https://github.com/nflverse/nflverse-data/releases/download"
DEFAULT_SEASONS: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026)

PBP_REQUIRED_COLS: tuple[str, ...] = (
    "game_id", "season", "week", "season_type", "posteam", "defteam", "play_type",
    "epa", "wp", "qtr", "down", "ydstogo", "yardline_100", "yards_gained",
    "pass_attempt", "rush_attempt", "complete_pass", "incomplete_pass",
    "sack", "qb_scramble", "qb_dropback", "qb_hit", "interception",
    "fumble", "fumble_lost", "touchdown", "pass_touchdown", "rush_touchdown",
    "first_down", "third_down_converted", "third_down_failed",
    "penalty", "penalty_yards", "air_yards", "yards_after_catch", "pass_oe",
    "xpass", "success", "drive", "fixed_drive", "game_seconds_remaining",
    "passer_player_id", "rusher_player_id", "receiver_player_id",
    "special_teams_play", "sp",
)


def _download_parquet(url: str, dest: pathlib.Path, *, force: bool = False, timeout: int = 90) -> pathlib.Path | None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force and dest.stat().st_size > 1024:
        return dest
    r = requests.get(url, timeout=timeout, allow_redirects=True)
    if r.status_code != 200 or len(r.content) < 512:
        return None
    tmp = dest.with_suffix(".parquet.tmp")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def sync_nflverse_data(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    *,
    force: bool = False,
    refresh_latest: bool = False,
    include_pbp: bool = True,
    include_extras: bool = True,
) -> dict[str, pathlib.Path]:
    """Download games, weekly player stats, snap counts, injuries, players, NGS, depth charts, and PBP.

    When ``refresh_latest=True``, re-downloads ``games.parquet``, ``players.parquet``, ``ngs_*``,
    and the most recent season in ``seasons`` while preserving cached historical season parquets
    and rebuilding all multi-season combined tables.
    """
    out: dict[str, pathlib.Path] = {}
    seasons_list = sorted({int(s) for s in seasons})
    latest_season = max(seasons_list) if seasons_list else max(DEFAULT_SEASONS)
    force_global = bool(force or refresh_latest)

    def _force_yr(yr: int) -> bool:
        return bool(force or (refresh_latest and yr == latest_season))

    g_path = _download_parquet(
        f"{NFLVERSE_BASE}/schedules/games.parquet",
        cache_dir / "games.parquet",
        force=force_global,
    )
    if g_path:
        out["games"] = g_path

    # Weekly player stats
    ps_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/stats_player/stats_player_week_{yr}.parquet",
            cache_dir / f"stats_player_week_{yr}.parquet",
            force=_force_yr(yr),
        )
        if p is not None:
            ps_frames.append(pd.read_parquet(p))
    if ps_frames:
        ps_all = pd.concat(ps_frames, ignore_index=True)
        dest_ps = cache_dir / "nfl_player_week_all.parquet"
        ps_all.to_parquet(dest_ps, index=False)
        out["player_week"] = dest_ps

    # Snap counts
    sc_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/snap_counts/snap_counts_new_{yr}.parquet",
            cache_dir / f"snap_counts_{yr}.parquet",
            force=_force_yr(yr),
        )
        if p is None:
            p = _download_parquet(
                f"{NFLVERSE_BASE}/snap_counts/snap_counts_{yr}.parquet",
                cache_dir / f"snap_counts_{yr}.parquet",
                force=_force_yr(yr),
            )
        if p is not None:
            sc_frames.append(pd.read_parquet(p))
    if sc_frames:
        sc_all = pd.concat(sc_frames, ignore_index=True)
        dest_sc = cache_dir / "nfl_snap_counts_all.parquet"
        sc_all.to_parquet(dest_sc, index=False)
        out["snap_counts"] = dest_sc

    # Injuries
    inj_frames: list[pd.DataFrame] = []
    for yr in seasons_list:
        p = _download_parquet(
            f"{NFLVERSE_BASE}/injuries/injuries_{yr}.parquet",
            cache_dir / f"injuries_{yr}.parquet",
            force=_force_yr(yr),
        )
        if p is not None:
            inj_frames.append(pd.read_parquet(p))
    if inj_frames:
        inj_all = pd.concat(inj_frames, ignore_index=True)
        dest_inj = cache_dir / "nfl_injuries_all.parquet"
        inj_all.to_parquet(dest_inj, index=False)
        out["injuries"] = dest_inj

    if include_extras:
        pl_path = _download_parquet(
            f"{NFLVERSE_BASE}/players/players.parquet",
            cache_dir / "players.parquet",
            force=force_global,
        )
        if pl_path:
            out["players"] = pl_path

        for kind in ("passing", "rushing", "receiving"):
            np_path = _download_parquet(
                f"{NFLVERSE_BASE}/nextgen_stats/ngs_{kind}.parquet",
                cache_dir / f"ngs_{kind}.parquet",
                force=force_global,
            )
            if np_path:
                out[f"ngs_{kind}"] = np_path

        dc_frames: list[pd.DataFrame] = []
        for yr in seasons_list:
            p = _download_parquet(
                f"{NFLVERSE_BASE}/depth_charts/depth_charts_{yr}.parquet",
                cache_dir / f"depth_charts_{yr}.parquet",
                force=_force_yr(yr),
            )
            if p is not None:
                dc_frames.append(pd.read_parquet(p))
        if dc_frames:
            dc_all = pd.concat(dc_frames, ignore_index=True)
            dest_dc = cache_dir / "nfl_depth_charts_all.parquet"
            dc_all.to_parquet(dest_dc, index=False)
            out["depth_charts"] = dest_dc

    if include_pbp:
        pbp_paths: list[pathlib.Path] = []
        for yr in seasons_list:
            p = _download_parquet(
                f"{NFLVERSE_BASE}/pbp/play_by_play_{yr}.parquet",
                cache_dir / f"play_by_play_{yr}.parquet",
                force=_force_yr(yr),
                timeout=120,
            )
            if p is not None:
                pbp_paths.append(p)
        if pbp_paths:
            out["pbp_count"] = pbp_paths[-1]

        part_paths: list[pathlib.Path] = []
        for yr in seasons_list:
            p = _download_parquet(
                f"{NFLVERSE_BASE}/pbp_participation/pbp_participation_{yr}.parquet",
                cache_dir / f"pbp_participation_{yr}.parquet",
                force=_force_yr(yr),
                timeout=90,
            )
            if p is not None:
                part_paths.append(p)
        if part_paths:
            out["pbp_participation_latest"] = part_paths[-1]

    return out


def _read_pbp_columns(path: pathlib.Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    avail = set(pq.read_schema(path).names)
    cols = [c for c in PBP_REQUIRED_COLS if c in avail]
    return pd.read_parquet(path, columns=cols)


def distill_pbp_aggregates(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Distill raw play-by-play parquets into fast team-game and player-game causal summary tables.

    Produces:
      - ``nfl_pbp_team_game.parquet``: per-(game_id, team) offense & defense EPA/play, garbage-time-filtered
        EPA/play, pass/rush EPA splits, success rate, explosive play rate, PROE, neutral pass rate,
        pace (plays & sec/play), sack rate, turnover luck, red-zone trips & TD rate, special teams EPA.
      - ``nfl_pbp_player_game.parquet``: per-(game_id, player_id) red-zone (<=20), inside-10 (<=10),
        and goal-line (<=5) carries, targets, pass attempts, TDs, deep targets (air_yards >= 15),
        scrambles, designed rushes, and team red-zone denominators for causal share calculation.
    """
    team_parts: list[pd.DataFrame] = []
    player_parts: list[pd.DataFrame] = []

    for yr in sorted({int(s) for s in seasons}):
        p = cache_dir / f"play_by_play_{yr}.parquet"
        if not p.exists():
            continue
        pbp = _read_pbp_columns(p)
        if pbp.empty:
            continue

        for col in (
            "epa", "wp", "qtr", "yardline_100", "yards_gained", "pass_attempt", "rush_attempt",
            "complete_pass", "sack", "qb_scramble", "qb_dropback", "qb_hit", "interception",
            "fumble", "fumble_lost", "touchdown", "pass_touchdown", "rush_touchdown",
            "first_down", "third_down_converted", "third_down_failed", "penalty",
            "penalty_yards", "air_yards", "yards_after_catch", "pass_oe", "xpass", "success",
            "game_seconds_remaining", "special_teams_play",
        ):
            if col not in pbp.columns:
                pbp[col] = np.nan
            else:
                pbp[col] = pd.to_numeric(pbp[col], errors="coerce")

        # --- 1) Team-game offense & defense aggregates ---
        scrim = pbp[
            pbp["posteam"].notna()
            & pbp["defteam"].notna()
            & pbp["play_type"].isin(["pass", "run"])
        ].copy()

        scrim["is_pass"] = (scrim["play_type"] == "pass").astype(float)
        scrim["is_run"] = (scrim["play_type"] == "run").astype(float)
        scrim["is_non_garbage"] = (
            (scrim["wp"].between(0.05, 0.95)) | (scrim["qtr"] <= 3)
        ).astype(float)
        scrim["is_neutral"] = (
            scrim["wp"].between(0.20, 0.80) & (scrim["qtr"] <= 3) & (scrim["down"].isin([1, 2, 3]))
        ).astype(float)
        scrim["is_explosive"] = (
            ((scrim["is_pass"] > 0.5) & (scrim["yards_gained"] >= 15))
            | ((scrim["is_run"] > 0.5) & (scrim["yards_gained"] >= 10))
        ).astype(float)
        scrim["is_rz"] = (scrim["yardline_100"] <= 20).astype(float)
        scrim["is_i10"] = (scrim["yardline_100"] <= 10).astype(float)
        scrim["is_gl"] = (scrim["yardline_100"] <= 5).astype(float)
        scrim["epa_clean"] = scrim["epa"].fillna(0.0)
        scrim["pass_epa"] = np.where(scrim["is_pass"] > 0.5, scrim["epa_clean"], np.nan)
        scrim["rush_epa"] = np.where(scrim["is_run"] > 0.5, scrim["epa_clean"], np.nan)
        scrim["ng_epa"] = np.where(scrim["is_non_garbage"] > 0.5, scrim["epa_clean"], np.nan)
        scrim["ng_pass_epa"] = np.where(
            (scrim["is_non_garbage"] > 0.5) & (scrim["is_pass"] > 0.5), scrim["epa_clean"], np.nan
        )
        scrim["ng_rush_epa"] = np.where(
            (scrim["is_non_garbage"] > 0.5) & (scrim["is_run"] > 0.5), scrim["epa_clean"], np.nan
        )
        scrim["neutral_pass"] = np.where(scrim["is_neutral"] > 0.5, scrim["is_pass"], np.nan)
        scrim["off_td"] = ((scrim["pass_touchdown"] == 1) | (scrim["rush_touchdown"] == 1)).astype(float)

        # Seconds per play (positive diffs within same drive & game)
        if "game_seconds_remaining" in scrim.columns and "fixed_drive" in scrim.columns:
            scrim["sec_elapsed"] = -scrim.groupby(["game_id", "fixed_drive"])["game_seconds_remaining"].diff()
            scrim["sec_elapsed"] = scrim["sec_elapsed"].where(scrim["sec_elapsed"].between(5.0, 55.0))
        else:
            scrim["sec_elapsed"] = np.nan

        # Red-zone drives per (game_id, posteam)
        rz_drives = (
            scrim[scrim["is_rz"] > 0.5]
            .groupby(["game_id", "posteam"], as_index=False)
            .agg(
                rz_trips=("fixed_drive", "nunique") if "fixed_drive" in scrim.columns else ("is_rz", "sum"),
                rz_tds=("off_td", "sum"),
                rz_plays=("is_rz", "sum"),
                rz_pass_plays=("is_pass", "sum"),
                rz_run_plays=("is_run", "sum"),
            )
        )

        off = scrim.groupby(["game_id", "season", "week", "posteam"], as_index=False).agg(
            off_plays=("epa_clean", "size"),
            off_epa_play=("epa_clean", "mean"),
            off_ng_epa_play=("ng_epa", "mean"),
            off_pass_epa=("pass_epa", "mean"),
            off_rush_epa=("rush_epa", "mean"),
            off_ng_pass_epa=("ng_pass_epa", "mean"),
            off_ng_rush_epa=("ng_rush_epa", "mean"),
            off_success_rate=("success", "mean"),
            off_explosive_rate=("is_explosive", "mean"),
            off_proe=("pass_oe", "mean"),
            off_neutral_pass_rate=("neutral_pass", "mean"),
            off_pass_rate=("is_pass", "mean"),
            off_sec_per_play=("sec_elapsed", "mean"),
            off_dropbacks=("qb_dropback", "sum"),
            off_sacks=("sack", "sum"),
            off_qb_hits=("qb_hit", "sum"),
            off_ints=("interception", "sum"),
            off_fumbles=("fumble", "sum"),
            off_fumbles_lost=("fumble_lost", "sum"),
            off_3d_conv=("third_down_converted", "sum"),
            off_3d_fail=("third_down_failed", "sum"),
            off_air_yards_mean=("air_yards", "mean"),
            off_yac_mean=("yards_after_catch", "mean"),
            off_tds=("off_td", "sum"),
        )
        off = off.merge(rz_drives, on=["game_id", "posteam"], how="left")
        for c in ("rz_trips", "rz_tds", "rz_plays", "rz_pass_plays", "rz_run_plays"):
            off[c] = off[c].fillna(0.0)
        off["off_sack_rate"] = off["off_sacks"] / np.maximum(1.0, off["off_dropbacks"])
        off["off_3d_rate"] = off["off_3d_conv"] / np.maximum(1.0, off["off_3d_conv"] + off["off_3d_fail"])
        off["off_rz_td_rate"] = np.where(off["rz_trips"] > 0, off["rz_tds"] / off["rz_trips"], np.nan)
        off = off.rename(columns={"posteam": "team"})

        # Defense allowed (same scrimmage plays grouped by defteam)
        defn = scrim.groupby(["game_id", "defteam"], as_index=False).agg(
            def_plays=("epa_clean", "size"),
            def_epa_play=("epa_clean", "mean"),
            def_ng_epa_play=("ng_epa", "mean"),
            def_pass_epa=("pass_epa", "mean"),
            def_rush_epa=("rush_epa", "mean"),
            def_ng_pass_epa=("ng_pass_epa", "mean"),
            def_ng_rush_epa=("ng_rush_epa", "mean"),
            def_success_rate=("success", "mean"),
            def_explosive_rate=("is_explosive", "mean"),
            def_dropbacks=("qb_dropback", "sum"),
            def_sacks=("sack", "sum"),
            def_qb_hits=("qb_hit", "sum"),
            def_ints=("interception", "sum"),
            def_fumbles_forced=("fumble", "sum"),
            def_fumbles_rec=("fumble_lost", "sum"),
            def_tds_allowed=("off_td", "sum"),
        )
        defn["def_sack_rate"] = defn["def_sacks"] / np.maximum(1.0, defn["def_dropbacks"])
        defn = defn.rename(columns={"defteam": "team"})

        # Special teams EPA per (game_id, team)
        st = pbp[
            pbp["posteam"].notna()
            & pbp["play_type"].isin(["punt", "kickoff", "field_goal", "extra_point"])
        ]
        st_off = st.groupby(["game_id", "posteam"], as_index=False)["epa"].sum().rename(
            columns={"posteam": "team", "epa": "st_epa_for"}
        )
        st_def = st.groupby(["game_id", "defteam"], as_index=False)["epa"].sum().rename(
            columns={"defteam": "team", "epa": "st_epa_against"}
        )

        # Penalties per (game_id, team)
        pen = pbp[pbp["penalty"] == 1]
        pen_g = pen.groupby(["game_id", "posteam"], as_index=False)["penalty_yards"].sum().rename(
            columns={"posteam": "team", "penalty_yards": "off_pen_yards"}
        )

        tg = off.merge(defn, on=["game_id", "team"], how="outer")
        tg = tg.merge(st_off, on=["game_id", "team"], how="left").merge(st_def, on=["game_id", "team"], how="left")
        tg = tg.merge(pen_g, on=["game_id", "team"], how="left")
        tg["st_epa_net"] = tg["st_epa_for"].fillna(0.0) - tg["st_epa_against"].fillna(0.0)
        tg["off_pen_yards"] = tg["off_pen_yards"].fillna(0.0)
        team_parts.append(tg)

        # --- 2) Player-game red-zone, inside-10, goal-line, deep targets, scrambles ---
        # Team RZ/I10/GL denominators
        pass_plays = scrim[scrim["pass_attempt"] == 1].copy()
        rush_plays = scrim[scrim["rush_attempt"] == 1].copy()

        tm_rz_pass = pass_plays.groupby(["game_id", "posteam"], as_index=False).agg(
            tm_rz_targets=("is_rz", "sum"),
            tm_i10_targets=("is_i10", "sum"),
            tm_gl_targets=("is_gl", "sum"),
            tm_total_targets=("pass_attempt", "sum"),
        ).rename(columns={"posteam": "team"})
        tm_rz_rush = rush_plays.groupby(["game_id", "posteam"], as_index=False).agg(
            tm_rz_carries=("is_rz", "sum"),
            tm_i10_carries=("is_i10", "sum"),
            tm_gl_carries=("is_gl", "sum"),
            tm_total_carries=("rush_attempt", "sum"),
        ).rename(columns={"posteam": "team"})
        tm_den = tm_rz_pass.merge(tm_rz_rush, on=["game_id", "team"], how="outer").fillna(0.0)

        # Receiver PBP stats
        rec_p = pass_plays[pass_plays["receiver_player_id"].notna()].copy()
        rec_p["is_deep"] = (rec_p["air_yards"] >= 15).astype(float)
        rec_p["is_short"] = (rec_p["air_yards"] <= 5).astype(float)
        rec_p["rz_td"] = ((rec_p["is_rz"] > 0.5) & (rec_p["pass_touchdown"] == 1)).astype(float)
        rec_g = rec_p.groupby(["game_id", "season", "week", "posteam", "receiver_player_id"], as_index=False).agg(
            pbp_targets=("pass_attempt", "sum"),
            rz_targets=("is_rz", "sum"),
            i10_targets=("is_i10", "sum"),
            gl_targets=("is_gl", "sum"),
            rz_rec_tds=("rz_td", "sum"),
            deep_targets=("is_deep", "sum"),
            short_targets=("is_short", "sum"),
            rec_adot=("air_yards", "mean"),
        ).rename(columns={"posteam": "team", "receiver_player_id": "player_id"})

        # Rusher PBP stats
        rush_p = rush_plays[rush_plays["rusher_player_id"].notna()].copy()
        rush_p["is_designed"] = (rush_p["qb_scramble"].fillna(0.0) == 0).astype(float)
        rush_p["rz_td"] = ((rush_p["is_rz"] > 0.5) & (rush_p["rush_touchdown"] == 1)).astype(float)
        rush_g = rush_p.groupby(["game_id", "season", "week", "posteam", "rusher_player_id"], as_index=False).agg(
            pbp_carries=("rush_attempt", "sum"),
            rz_carries=("is_rz", "sum"),
            i10_carries=("is_i10", "sum"),
            gl_carries=("is_gl", "sum"),
            rz_rush_tds=("rz_td", "sum"),
            qb_scrambles=("qb_scramble", "sum"),
            designed_carries=("is_designed", "sum"),
        ).rename(columns={"posteam": "team", "rusher_player_id": "player_id"})

        # Passer PBP stats (dropbacks, RZ pass attempts, deep attempts, scramble yards)
        pass_p = scrim[scrim["passer_player_id"].notna()].copy()
        pass_p["is_deep"] = (pass_p["air_yards"] >= 15).astype(float)
        pass_g = pass_p.groupby(["game_id", "season", "week", "posteam", "passer_player_id"], as_index=False).agg(
            pbp_dropbacks=("qb_dropback", "sum"),
            rz_pass_att=("is_rz", "sum"),
            i10_pass_att=("is_i10", "sum"),
            deep_pass_att=("is_deep", "sum"),
            pass_adot=("air_yards", "mean"),
        ).rename(columns={"posteam": "team", "passer_player_id": "player_id"})

        pg = rec_g.merge(rush_g, on=["game_id", "season", "week", "team", "player_id"], how="outer")
        pg = pg.merge(pass_g, on=["game_id", "season", "week", "team", "player_id"], how="outer")
        pg = pg.merge(tm_den, on=["game_id", "team"], how="left")
        zero_cols = [
            "pbp_targets", "rz_targets", "i10_targets", "gl_targets", "rz_rec_tds",
            "deep_targets", "short_targets", "pbp_carries", "rz_carries", "i10_carries",
            "gl_carries", "rz_rush_tds", "qb_scrambles", "designed_carries",
            "pbp_dropbacks", "rz_pass_att", "i10_pass_att", "deep_pass_att",
            "tm_rz_targets", "tm_i10_targets", "tm_gl_targets", "tm_total_targets",
            "tm_rz_carries", "tm_i10_carries", "tm_gl_carries", "tm_total_carries",
        ]
        for c in zero_cols:
            if c in pg.columns:
                pg[c] = pg[c].fillna(0.0)
        pg["rz_touch_share"] = (pg["rz_targets"] + pg["rz_carries"]) / np.maximum(
            1.0, pg["tm_rz_targets"] + pg["tm_rz_carries"]
        )
        pg["i10_touch_share"] = (pg["i10_targets"] + pg["i10_carries"]) / np.maximum(
            1.0, pg["tm_i10_targets"] + pg["tm_i10_carries"]
        )
        pg["gl_touch_share"] = (pg["gl_targets"] + pg["gl_carries"]) / np.maximum(
            1.0, pg["tm_gl_targets"] + pg["tm_gl_carries"]
        )
        pg["rz_target_share"] = pg["rz_targets"] / np.maximum(1.0, pg["tm_rz_targets"])
        pg["rz_carry_share"] = pg["rz_carries"] / np.maximum(1.0, pg["tm_rz_carries"])
        player_parts.append(pg)

    tg_all = pd.concat(team_parts, ignore_index=True) if team_parts else pd.DataFrame()
    pg_all = pd.concat(player_parts, ignore_index=True) if player_parts else pd.DataFrame()
    tg_path = cache_dir / "nfl_pbp_team_game.parquet"
    pg_path = cache_dir / "nfl_pbp_player_game.parquet"
    tg_all.to_parquet(tg_path, index=False)
    pg_all.to_parquet(pg_path, index=False)
    return tg_path, pg_path


_TEAM_WIKI_NAMES: dict[str, Any] = {
    "ARI": lambda y: "Arizona Cardinals",
    "ATL": lambda y: "Atlanta Falcons",
    "BAL": lambda y: "Baltimore Ravens",
    "BUF": lambda y: "Buffalo Bills",
    "CAR": lambda y: "Carolina Panthers",
    "CHI": lambda y: "Chicago Bears",
    "CIN": lambda y: "Cincinnati Bengals",
    "CLE": lambda y: "Cleveland Browns",
    "DAL": lambda y: "Dallas Cowboys",
    "DEN": lambda y: "Denver Broncos",
    "DET": lambda y: "Detroit Lions",
    "GB":  lambda y: "Green Bay Packers",
    "HOU": lambda y: "Houston Texans",
    "IND": lambda y: "Indianapolis Colts",
    "JAX": lambda y: "Jacksonville Jaguars",
    "KC":  lambda y: "Kansas City Chiefs",
    "LA":  lambda y: "Los Angeles Rams",
    "LAC": lambda y: "Los Angeles Chargers",
    "LV":  lambda y: "Oakland Raiders" if y <= 2019 else "Las Vegas Raiders",
    "MIA": lambda y: "Miami Dolphins",
    "MIN": lambda y: "Minnesota Vikings",
    "NE":  lambda y: "New England Patriots",
    "NO":  lambda y: "New Orleans Saints",
    "NYG": lambda y: "New York Giants",
    "NYJ": lambda y: "New York Jets",
    "PHI": lambda y: "Philadelphia Eagles",
    "PIT": lambda y: "Pittsburgh Steelers",
    "SEA": lambda y: "Seattle Seahawks",
    "SF":  lambda y: "San Francisco 49ers",
    "TB":  lambda y: "Tampa Bay Buccaneers",
    "TEN": lambda y: "Tennessee Titans",
    "WAS": lambda y: "Washington Redskins" if y <= 2019 else ("Washington Football Team" if y <= 2021 else "Washington Commanders"),
}

_COACH_ALIASES: dict[str, str] = {
    "Zachary Orr": "Zach Orr",
    "Kevin OConnell": "Kevin O'Connell",
    "Bill OBrien": "Bill O'Brien",
}


def _clean_wiki_coach(raw: str) -> str:
    import re

    if not raw:
        return ""
    s = re.sub(r"<ref[^>]*>.*?</ref>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    s = re.sub(r"<ref[^/>]*/\s*>", "", s, flags=re.IGNORECASE)
    s = re.sub(r"<!--.*?-->", "", s, flags=re.DOTALL)
    s = re.sub(r"\{\{\s*(?:ubl|unbulleted list|plainlist|hlist|flatlist)\s*\|", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\{\{[^}]*\}\}", "", s)
    s = re.sub(r"\}\}", "", s)
    s = re.sub(r"<br\s*/?>", " | ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[\[[^|\]]+\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"'{2,}", "", s)  # strip wiki bold/italic while keeping apostrophes like O'Connell
    for tok in re.split(r"[|\n;]+", s):
        t = re.sub(r"\([^)]*\)", "", tok).split("(")[0]
        t = re.sub(
            r"\b(?:interim|de facto|co-coordinator|co-offensive|co-defensive|weeks?\s*\d+.*|through\s+week.*|fired.*|resigned.*)\b",
            "", t, flags=re.IGNORECASE,
        )
        t = re.sub(r"[\"•*]", "", t).strip(" ,;-–—:/")
        if t and t.lower() not in ("none", "vacant", "n/a", "tbd", "open", ""):
            return _COACH_ALIASES.get(t, t)
    return ""


def _extract_wiki_coach_field(wikitext: str, infobox_keys: tuple[str, ...], staff_pat: str) -> str:
    import re

    m_st = re.search(rf"^\*+\s*(?:''+)?{staff_pat}(?:''+)?\s*[–—:\-]\s*(.+)$", wikitext, flags=re.IGNORECASE | re.MULTILINE)
    if m_st:
        val = _clean_wiki_coach(m_st.group(1))
        if val:
            return val
    for fn in infobox_keys:
        m = re.search(rf"^\|\s*{fn}\s*=\s*(.*?)(?=\n\s*\||\n\s*\}}\}}|\Z)", wikitext, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
        if m:
            val = _clean_wiki_coach(m.group(1))
            if val:
                return val
    return ""


def sync_nfl_coordinators(
    seasons: Iterable[int] = DEFAULT_SEASONS,
    cache_dir: pathlib.Path = NFL_CACHE_DIR,
    *,
    force: bool = False,
) -> pathlib.Path:
    """Fetch & cache verified NFL ``(season, team, hc, oc, dc)`` table via batched Wikipedia public API."""
    import time

    dest = cache_dir / "nfl_coordinators_all.parquet"
    if dest.exists() and not force and dest.stat().st_size > 1024:
        return dest

    title_to_meta: dict[str, tuple[int, str]] = {}
    all_titles: list[str] = []
    for yr in sorted({int(s) for s in seasons}):
        for tm, fn in _TEAM_WIKI_NAMES.items():
            title = f"{yr} {fn(yr)} season"
            title_to_meta[title] = (yr, tm)
            all_titles.append(title)

    rows: list[dict[str, Any]] = []
    hdrs = {"User-Agent": "gridironverse-research/1.0 (https://github.com/peteowen1/gridironverse)"}
    for i in range(0, len(all_titles), 20):
        batch = all_titles[i : i + 20]
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query", "prop": "revisions", "rvprop": "content",
                "rvslots": "main", "format": "json", "titles": "|".join(batch),
            },
            headers=hdrs,
            timeout=25,
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for pg in pages.values():
            title = pg.get("title", "")
            if title not in title_to_meta:
                continue
            yr, tm = title_to_meta[title]
            revs = pg.get("revisions", [])
            txt = revs[0].get("slots", {}).get("main", {}).get("*", "") if revs else ""
            hc = _extract_wiki_coach_field(txt, ("coach", "head_coach"), r"Head coach")
            oc = _extract_wiki_coach_field(txt, ("off_coach", "offensive_coordinator"), r"(?:Co-)?Offensive coordinator")
            dc = _extract_wiki_coach_field(txt, ("def_coach", "defensive_coordinator"), r"(?:Co-)?Defensive coordinator")
            rows.append({"season": yr, "team": tm, "hc": hc, "oc": oc, "dc": dc})
        time.sleep(0.15)

    df = pd.DataFrame(rows).sort_values(["season", "team"]).reset_index(drop=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest, index=False)
    return dest


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Sync nflverse parquets and distill PBP aggregates.")
    ap.add_argument("--no-download", action="store_true", help="Skip network downloads and only distill local PBP.")
    ap.add_argument("--no-distill", action="store_true", help="Only download parquets without running PBP distillation.")
    ap.add_argument("--force", action="store_true", help="Force re-download of existing cached parquets.")
    args = ap.parse_args()

    if not args.no_download:
        res = sync_nflverse_data(force=args.force)
        for k, p in res.items():
            print(f"SYNCED {k:14s}: {p} ({p.stat().st_size:,} bytes)")
    if not args.no_distill:
        tg_p, pg_p = distill_pbp_aggregates()
        print(f"DISTILLED team_game  : {pd.read_parquet(tg_p).shape} -> {tg_p}")
        print(f"DISTILLED player_game: {pd.read_parquet(pg_p).shape} -> {pg_p}")
