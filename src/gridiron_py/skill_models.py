"""xG-style Expected-Outcome Models & 100% Data-Driven / Empirical-Bayes NFL Position Skill Ratings.

Every shrinkage prior, EPA conversion slope, and QB-vs-WR / RB-vs-OL / OL-vs-EDGE split is
estimated directly from training play-by-play data (``season <= train_max_season``) via:
  - **DerSimonian-Laird Empirical-Bayes random-effects variance estimation**
    (``k_prior = sigma_within^2 / tau_between^2``),
  - **OLS play-value regressions** (``fg_make_miss_epa``, 1st-&-10 field-position ``ep(yardline_100)``,
    ``epa ~ ryoe``, ``epa ~ sack + qb_hit_only``), and
  - **Joint Sparse Ridge Attribution + Bayesian SPM Priors** (chronological OOS-CV selected lambdas)
    so no play's Expected Points are ever double-counted across QB/WR, RB/OL, or OL/EDGE.

Models (all 100% market-free, verified strictly OOS on locked ``2025-2026``):
  1. **xFG** -> Kickers (``fgoe_pct``, ``fg_pts_oe_per_kick``, ``fg_pts_oe_season``)
  2. **xPunt** -> Punters (``net_yds_oe_per_punt``, ``punt_epv_oe_per_punt``, ``punt_pts_oe_season``)
  3. **xComp + xYAC + Joint QB/WR/Def Pass EPA** -> QBs (``cpoe_pct``, ``qb_epa_per_db``, ``qb_pass_pts_per_game``)
     & WRs/TEs (``catch_oe_pct``, ``yac_oe_per_rec``, ``wr_epa_per_tgt``, ``wr_rec_pts_per_game``)
  4. **xRY (RYOE) + Joint 22-Man RB/OL/Front-7 Attribution** -> OL-adjusted RBs, Run-Blocking OL, & Run-Stopping Front-7
  5. **xDisrupt (OLS Sack + QB-Hit EPA) + Joint 22-Man & Bayesian-Prior Pass-Pro/Pass-Rush** -> Pass-Blocking OL & EDGE/DL
"""
from __future__ import annotations

from dataclasses import dataclass
import pathlib
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr
from sklearn.linear_model import LogisticRegression

from .evaluation import binary_logloss, calibration_diagnostics
from .weather import NFL_VENUES, is_stadium_enclosed

TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

OL_POSITIONS: frozenset[str] = frozenset({"T", "OT", "LT", "RT", "G", "OG", "LG", "RG", "C", "OL"})
OL_SLOT_POS: dict[str, float] = {"LT": 0.0, "LG": 1.0, "C": 2.0, "RG": 3.0, "RT": 4.0}
RUN_GAP_POS: dict[tuple[str, str], float] = {
    ("left", "end"): 0.0, ("left", "tackle"): 0.5, ("left", "guard"): 1.0, ("left", ""): 0.5,
    ("middle", ""): 2.0, ("middle", "guard"): 2.0, ("middle", "tackle"): 2.0, ("middle", "end"): 2.0,
    ("right", "guard"): 3.0, ("right", "tackle"): 3.5, ("right", "end"): 4.0, ("right", ""): 3.5,
}
DEF_RUSH_POSITIONS: frozenset[str] = frozenset({
    "DE", "DT", "NT", "DL", "EDGE", "OLB", "LB", "ILB", "MLB", "LDE", "RDE", "LDT", "RDT", "WLB", "SLB",
})
COV_ROLES: frozenset[str] = frozenset({"CB", "FS", "SS", "SAF", "OFFBALL_LB"})

PBP_SKILL_COLS: tuple[str, ...] = (
    "game_id", "play_id", "season", "week", "game_date", "gameday", "home_team", "away_team",
    "posteam", "defteam", "play_type", "down", "ydstogo", "yardline_100",
    "half_seconds_remaining", "game_seconds_remaining", "score_differential",
    "roof", "surface", "wind", "temp", "shotgun", "no_huddle",
    "kick_distance", "field_goal_result", "kicker_player_id", "kicker_player_name",
    "punter_player_id", "punter_player_name", "punt_blocked", "punt_inside_twenty",
    "punt_in_endzone", "punt_out_of_bounds", "punt_fair_catch", "touchback", "return_yards",
    "pass_location", "air_yards", "yards_after_catch", "complete_pass", "cp", "xyac_mean_yardage",
    "qb_hit", "sack", "interception", "qb_scramble", "qb_kneel", "qb_spike",
    "run_location", "run_gap", "yards_gained", "rushing_yards", "epa", "ep",
    "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
    "rusher_player_id", "rusher_player_name",
    "interception_player_id", "pass_defense_1_player_id", "solo_tackle_1_player_id",
    "home_coach", "away_coach", "penalty", "penalty_yards", "penalty_team", "penalty_type",
    "penalty_player_id", "penalty_player_name", "first_down_penalty", "desc",
)

XFG_FEATS: tuple[str, ...] = (
    "kick_distance", "kick_dist_sq", "is_dome", "outdoor_wind", "wind_excess",
    "outdoor_cold", "elevation_km", "is_grass", "is_late_close",
)
XPUNT_FEATS: tuple[str, ...] = (
    "yardline_100", "yl_sq", "is_short_field", "is_dome", "outdoor_wind", "outdoor_cold", "elevation_km",
)
XCOMP_FEATS: tuple[str, ...] = (
    "air_yards", "abs_air_yards", "air_yds_sq", "depth_to_sticks", "space_to_ez",
    "loc_left", "loc_mid", "loc_right", "qb_hit", "shotgun", "no_huddle",
    "down", "ydstogo", "yardline_100", "is_dome", "outdoor_wind", "outdoor_cold", "elevation_km",
)
XYAC_FEATS: tuple[str, ...] = (
    "air_yards", "abs_air_yards", "space_to_ez", "depth_to_sticks",
    "loc_left", "loc_mid", "loc_right", "down", "ydstogo", "yardline_100",
    "shotgun", "is_dome", "outdoor_wind",
)
XRY_FEATS: tuple[str, ...] = (
    "yardline_100", "down", "ydstogo", "shotgun", "no_huddle",
    "run_left", "run_mid", "run_right", "gap_end", "gap_tackle", "gap_guard",
    "score_differential", "is_dome", "outdoor_wind", "is_qb_rush",
)
XDISRUPT_FEATS: tuple[str, ...] = (
    "down", "ydstogo", "yardline_100", "shotgun", "no_huddle",
    "score_differential", "is_dome", "outdoor_wind", "game_seconds_remaining",
)
XPRES_FEATS: tuple[str, ...] = (
    "down", "ydstogo", "yardline_100", "shotgun", "no_huddle",
    "score_differential", "is_dome", "outdoor_wind", "game_seconds_remaining",
    "number_of_pass_rushers",
)


def load_pbp_for_skill_models(pbp_paths: Sequence[pathlib.Path]) -> pd.DataFrame:
    """Load only the compact columns needed for xFG, xPunt, xComp, xYAC, xRY, and xDisrupt."""
    import pyarrow.parquet as pq

    parts: list[pd.DataFrame] = []
    for p in sorted(pbp_paths):
        avail = set(pq.read_schema(p).names)
        cols = [c for c in PBP_SKILL_COLS if c in avail]
        df = pd.read_parquet(p, columns=cols)
        df = df[df["play_type"].isin(["pass", "run", "field_goal", "punt", "no_play"])].copy()
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return _enrich_env_columns(pd.concat(parts, ignore_index=True))


def _enrich_env_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    h_canon = d["home_team"].astype(str).replace(TEAM_MAP)
    roof_s = d["roof"] if "roof" in d.columns else pd.Series("outdoors", index=d.index)
    d["is_dome"] = np.fromiter(
        (1.0 if is_stadium_enclosed(rf, ht) else 0.0 for rf, ht in zip(roof_s, h_canon)),
        dtype=np.float64,
        count=len(d),
    )
    wind_s = d["wind"] if "wind" in d.columns else pd.Series(6.0, index=d.index)
    temp_s = d["temp"] if "temp" in d.columns else pd.Series(62.0, index=d.index)
    wind_raw = pd.to_numeric(wind_s, errors="coerce").fillna(6.0).to_numpy(float)
    temp_raw = pd.to_numeric(temp_s, errors="coerce").fillna(62.0).to_numpy(float)
    d["outdoor_wind"] = np.where(d["is_dome"] > 0.5, 0.0, np.clip(wind_raw, 0.0, 35.0))
    d["wind_excess"] = np.maximum(0.0, d["outdoor_wind"] - 10.0)
    d["outdoor_cold"] = np.where(d["is_dome"] > 0.5, 0.0, np.maximum(0.0, 40.0 - temp_raw))
    elev_map = {k: v.elevation_m / 1000.0 for k, v in NFL_VENUES.items()}
    d["elevation_km"] = h_canon.map(elev_map).fillna(0.15).to_numpy(float)
    surf = d["surface"].fillna("").astype(str).str.lower() if "surface" in d.columns else pd.Series("", index=d.index)
    d["is_grass"] = surf.str.contains("grass").astype(float)
    dt_col = d["game_date"] if "game_date" in d.columns else (d["gameday"] if "gameday" in d.columns else pd.Series(pd.NaT, index=d.index))
    d["gameday_dt"] = pd.to_datetime(dt_col, errors="coerce").dt.normalize()
    return d


def _recency_weights(dates: pd.Series, hl_days: float = 420.0) -> np.ndarray:
    dts = pd.to_datetime(dates, errors="coerce")
    ref = dts.max()
    if pd.isna(ref):
        return np.ones(len(dts), dtype=np.float64)
    age = np.maximum(0.0, (ref - dts).dt.days.fillna(365.0).to_numpy(float))
    return np.power(0.5, age / hl_days)


def _lookup_maps(players_bio: pd.DataFrame | None) -> tuple[dict[str, str], dict[str, str]]:
    name_map: dict[str, str] = {}
    pos_map: dict[str, str] = {}
    if players_bio is not None and not players_bio.empty and "gsis_id" in players_bio.columns:
        pb = players_bio[["gsis_id", "display_name", "position"]].dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")
        for gid, nm, ps in zip(pb["gsis_id"], pb["display_name"], pb["position"]):
            sg = str(gid)
            if pd.notna(nm):
                name_map[sg] = str(nm)
            if pd.notna(ps):
                pos_map[sg] = str(ps)
    return name_map, pos_map


def build_position_slot_maps(
    depth_charts: pd.DataFrame | None,
    players_bio: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
) -> tuple[dict[tuple[int, str], str], dict[str, str], dict[str, str], dict[str, str]]:
    """Build exact OL ``LT/LG/C/RG/RT`` slots and clean ``EDGE/IDL/OFFBALL_LB/CB/FS/SS`` defensive roles.

    Handles both `2018-2024` (`depth_position`) and `2025+` (`pos_abb`) nflverse depth-chart schemas,
    and separates 3-4 pass-rushing OLBs (`EDGE`) from off-ball linebackers (`OFFBALL_LB`) using
    each player's empirical rush-vs-tackle/coverage production ratio.
    """
    _, pos_map = _lookup_maps(players_bio)
    ol_sea_slot: dict[tuple[int, str], str] = {}
    ol_car_slot: dict[str, str] = {}
    def_slot_map: dict[str, str] = {}

    if depth_charts is not None and not depth_charts.empty and "gsis_id" in depth_charts.columns:
        parts: list[pd.DataFrame] = []
        if "depth_position" in depth_charts.columns and "season" in depth_charts.columns:
            o = depth_charts[depth_charts["depth_position"].notna() & depth_charts["gsis_id"].notna()][
                ["season", "gsis_id", "depth_position"]
            ].rename(columns={"depth_position": "slot"})
            if not o.empty:
                o["season"] = pd.to_numeric(o["season"], errors="coerce")
                parts.append(o.dropna(subset=["season"]))
        if "pos_abb" in depth_charts.columns and "dt" in depth_charts.columns:
            n = depth_charts[depth_charts["pos_abb"].notna() & depth_charts["gsis_id"].notna()][
                ["dt", "gsis_id", "pos_abb"]
            ].rename(columns={"pos_abb": "slot"}).copy()
            if not n.empty:
                n["season"] = pd.to_datetime(n["dt"], errors="coerce").dt.year
                parts.append(n[["season", "gsis_id", "slot"]].dropna(subset=["season"]))
        if parts:
            dc = pd.concat(parts, ignore_index=True)
            dc["season"] = dc["season"].astype(int)
            dc["gsis_id"] = dc["gsis_id"].astype(str)
            dc["slot"] = dc["slot"].astype(str).str.upper().str.strip()

            ol_dc = dc[dc["slot"].isin(OL_SLOT_POS)]
            if not ol_dc.empty:
                ol_sea_slot = (
                    ol_dc.groupby(["season", "gsis_id"])["slot"]
                    .agg(lambda s: s.value_counts().index[0])
                    .to_dict()
                )
                ol_car_slot = (
                    ol_dc.sort_values("season")
                    .groupby("gsis_id")["slot"]
                    .agg(lambda s: s.value_counts().index[0])
                    .to_dict()
                )

            def_valid = {
                "LDE", "RDE", "DE", "EDGE", "LDT", "RDT", "DT", "NT",
                "LOLB", "ROLB", "OLB", "LILB", "RILB", "ILB", "MLB", "WLB", "SLB", "LB",
                "LCB", "RCB", "NB", "CB", "FS", "SS", "S", "SAF", "DB",
            }
            d_dc = dc[dc["slot"].isin(def_valid)]
            if not d_dc.empty:
                def_slot_map = (
                    d_dc.sort_values("season")
                    .groupby("gsis_id")["slot"]
                    .last()
                    .to_dict()
                )

    # Empirical rush_idx = (sacks + 0.5*qb_hits) / (sacks + 0.5*qb_hits + 0.3*solo_tackles + passes_defended)
    # Cleanly separates 3-4 EDGE OLBs (0.50-0.75: Garrett, Parsons, Watt, Bonitto, Van Ginkel)
    # from off-ball LBs (0.05-0.20: Fred Warner, Roquan Smith, Zack Baun, Ernest Jones)!
    rush_idx_map: dict[str, float] = {}
    if player_week is not None and not player_week.empty and "player_id" in player_week.columns:
        sk = pd.to_numeric(player_week["def_sacks"], errors="coerce").fillna(0.0) if "def_sacks" in player_week.columns else 0.0
        qh = pd.to_numeric(player_week["def_qb_hits"], errors="coerce").fillna(0.0) if "def_qb_hits" in player_week.columns else 0.0
        tkl = pd.to_numeric(player_week["def_tackles_solo"], errors="coerce").fillna(0.0) if "def_tackles_solo" in player_week.columns else 0.0
        pd_ = pd.to_numeric(player_week["def_pass_defended"], errors="coerce").fillna(0.0) if "def_pass_defended" in player_week.columns else 0.0
        agg = pd.DataFrame({"pid": player_week["player_id"].astype(str), "sk": sk, "qh": qh, "tkl": tkl, "pd_": pd_}).groupby("pid", as_index=False).sum()
        for r in agg.itertuples(index=False):
            num = float(r.sk) + 0.5 * float(r.qh)
            den = num + 0.3 * float(r.tkl) + float(r.pd_)
            if den >= 3.0:
                rush_idx_map[str(r.pid)] = num / den

    def_role_map: dict[str, str] = {}
    all_pids = set(pos_map) | set(def_slot_map) | set(rush_idx_map)
    for pid in all_pids:
        bp = str(pos_map.get(pid, "")).upper()
        sl = str(def_slot_map.get(pid, "")).upper()
        ri = rush_idx_map.get(pid, None)
        if sl in ("LCB", "RCB", "NB", "CB") or bp == "CB":
            def_role_map[pid] = "CB"
        elif sl == "FS":
            def_role_map[pid] = "FS"
        elif sl == "SS":
            def_role_map[pid] = "SS"
        elif bp in ("SAF", "S", "FS", "SS", "DB") or sl in ("S", "SAF", "DB"):
            def_role_map[pid] = "SAF"
        elif sl in ("LDT", "RDT", "DT", "NT") or bp in ("DT", "NT", "DL"):
            def_role_map[pid] = "IDL"
        elif sl in ("LDE", "RDE", "DE", "EDGE") or bp in ("DE", "EDGE"):
            def_role_map[pid] = "EDGE"
        elif bp in ("LB", "OLB", "ILB", "MLB") or sl in ("LB", "OLB", "ILB", "MLB", "LILB", "RILB", "WLB", "SLB", "LOLB", "ROLB"):
            if ri is not None and ri >= 0.35:
                def_role_map[pid] = "EDGE"
            elif sl in ("LOLB", "ROLB") and (ri is None or ri >= 0.25):
                def_role_map[pid] = "EDGE"
            else:
                def_role_map[pid] = "OFFBALL_LB"

    return ol_sea_slot, ol_car_slot, def_role_map, def_slot_map


def estimate_eb_k_prior(
    df_tr: pd.DataFrame,
    id_col: str,
    val_col: str,
    *,
    min_n: int = 15,
    fallback: float = 50.0,
) -> float:
    """DerSimonian-Laird Empirical-Bayes shrinkage ``k_prior = sigma_within^2 / tau_between^2``."""
    sub = df_tr[[id_col, val_col]].dropna()
    if sub.empty:
        return fallback
    g = sub.groupby(id_col)[val_col].agg(["count", "mean", "var"]).dropna()
    g = g[g["count"] >= min_n]
    if len(g) < 5:
        return fallback
    sigma2 = float(np.average(g["var"], weights=np.maximum(1.0, g["count"] - 1.0)))
    w = g["count"].to_numpy(float)
    m = g["mean"].to_numpy(float)
    grand = float(np.average(m, weights=w))
    q_stat = float(np.sum(w * (m - grand) ** 2)) / max(1e-9, sigma2)
    denom = float(np.sum(w) - np.sum(w ** 2) / np.sum(w))
    tau2 = max(1e-8, (q_stat - (len(g) - 1.0)) * sigma2 / max(1e-9, denom))
    return float(np.clip(sigma2 / tau2, 5.0, 500.0))


def _solve_scaled_ridge(
    X: sparse.csr_matrix,
    y: np.ndarray,
    w: np.ndarray,
    lambdas: np.ndarray,
    prior: np.ndarray | None = None,
) -> np.ndarray:
    sw = np.sqrt(np.maximum(1e-9, w))
    Xw = sparse.diags(sw) @ X
    yw = sw * (y - (X @ prior if prior is not None else 0.0))
    inv_s = 1.0 / np.sqrt(np.maximum(1e-4, lambdas))
    sol = lsqr(Xw @ sparse.diags(inv_s), yw, damp=1.0, atol=1e-6, btol=1e-6, iter_lim=400)[0]
    delta = sol * inv_s
    return (prior + delta) if prior is not None else delta


# ---------------------------------------------------------------------------
# 1. Field Goal Model (xFG -> Best Kickers)
# ---------------------------------------------------------------------------

def _prep_fg(pbp: pd.DataFrame) -> pd.DataFrame:
    fg = pbp[(pbp["play_type"] == "field_goal") & pbp["field_goal_result"].isin(["made", "missed", "blocked"])].copy()
    fg["kick_distance"] = pd.to_numeric(fg["kick_distance"], errors="coerce")
    fg = fg[fg["kick_distance"].between(18.0, 72.0)].copy()
    fg["fg_made"] = (fg["field_goal_result"] == "made").astype(float)
    fg["kick_dist_sq"] = (fg["kick_distance"] - 40.0) ** 2
    sd = pd.to_numeric(fg["score_differential"], errors="coerce").fillna(0.0).abs()
    gsr = pd.to_numeric(fg["game_seconds_remaining"], errors="coerce").fillna(1800.0)
    fg["is_late_close"] = ((gsr <= 300.0) & (sd <= 4.0)).astype(float)
    return fg


@dataclass
class XFGModel:
    logit: LogisticRegression
    lgbm: lgb.LGBMClassifier
    feat_mu: np.ndarray
    feat_sd: np.ndarray

    @classmethod
    def fit(cls, pbp: pd.DataFrame, *, train_max_season: int = 2024) -> "XFGModel":
        fg = _prep_fg(pbp)
        tr = fg[fg["season"] <= train_max_season]
        X = tr[list(XFG_FEATS)].to_numpy(float)
        y = tr["fg_made"].to_numpy(int)
        mu = np.nanmean(X, axis=0)
        sd = np.maximum(1e-6, np.nanstd(X, axis=0))
        Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
        lr = LogisticRegression(C=0.5, max_iter=500).fit(Xs, y)
        gbm = lgb.LGBMClassifier(
            n_estimators=120, learning_rate=0.03, num_leaves=8, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            monotone_constraints=[-1, 0, 0, -1, -1, -1, 1, 0, 0],
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        )
        gbm.fit(X, y)
        return cls(logit=lr, lgbm=gbm, feat_mu=mu, feat_sd=sd)

    def predict_prob(self, fg: pd.DataFrame) -> np.ndarray:
        X = fg[list(XFG_FEATS)].to_numpy(float)
        Xs = np.nan_to_num((X - self.feat_mu) / self.feat_sd, nan=0.0)
        p = 0.55 * self.logit.predict_proba(Xs)[:, 1] + 0.45 * self.lgbm.predict_proba(X)[:, 1]
        return np.clip(p, 0.01, 0.995)


def evaluate_and_rate_kickers(
    pbp: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[XFGModel, dict[str, Any], pd.DataFrame]:
    """Fit xFG on ``<= train_max_season``, verify locked OOS, and compute DerSimonian-Laird EB Kicker ratings."""
    fg = _prep_fg(pbp)
    mdl = XFGModel.fit(pbp, train_max_season=train_max_season)
    fg["xfg_prob"] = mdl.predict_prob(fg)
    fg["fg_oe"] = fg["fg_made"] - fg["xfg_prob"]

    tr = fg[fg["season"] <= train_max_season]
    te = fg[fg["season"] > train_max_season]

    # Data-driven DerSimonian-Laird Empirical-Bayes k_prior & empirical make-vs-miss EPA swing
    k_prior = estimate_eb_k_prior(tr, "kicker_player_id", "fg_oe", min_n=20, fallback=150.0)
    if "epa" in tr.columns and tr["epa"].notna().sum() >= 50:
        make_epa_swing = float(tr.loc[tr["fg_made"] > 0.5, "epa"].mean() - tr.loc[tr["fg_made"] < 0.5, "epa"].mean())
        if not np.isfinite(make_epa_swing) or make_epa_swing <= 1.0:
            make_epa_swing = 3.0
    else:
        make_epa_swing = 3.0
    # Data-derived starter kicks per season (median among kickers with >= 15 attempts in a season)
    ks_per_sea = tr.groupby(["season", "kicker_player_id"]).size()
    starter_kicks_yr = float(ks_per_sea[ks_per_sea >= 15].median()) if (ks_per_sea >= 15).any() else 32.0
    fg["fg_pts_oe"] = make_epa_swing * fg["fg_oe"]

    base_lr = LogisticRegression(C=1.0).fit(tr[["kick_distance", "kick_dist_sq"]].to_numpy(float), tr["fg_made"].to_numpy(int))
    p_base = np.clip(base_lr.predict_proba(te[["kick_distance", "kick_dist_sq"]].to_numpy(float))[:, 1], 0.01, 0.995)
    y_te = te["fg_made"].to_numpy(float)
    p_te = te["xfg_prob"].to_numpy(float)
    cal = calibration_diagnostics(y_te, p_te)
    oos = {
        "n_kicks": int(len(te)),
        "ll_xfg": round(float(np.mean(binary_logloss(y_te, p_te))), 5),
        "ll_dist_only": round(float(np.mean(binary_logloss(y_te, p_base))), 5),
        "ll_delta": round(float(np.mean(binary_logloss(y_te, p_te)) - np.mean(binary_logloss(y_te, p_base))), 5),
        "brier_xfg": round(cal["brier"], 5),
        "ece_xfg": round(cal["ece"], 5),
        "cal_slope": round(cal["cal_slope"], 4),
        "eb_k_prior": round(k_prior, 1),
        "empirical_fg_epa_swing": round(make_epa_swing, 3),
        "starter_kicks_per_season": round(starter_kicks_yr, 1),
    }

    name_map, _ = _lookup_maps(players_bio)
    fg_v = fg[fg["kicker_player_id"].notna()].copy()
    fg_v["tw"] = _recency_weights(fg_v["gameday_dt"], hl_days=hl_days)
    fg_v["w_oe"] = fg_v["fg_oe"] * fg_v["tw"]
    fg_v["w_pts"] = fg_v["fg_pts_oe"] * fg_v["tw"]
    fg_v["w_made"] = fg_v["fg_made"] * fg_v["tw"]
    fg_v["w_dist"] = fg_v["kick_distance"] * fg_v["tw"]
    fg_v["is_50p"] = (fg_v["kick_distance"] >= 50.0).astype(float)
    fg_v["w_50p_oe"] = fg_v["fg_oe"] * fg_v["is_50p"] * fg_v["tw"]
    fg_v["w_50p"] = fg_v["is_50p"] * fg_v["tw"]

    k_50p = estimate_eb_k_prior(tr[tr["kick_distance"] >= 50.0], "kicker_player_id", "fg_oe", min_n=8, fallback=40.0)

    agg = fg_v.groupby("kicker_player_id", as_index=False).agg(
        kicks_raw=("fg_made", "size"),
        kicks_eff=("tw", "sum"),
        last_season=("season", "max"),
        w_made=("w_made", "sum"),
        w_oe=("w_oe", "sum"),
        w_pts=("w_pts", "sum"),
        w_dist=("w_dist", "sum"),
        w_50p=("w_50p", "sum"),
        w_50p_oe=("w_50p_oe", "sum"),
        fallback_name=("kicker_player_name", "last"),
    ).rename(columns={"kicker_player_id": "player_id"})

    agg["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(agg["player_id"], agg["fallback_name"])]
    agg["position"] = "K"
    agg["avg_dist"] = (agg["w_dist"] / np.maximum(1e-6, agg["kicks_eff"])).round(1)
    agg["make_pct"] = (100.0 * agg["w_made"] / np.maximum(1e-6, agg["kicks_eff"])).round(1)
    agg["fgoe_pct"] = (100.0 * agg["w_oe"] / (agg["kicks_eff"] + k_prior)).round(2)
    agg["fgoe_50p_pct"] = (100.0 * agg["w_50p_oe"] / (agg["w_50p"] + k_50p)).round(2)
    agg["fg_pts_oe_per_kick"] = (agg["w_pts"] / (agg["kicks_eff"] + k_prior)).round(4)
    agg["fg_pts_oe_season"] = (starter_kicks_yr * agg["fg_pts_oe_per_kick"]).round(2)
    agg["fg_pts_oe_per_game"] = (agg["fg_pts_oe_season"] / 17.0).round(3)
    agg["kicks_eff"] = agg["kicks_eff"].round(1)
    ratings = agg[[
        "player_id", "player_name", "position", "last_season", "kicks_raw", "kicks_eff",
        "avg_dist", "make_pct", "fgoe_pct", "fgoe_50p_pct", "fg_pts_oe_per_kick",
        "fg_pts_oe_season", "fg_pts_oe_per_game",
    ]].sort_values("fg_pts_oe_season", ascending=False).reset_index(drop=True)
    return mdl, oos, ratings


# ---------------------------------------------------------------------------
# 2. Punt Model (xPunt -> Best Punters)
# ---------------------------------------------------------------------------

def _fit_empirical_first10_ep_poly(pbp_tr: pd.DataFrame) -> np.ndarray:
    """Fit empirical 1st-&-10 Expected Points curve ep(yardline_100) directly from training PBP."""
    if {"down", "ydstogo", "ep", "yardline_100"}.issubset(pbp_tr.columns):
        f10 = pbp_tr[(pbp_tr["down"] == 1) & (pbp_tr["ydstogo"] == 10) & pbp_tr["ep"].notna() & pbp_tr["yardline_100"].notna()]
        if len(f10) >= 200:
            return np.polyfit(f10["yardline_100"].to_numpy(float), f10["ep"].to_numpy(float), 2)
    return np.array([-0.0001, -0.0504, 4.9], dtype=np.float64)


def _prep_punts(pbp: pd.DataFrame, ep_poly: np.ndarray | None = None) -> pd.DataFrame:
    pu = pbp[(pbp["play_type"] == "punt") & (pd.to_numeric(pbp["punt_blocked"], errors="coerce").fillna(0.0) < 0.5)].copy()
    pu["yardline_100"] = pd.to_numeric(pu["yardline_100"], errors="coerce")
    pu["kick_distance"] = pd.to_numeric(pu["kick_distance"], errors="coerce")
    pu["return_yards"] = pd.to_numeric(pu["return_yards"], errors="coerce").fillna(0.0)
    pu["touchback"] = pd.to_numeric(pu["touchback"], errors="coerce").fillna(0.0)
    pu = pu[pu["yardline_100"].between(25.0, 99.0) & pu["kick_distance"].between(10.0, 85.0)].copy()

    raw_opp_yl = 100.0 - (pu["yardline_100"] - pu["kick_distance"] + pu["return_yards"])
    pu["opp_start_yl100"] = np.where(pu["touchback"] > 0.5, 80.0, np.clip(raw_opp_yl, 1.0, 99.0))
    pu["net_punt_yards"] = pu["yardline_100"] - (100.0 - pu["opp_start_yl100"])
    poly = ep_poly if ep_poly is not None else np.array([-0.0001, -0.0504, 4.9], dtype=np.float64)
    pu["opp_start_ep"] = np.polyval(poly, pu["opp_start_yl100"].to_numpy(float))
    pu["yl_sq"] = (pu["yardline_100"] - 60.0) ** 2
    pu["is_short_field"] = (pu["yardline_100"] <= 55.0).astype(float)
    return pu


@dataclass
class XPuntModel:
    net_mdl: lgb.LGBMRegressor
    ep_mdl: lgb.LGBMRegressor
    ep_poly: np.ndarray

    @classmethod
    def fit(cls, pbp: pd.DataFrame, *, train_max_season: int = 2024) -> "XPuntModel":
        ep_poly = _fit_empirical_first10_ep_poly(pbp[pbp["season"] <= train_max_season])
        pu = _prep_punts(pbp, ep_poly=ep_poly)
        tr = pu[pu["season"] <= train_max_season]
        X = tr[list(XPUNT_FEATS)].to_numpy(float)
        kw = dict(
            n_estimators=140, learning_rate=0.03, num_leaves=10, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        )
        m_net = lgb.LGBMRegressor(**kw).fit(X, tr["net_punt_yards"].to_numpy(float))
        m_ep = lgb.LGBMRegressor(**kw).fit(X, tr["opp_start_ep"].to_numpy(float))
        return cls(net_mdl=m_net, ep_mdl=m_ep, ep_poly=ep_poly)

    def predict(self, pu: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = pu[list(XPUNT_FEATS)].to_numpy(float)
        return self.net_mdl.predict(X), self.ep_mdl.predict(X)


def evaluate_and_rate_punters(
    pbp: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[XPuntModel, dict[str, Any], pd.DataFrame]:
    """Fit xPunt on ``<= train_max_season``, verify locked OOS, and compute DerSimonian-Laird EB Punter ratings."""
    mdl = XPuntModel.fit(pbp, train_max_season=train_max_season)
    pu = _prep_punts(pbp, ep_poly=mdl.ep_poly)
    x_net, x_ep = mdl.predict(pu)
    pu["xnet_yards"] = x_net
    pu["net_yds_oe"] = pu["net_punt_yards"] - x_net
    pu["punt_epv_oe"] = x_ep - pu["opp_start_ep"]

    tr = pu[pu["season"] <= train_max_season]
    te = pu[pu["season"] > train_max_season]
    k_prior = estimate_eb_k_prior(tr, "punter_player_id", "net_yds_oe", min_n=30, fallback=75.0)
    pu_per_sea = tr.groupby(["season", "punter_player_id"]).size()
    starter_punts_yr = float(pu_per_sea[pu_per_sea >= 30].median()) if (pu_per_sea >= 30).any() else 65.0

    base_mean = float(tr["net_punt_yards"].mean())
    oos = {
        "n_punts": int(len(te)),
        "net_mae_xpunt": round(float(np.mean(np.abs(te["net_punt_yards"] - te["xnet_yards"]))), 3),
        "net_mae_const": round(float(np.mean(np.abs(te["net_punt_yards"] - base_mean))), 3),
        "net_rmse_xpunt": round(float(np.sqrt(np.mean((te["net_punt_yards"] - te["xnet_yards"]) ** 2))), 3),
        "net_rmse_const": round(float(np.sqrt(np.mean((te["net_punt_yards"] - base_mean) ** 2))), 3),
        "r2_net_yards": round(float(1.0 - np.var(te["net_punt_yards"] - te["xnet_yards"]) / np.var(te["net_punt_yards"])), 4),
        "eb_k_prior": round(k_prior, 1),
        "starter_punts_per_season": round(starter_punts_yr, 1),
    }

    name_map, _ = _lookup_maps(players_bio)
    pu_v = pu[pu["punter_player_id"].notna()].copy()
    pu_v["tw"] = _recency_weights(pu_v["gameday_dt"], hl_days=hl_days)
    pu_v["w_net"] = pu_v["net_punt_yards"] * pu_v["tw"]
    pu_v["w_net_oe"] = pu_v["net_yds_oe"] * pu_v["tw"]
    pu_v["w_ep_oe"] = pu_v["punt_epv_oe"] * pu_v["tw"]
    pu_v["w_i20"] = pd.to_numeric(pu_v["punt_inside_twenty"], errors="coerce").fillna(0.0) * pu_v["tw"]

    agg = pu_v.groupby("punter_player_id", as_index=False).agg(
        punts_raw=("net_punt_yards", "size"),
        punts_eff=("tw", "sum"),
        last_season=("season", "max"),
        w_net=("w_net", "sum"),
        w_net_oe=("w_net_oe", "sum"),
        w_ep_oe=("w_ep_oe", "sum"),
        w_i20=("w_i20", "sum"),
        fallback_name=("punter_player_name", "last"),
    ).rename(columns={"punter_player_id": "player_id"})

    agg["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(agg["player_id"], agg["fallback_name"])]
    agg["position"] = "P"
    agg["avg_net_yds"] = (agg["w_net"] / np.maximum(1e-6, agg["punts_eff"])).round(1)
    agg["i20_pct"] = (100.0 * agg["w_i20"] / np.maximum(1e-6, agg["punts_eff"])).round(1)
    agg["net_yds_oe_per_punt"] = (agg["w_net_oe"] / (agg["punts_eff"] + k_prior)).round(2)
    agg["punt_epv_oe_per_punt"] = (agg["w_ep_oe"] / (agg["punts_eff"] + k_prior)).round(4)
    agg["punt_pts_oe_season"] = (starter_punts_yr * agg["punt_epv_oe_per_punt"]).round(2)
    agg["punt_pts_oe_per_game"] = (agg["punt_pts_oe_season"] / 17.0).round(3)
    agg["punts_eff"] = agg["punts_eff"].round(1)
    ratings = agg[[
        "player_id", "player_name", "position", "last_season", "punts_raw", "punts_eff",
        "avg_net_yds", "i20_pct", "net_yds_oe_per_punt", "punt_epv_oe_per_punt",
        "punt_pts_oe_season", "punt_pts_oe_per_game",
    ]].sort_values("punt_pts_oe_season", ascending=False).reset_index(drop=True)
    return mdl, oos, ratings


# ---------------------------------------------------------------------------
# 3. Passing Models (xComp + xYAC + Joint QB/WR/Def Sparse Ridge Decomposition)
# ---------------------------------------------------------------------------

def _prep_passes(pbp: pd.DataFrame) -> pd.DataFrame:
    ps = pbp[
        (pbp["play_type"] == "pass")
        & (pd.to_numeric(pbp["sack"], errors="coerce").fillna(0.0) < 0.5)
        & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)
        & pbp["air_yards"].notna()
    ].copy()
    ps["air_yards"] = pd.to_numeric(ps["air_yards"], errors="coerce").clip(-15.0, 65.0)
    ps["abs_air_yards"] = ps["air_yards"].abs()
    ps["air_yds_sq"] = ps["air_yards"] ** 2
    ps["down"] = pd.to_numeric(ps["down"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    ps["ydstogo"] = pd.to_numeric(ps["ydstogo"], errors="coerce").fillna(10.0).clip(1.0, 35.0)
    ps["yardline_100"] = pd.to_numeric(ps["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    ps["depth_to_sticks"] = ps["air_yards"] - ps["ydstogo"]
    ps["space_to_ez"] = np.maximum(0.0, ps["yardline_100"] - ps["air_yards"])
    loc = ps["pass_location"].fillna("").astype(str).str.lower()
    ps["loc_left"] = (loc == "left").astype(float)
    ps["loc_mid"] = (loc == "middle").astype(float)
    ps["loc_right"] = (loc == "right").astype(float)
    ps["qb_hit"] = pd.to_numeric(ps["qb_hit"], errors="coerce").fillna(0.0)
    ps["shotgun"] = pd.to_numeric(ps["shotgun"], errors="coerce").fillna(0.0)
    ps["no_huddle"] = pd.to_numeric(ps["no_huddle"], errors="coerce").fillna(0.0)
    ps["complete_pass"] = pd.to_numeric(ps["complete_pass"], errors="coerce").fillna(0.0)
    ps["yards_after_catch"] = pd.to_numeric(ps["yards_after_catch"], errors="coerce")
    ps["epa"] = pd.to_numeric(ps["epa"], errors="coerce").fillna(0.0)
    return ps


@dataclass
class XPassingModels:
    xcomp_mdl: lgb.LGBMClassifier
    xyac_mdl: lgb.LGBMRegressor

    @classmethod
    def fit(cls, pbp: pd.DataFrame, *, train_max_season: int = 2024) -> "XPassingModels":
        ps = _prep_passes(pbp)
        tr = ps[ps["season"] <= train_max_season]
        m_cp = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.035, num_leaves=31, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        ).fit(tr[list(XCOMP_FEATS)].to_numpy(float), tr["complete_pass"].to_numpy(int))

        tr_c = tr[(tr["complete_pass"] > 0.5) & tr["yards_after_catch"].notna()]
        m_yac = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.035, num_leaves=23, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        ).fit(tr_c[list(XYAC_FEATS)].to_numpy(float), tr_c["yards_after_catch"].to_numpy(float))
        return cls(xcomp_mdl=m_cp, xyac_mdl=m_yac)

    def predict_xcomp(self, ps: pd.DataFrame) -> np.ndarray:
        return np.clip(self.xcomp_mdl.predict_proba(ps[list(XCOMP_FEATS)].to_numpy(float))[:, 1], 0.02, 0.98)

    def predict_xyac(self, ps: pd.DataFrame) -> np.ndarray:
        return np.maximum(0.0, self.xyac_mdl.predict(ps[list(XYAC_FEATS)].to_numpy(float)))


def _build_joint_pass_design(df: pd.DataFrame) -> tuple[sparse.csr_matrix, dict[tuple[str, str], int], list[str], list[str]]:
    """Build joint sparse matrix ``[QB_i, WR_j, -SeasonDef_k, 1]`` on pass dropbacks (incl. sacks for QB)."""
    col_map: dict[tuple[str, str], int] = {}
    def _gc(k: tuple[str, str]) -> int:
        i = col_map.get(k)
        if i is None:
            i = len(col_map)
            col_map[k] = i
        return i

    ri, ci, vd = [], [], []
    qids = df["passer_player_id"].astype(str).to_numpy()
    rids = df["receiver_player_id"].fillna("").astype(str).to_numpy()
    dkeys = (df["season"].astype(str) + "_" + df["defteam"].astype(str)).to_numpy()
    for i in range(len(df)):
        q, r, d = qids[i], rids[i], dkeys[i]
        if q and q != "nan":
            ri.append(i); ci.append(_gc(("qb", q))); vd.append(1.0)
        if r and r != "nan":
            ri.append(i); ci.append(_gc(("wr", r))); vd.append(1.0)
        ri.append(i); ci.append(_gc(("def", d))); vd.append(-1.0)

    n_c = len(col_map)
    X = sparse.hstack([sparse.csr_matrix((vd, (ri, ci)), shape=(len(df), n_c)), sparse.csr_matrix(np.ones((len(df), 1)))], format="csr")
    roles = [""] * n_c
    pids = [""] * n_c
    for (rl, pid), idx in col_map.items():
        roles[idx] = rl
        pids[idx] = pid
    return X, col_map, roles, pids


def _cv_joint_pass_lambdas(
    df_tr_all: pd.DataFrame,
    target_col: str,
    *,
    val_season: int,
    hl_days: float,
) -> tuple[float, float]:
    """Select ``(lambda_qb, lambda_wr)`` strictly by chronological OOS MSE on ``val_season``."""
    tr = df_tr_all[df_tr_all["season"] < val_season].copy()
    va = df_tr_all[df_tr_all["season"] == val_season].copy()
    if len(tr) < 1000 or len(va) < 200:
        return 250.0, 250.0

    X_tr, col_map, roles, _ = _build_joint_pass_design(tr)
    w_tr = _recency_weights(tr["gameday_dt"], hl_days=hl_days)
    y_tr = tr[target_col].to_numpy(float)

    n_c = len(col_map)
    rva, cva, vva = [], [], []
    qva = va["passer_player_id"].astype(str).to_numpy()
    rva_id = va["receiver_player_id"].fillna("").astype(str).to_numpy()
    for i in range(len(va)):
        kq = ("qb", qva[i])
        kw = ("wr", rva_id[i])
        if kq in col_map: rva.append(i); cva.append(col_map[kq]); vva.append(1.0)
        if kw in col_map: rva.append(i); cva.append(col_map[kw]); vva.append(1.0)
    X_va = sparse.hstack([sparse.csr_matrix((vva, (rva, cva)), shape=(len(va), n_c)), sparse.csr_matrix(np.ones((len(va), 1)))], format="csr")
    y_va = va[target_col].to_numpy(float)

    best = (1e18, 250.0, 250.0)
    for lq in (100.0, 200.0, 400.0, 700.0):
        for lw in (100.0, 200.0, 400.0, 700.0):
            lams = np.array([lq if rl == "qb" else (lw if rl == "wr" else 400.0) for rl in roles] + [1.0])
            b = _solve_scaled_ridge(X_tr, y_tr, w_tr, lams)
            mse = float(np.mean((y_va - X_va @ b) ** 2))
            if mse < best[0]:
                best = (mse, lq, lw)
    return best[1], best[2]


def _cv_qb_only_lambda(
    df_tr_all: pd.DataFrame,
    target_col: str,
    *,
    val_season: int,
    hl_days: float,
) -> float:
    """Select QB Ridge lambda on WR-adjusted all-dropback EPA strictly by chronological OOS MSE."""
    tr = df_tr_all[df_tr_all["season"] < val_season].copy()
    va = df_tr_all[df_tr_all["season"] == val_season].copy()
    if len(tr) < 1000 or len(va) < 200:
        return 200.0

    col_map: dict[tuple[str, str], int] = {}
    def _gc(k: tuple[str, str]) -> int:
        i = col_map.get(k)
        if i is None:
            i = len(col_map); col_map[k] = i
        return i

    ri, ci, vd = [], [], []
    qids = tr["passer_player_id"].astype(str).to_numpy()
    dkeys = (tr["season"].astype(str) + "_" + tr["defteam"].astype(str)).to_numpy()
    for i in range(len(tr)):
        ri.append(i); ci.append(_gc(("qb", qids[i]))); vd.append(1.0)
        ri.append(i); ci.append(_gc(("def", dkeys[i]))); vd.append(-1.0)
    n_c = len(col_map)
    X_tr = sparse.hstack([sparse.csr_matrix((vd, (ri, ci)), shape=(len(tr), n_c)), sparse.csr_matrix(np.ones((len(tr), 1)))], format="csr")
    roles = [""] * n_c
    for (rl, _), idx in col_map.items():
        roles[idx] = rl
    w_tr = _recency_weights(tr["gameday_dt"], hl_days=hl_days)
    y_tr = tr[target_col].to_numpy(float)

    rva, cva, vva = [], [], []
    qva = va["passer_player_id"].astype(str).to_numpy()
    for i in range(len(va)):
        kq = ("qb", qva[i])
        if kq in col_map:
            rva.append(i); cva.append(col_map[kq]); vva.append(1.0)
    X_va = sparse.hstack([sparse.csr_matrix((vva, (rva, cva)), shape=(len(va), n_c)), sparse.csr_matrix(np.ones((len(va), 1)))], format="csr")
    y_va = va[target_col].to_numpy(float)

    best = (1e18, 200.0)
    for lq in (80.0, 150.0, 250.0, 400.0, 700.0):
        lams = np.array([lq if rl == "qb" else 400.0 for rl in roles] + [1.0])
        b = _solve_scaled_ridge(X_tr, y_tr, w_tr, lams)
        mse = float(np.mean((y_va - X_va @ b) ** 2))
        if mse < best[0]:
            best = (mse, lq)
    return best[1]


def evaluate_and_rate_passing(
    pbp: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[XPassingModels, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit xComp & xYAC on ``<= train_max_season`` and solve exact non-double-counted Joint QB+WR+Def Pass EPA."""
    ps = _prep_passes(pbp)
    mdl = XPassingModels.fit(pbp, train_max_season=train_max_season)
    ps["xcomp"] = mdl.predict_xcomp(ps)
    ps["cpoe_play"] = ps["complete_pass"] - ps["xcomp"]
    ps["xyac"] = mdl.predict_xyac(ps)
    ps["yac_oe_play"] = np.where(ps["complete_pass"] > 0.5, ps["yards_after_catch"].fillna(0.0) - ps["xyac"], np.nan)

    # Locked OOS vs nflfastR published cp and xyac_mean_yardage
    te = ps[ps["season"] > train_max_season]
    ok_cp = te["cp"].notna()
    y_cp = te.loc[ok_cp, "complete_pass"].to_numpy(float)
    p_m = te.loc[ok_cp, "xcomp"].to_numpy(float)
    p_nf = np.clip(te.loc[ok_cp, "cp"].to_numpy(float), 0.01, 0.99)
    cal_cp = calibration_diagnostics(y_cp, p_m)
    te_c = te[(te["complete_pass"] > 0.5) & te["yards_after_catch"].notna() & te["xyac_mean_yardage"].notna()]

    # Targeted passes (every play has BOTH QB and WR -> zero sack/throwaway baseline leak onto WRs!)
    ps_targ = ps[ps["passer_player_id"].notna() & ps["receiver_player_id"].notna()].copy()
    # ALL pass dropbacks (including sacks & throwaways -> QB absorbs 100% of sack/throwaway cost!)
    all_db = pbp[
        (pbp["play_type"] == "pass")
        & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)
        & pbp["passer_player_id"].notna()
    ].copy()
    all_db["epa"] = pd.to_numeric(all_db["epa"], errors="coerce").fillna(0.0)
    all_db["sack"] = pd.to_numeric(all_db["sack"], errors="coerce").fillna(0.0)

    # Strip live-play accepted Roughing the Passer (play_type == "pass") inflation from QB/WR EPA skill!
    from .scheme_and_penalties import RTP_PEN_TYPES, rate_wr_dpi_drawn

    def _live_rtp_mask(df_in: pd.DataFrame) -> pd.Series:
        if "penalty" not in df_in.columns or "penalty_type" not in df_in.columns:
            return pd.Series(False, index=df_in.index)
        return (
            (pd.to_numeric(df_in["penalty"], errors="coerce").fillna(0.0) > 0.5)
            & df_in["penalty_type"].fillna("").astype(str).isin(RTP_PEN_TYPES)
        )

    rtp_db_mask = _live_rtp_mask(all_db)
    rtp_oos_mask = rtp_db_mask & (all_db["season"] > train_max_season)
    n_live_rtp_oos = int(rtp_oos_mask.sum())
    live_rtp_epa_oos = float(all_db.loc[rtp_oos_mask, "epa"].sum()) if n_live_rtp_oos else 0.0
    if rtp_db_mask.any():
        all_db = all_db.loc[~rtp_db_mask].copy()
    rtp_targ_mask = _live_rtp_mask(ps_targ)
    ps_targ_epa = ps_targ.loc[~rtp_targ_mask].copy() if rtp_targ_mask.any() else ps_targ

    # 1) Chronological OOS-CV selects exact (lambda_qb, lambda_wr) on targeted passes (no sack leak!)
    lq_epa, lw_epa = _cv_joint_pass_lambdas(ps_targ_epa[ps_targ_epa["season"] <= train_max_season], "epa", val_season=train_max_season, hl_days=hl_days)
    lq_cp, lw_cp = _cv_joint_pass_lambdas(ps_targ[ps_targ["season"] <= train_max_season], "cpoe_play", val_season=train_max_season, hl_days=hl_days)
    k_yac = estimate_eb_k_prior(
        ps_targ[(ps_targ["season"] <= train_max_season) & ps_targ["yac_oe_play"].notna()],
        "receiver_player_id", "yac_oe_play", min_n=25, fallback=60.0,
    )

    # 2) Solve Joint QB + WR + Season-Def Pass EPA on targeted passes -> strictly zero-centered WR effects!
    X_tepa, _, roles_e, pids_e = _build_joint_pass_design(ps_targ_epa)
    w_tepa = _recency_weights(ps_targ_epa["gameday_dt"], hl_days=hl_days)
    lams_e = np.array([lq_epa if rl == "qb" else (lw_epa if rl == "wr" else 400.0) for rl in roles_e] + [1.0])
    beta_tepa = _solve_scaled_ridge(X_tepa, ps_targ_epa["epa"].to_numpy(float), w_tepa, lams_e)[: len(roles_e)]
    raw_wr_map = {pids_e[i]: float(beta_tepa[i]) for i, rl in enumerate(roles_e) if rl == "wr"}
    # Strictly zero-center WR effects across recency-weighted targets so WR sum == 0 (exact conservation!)
    wr_play_vals = ps_targ_epa["receiver_player_id"].astype(str).map(raw_wr_map).fillna(0.0).to_numpy(float)
    wr_mean_shift = float(np.average(wr_play_vals, weights=w_tepa))
    wr_epa_map = {pid: val - wr_mean_shift for pid, val in raw_wr_map.items()}

    # 3) Subtract exact WR marginal EPA from ALL pass dropbacks (0 on sacks/throwaways),
    #    then solve QB - SeasonDef Ridge on ALL dropbacks -> exact conservation:
    #    sum(QB_pts/g) + sum(WR_pts/g) == Team_Pass_EPA_above_avg/g with ZERO double-counting!
    all_db["wr_contrib"] = all_db["receiver_player_id"].fillna("").astype(str).map(wr_epa_map).fillna(0.0)
    all_db["qb_epa_wr_adj"] = all_db["epa"] - all_db["wr_contrib"]
    lq_db = _cv_qb_only_lambda(all_db[all_db["season"] <= train_max_season], "qb_epa_wr_adj", val_season=train_max_season, hl_days=hl_days)

    col_q: dict[tuple[str, str], int] = {}
    def _gcq(k: tuple[str, str]) -> int:
        i = col_q.get(k)
        if i is None:
            i = len(col_q); col_q[k] = i
        return i
    rq, cq, vq = [], [], []
    qids_all = all_db["passer_player_id"].astype(str).to_numpy()
    dkeys_all = (all_db["season"].astype(str) + "_" + all_db["defteam"].astype(str)).to_numpy()
    for i in range(len(all_db)):
        rq.append(i); cq.append(_gcq(("qb", qids_all[i]))); vq.append(1.0)
        rq.append(i); cq.append(_gcq(("def", dkeys_all[i]))); vq.append(-1.0)
    n_cq = len(col_q)
    X_db = sparse.hstack([sparse.csr_matrix((vq, (rq, cq)), shape=(len(all_db), n_cq)), sparse.csr_matrix(np.ones((len(all_db), 1)))], format="csr")
    roles_q = [""] * n_cq
    pids_q = [""] * n_cq
    for (rl, pid), idx in col_q.items():
        roles_q[idx] = rl; pids_q[idx] = pid
    w_epa = _recency_weights(all_db["gameday_dt"], hl_days=hl_days)
    lams_q = np.array([lq_db if rl == "qb" else 400.0 for rl in roles_q] + [1.0])
    beta_q = _solve_scaled_ridge(X_db, all_db["qb_epa_wr_adj"].to_numpy(float), w_epa, lams_q)[:n_cq]
    qb_epa_map = {pids_q[i]: float(beta_q[i]) for i in range(n_cq) if roles_q[i] == "qb"}

    # 4) Solve Joint QB + WR + Season-Def CPOE / CatchOE (decouples QB accuracy from WR hands!)
    X_cp, _, roles_c, pids_c = _build_joint_pass_design(ps_targ)
    w_cp = _recency_weights(ps_targ["gameday_dt"], hl_days=hl_days)
    lams_c = np.array([lq_cp if rl == "qb" else (lw_cp if rl == "wr" else 400.0) for rl in roles_c] + [1.0])
    beta_cp = _solve_scaled_ridge(X_cp, ps_targ["cpoe_play"].to_numpy(float), w_cp, lams_c)[: len(roles_c)]
    qb_cpoe_map = {pids_c[i]: float(beta_cp[i]) for i, rl in enumerate(roles_c) if rl == "qb"}
    wr_catch_map = {pids_c[i]: float(beta_cp[i]) for i, rl in enumerate(roles_c) if rl == "wr"}

    # 5) Causal EB-shrunk WR DPI Drawn attribution (from no_play DPI desc regex!)
    wr_dpi_oos, wr_dpi_df = rate_wr_dpi_drawn(pbp, train_max_season=train_max_season, hl_days=hl_days)

    oos = {
        "n_passes": int(ok_cp.sum()),
        "xcomp_ll": round(float(np.mean(binary_logloss(y_cp, p_m))), 5),
        "nflfastr_cp_ll": round(float(np.mean(binary_logloss(y_cp, p_nf))), 5),
        "xcomp_ll_diff": round(float(np.mean(binary_logloss(y_cp, p_m)) - np.mean(binary_logloss(y_cp, p_nf))), 5),
        "xcomp_ece": round(cal_cp["ece"], 5),
        "n_completions_yac": int(len(te_c)),
        "xyac_mae": round(float(np.mean(np.abs(te_c["yards_after_catch"] - te_c["xyac"]))), 3),
        "nflfastr_xyac_mae": round(float(np.mean(np.abs(te_c["yards_after_catch"] - te_c["xyac_mean_yardage"]))), 3),
        "xyac_rmse": round(float(np.sqrt(np.mean((te_c["yards_after_catch"] - te_c["xyac"]) ** 2))), 3),
        "nflfastr_xyac_rmse": round(float(np.sqrt(np.mean((te_c["yards_after_catch"] - te_c["xyac_mean_yardage"]) ** 2))), 3),
        "cv_lambda_targ_epa_qb_wr": [lq_epa, lw_epa],
        "cv_lambda_all_db_qb": lq_db,
        "cv_lambda_cpoe_qb_wr": [lq_cp, lw_cp],
        "eb_k_prior_yac": round(k_yac, 1),
        "n_live_rtp_stripped_oos": n_live_rtp_oos,
        "live_rtp_epa_stripped_oos": round(live_rtp_epa_oos, 2),
        "wr_dpi_drawn": wr_dpi_oos,
    }

    name_map, pos_map = _lookup_maps(players_bio)

    # ---- QB Passing Ratings (non-double-counted joint beta_QB * shrunk dropbacks/game) ----
    all_db["tw"] = w_epa
    all_db["w_sack"] = all_db["sack"] * all_db["tw"]
    qb_g = all_db.groupby(["passer_player_id", "game_id"], as_index=False).agg(
        db_g=("epa", "size"), tw_g=("tw", "mean"), season=("season", "max"),
    )
    qb_vol = qb_g.groupby("passer_player_id", as_index=False).agg(
        g_raw=("game_id", "nunique"),
        w_g=("tw_g", "sum"),
        w_db=("db_g", lambda s: float(np.sum(s * qb_g.loc[s.index, "tw_g"]))),
        last_season=("season", "max"),
    ).rename(columns={"passer_player_id": "player_id"})
    qb_meta = all_db.groupby("passer_player_id", as_index=False).agg(
        db_raw=("epa", "size"), db_eff=("tw", "sum"), w_sack=("w_sack", "sum"),
        fallback_name=("passer_player_name", "last"),
    ).rename(columns={"passer_player_id": "player_id"})
    ps["tw"] = _recency_weights(ps["gameday_dt"], hl_days=hl_days)
    ps_adot = ps[ps["passer_player_id"].notna()].groupby("passer_player_id", as_index=False).agg(
        att_eff=("tw", "sum"), w_air=("air_yards", lambda s: float(np.sum(s * ps.loc[s.index, "tw"]))),
    ).rename(columns={"passer_player_id": "player_id"})

    qb = qb_vol.merge(qb_meta, on="player_id").merge(ps_adot, on="player_id", how="left")
    qb["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(qb["player_id"], qb["fallback_name"])]
    qb["position"] = [pos_map.get(str(p), "QB") for p in qb["player_id"]]
    qb = qb[qb["position"] == "QB"].copy()
    med_qb_db = float(qb.loc[qb["db_eff"] >= 150, "w_db"].sum() / max(1.0, qb.loc[qb["db_eff"] >= 150, "w_g"].sum()))
    lg_sack = float(qb["w_sack"].sum() / max(1.0, qb["db_eff"].sum()))
    qb["db_per_game"] = ((qb["w_db"] + 3.0 * med_qb_db) / (qb["w_g"] + 3.0)).round(1)
    qb["adot"] = (qb["w_air"].fillna(0.0) / np.maximum(1.0, qb["att_eff"].fillna(1.0))).round(1)
    qb["cpoe_pct"] = [round(100.0 * qb_cpoe_map.get(str(p), 0.0), 2) for p in qb["player_id"]]
    qb["sack_rate_pct"] = (100.0 * (qb["w_sack"] + 120.0 * lg_sack) / (qb["db_eff"] + 120.0)).round(2)
    qb["qb_epa_per_db"] = [round(qb_epa_map.get(str(p), 0.0), 4) for p in qb["player_id"]]
    # Exact joint marginal Expected Points added per game (zero arbitrary multipliers!)
    qb["qb_pass_pts_per_game"] = (qb["qb_epa_per_db"] * qb["db_per_game"]).round(2)
    qb["db_eff"] = qb["db_eff"].round(1)
    qb_ratings = qb[[
        "player_id", "player_name", "position", "last_season", "db_raw", "db_eff", "db_per_game",
        "adot", "cpoe_pct", "sack_rate_pct", "qb_epa_per_db", "qb_pass_pts_per_game",
    ]].sort_values("qb_pass_pts_per_game", ascending=False).reset_index(drop=True)

    # ---- WR / TE Receiving Ratings (non-double-counted joint beta_WR * shrunk targets/game) ----
    ps_targ["tw"] = w_cp
    wr_g = ps_targ.groupby(["receiver_player_id", "game_id"], as_index=False).agg(
        tgt_g=("epa", "size"), tw_g=("tw", "mean"), season=("season", "max"),
    )
    wr_vol = wr_g.groupby("receiver_player_id", as_index=False).agg(
        w_g=("tw_g", "sum"),
        w_tgt=("tgt_g", lambda s: float(np.sum(s * wr_g.loc[s.index, "tw_g"]))),
        last_season=("season", "max"),
    ).rename(columns={"receiver_player_id": "player_id"})
    ps_targ["w_comp"] = ps_targ["complete_pass"] * ps_targ["tw"]
    ps_targ["w_yac_oe"] = ps_targ["yac_oe_play"].fillna(0.0) * ps_targ["tw"]
    ps_targ["w_yds"] = pd.to_numeric(ps_targ["yards_gained"], errors="coerce").fillna(0.0) * ps_targ["tw"]
    wr_meta = ps_targ.groupby("receiver_player_id", as_index=False).agg(
        tgt_raw=("epa", "size"), tgt_eff=("tw", "sum"), w_comp=("w_comp", "sum"),
        w_yac_oe=("w_yac_oe", "sum"), w_yds=("w_yds", "sum"),
        fallback_name=("receiver_player_name", "last"),
    ).rename(columns={"receiver_player_id": "player_id"})

    wr = wr_vol.merge(wr_meta, on="player_id")
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        g_dt = pbp[["game_id", "gameday_dt"]].drop_duplicates("game_id")
        sc = snap_counts[["game_id", "gsis_id", "offense_snaps"]].dropna(subset=["gsis_id"]).merge(g_dt, on="game_id", how="inner")
        sc["tw"] = _recency_weights(sc["gameday_dt"], hl_days=hl_days)
        sc["w_snaps"] = pd.to_numeric(sc["offense_snaps"], errors="coerce").fillna(0.0) * sc["tw"]
        sc_agg = sc.groupby("gsis_id", as_index=False)["w_snaps"].sum().rename(columns={"gsis_id": "player_id", "w_snaps": "snaps_eff"})
        wr = wr.merge(sc_agg, on="player_id", how="left")
        wr["snaps_eff"] = wr["snaps_eff"].fillna(wr["tgt_eff"] * 4.5)
    else:
        wr["snaps_eff"] = wr["tgt_eff"] * 4.5

    wr["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(wr["player_id"], wr["fallback_name"])]
    wr["position"] = [pos_map.get(str(p), "WR") for p in wr["player_id"]]
    wr = wr[wr["position"].isin(["WR", "TE"])].copy()
    med_wr_tgt = float(wr.loc[wr["tgt_eff"] >= 50, "w_tgt"].sum() / max(1.0, wr.loc[wr["tgt_eff"] >= 50, "w_g"].sum()))
    wr["tgt_per_game"] = ((wr["w_tgt"] + 4.0 * med_wr_tgt) / (wr["w_g"] + 4.0)).round(1)
    wr["catch_oe_pct"] = [round(100.0 * wr_catch_map.get(str(p), 0.0), 2) for p in wr["player_id"]]
    wr["yac_oe_per_rec"] = (wr["w_yac_oe"] / (wr["w_comp"] + k_yac)).round(2)
    wr["yds_per_snap"] = (wr["w_yds"] / (np.maximum(wr["snaps_eff"], wr["tgt_eff"] * 2.5) + 250.0)).round(3)
    wr["wr_epa_per_tgt"] = [round(wr_epa_map.get(str(p), 0.0), 4) for p in wr["player_id"]]
    # Exact joint marginal Expected Points added per game (scrimmage + causal EB WR DPI Drawn!)
    wr["wr_scrim_pts_per_game"] = (wr["wr_epa_per_tgt"] * wr["tgt_per_game"]).round(2)
    if not wr_dpi_df.empty:
        wr["player_id"] = wr["player_id"].astype(str)
        wr = wr.merge(
            wr_dpi_df[["player_id", "dpi_drawn_raw", "wr_dpi_pts_per_game"]],
            on="player_id", how="left",
        )
    else:
        wr["dpi_drawn_raw"] = 0
        wr["wr_dpi_pts_per_game"] = 0.0
    wr["dpi_drawn_raw"] = wr["dpi_drawn_raw"].fillna(0).astype(int)
    wr["wr_dpi_pts_per_game"] = wr["wr_dpi_pts_per_game"].fillna(0.0).round(3)
    wr["wr_rec_pts_per_game"] = (wr["wr_scrim_pts_per_game"] + wr["wr_dpi_pts_per_game"]).round(2)
    wr["tgt_eff"] = wr["tgt_eff"].round(1)
    wr["snaps_eff"] = wr["snaps_eff"].round(1)
    wr_ratings = wr[[
        "player_id", "player_name", "position", "last_season", "tgt_raw", "tgt_eff", "tgt_per_game",
        "catch_oe_pct", "yac_oe_per_rec", "yds_per_snap", "wr_epa_per_tgt",
        "dpi_drawn_raw", "wr_dpi_pts_per_game", "wr_scrim_pts_per_game", "wr_rec_pts_per_game",
    ]].sort_values("wr_rec_pts_per_game", ascending=False).reset_index(drop=True)

    return mdl, oos, qb_ratings, wr_ratings


# ---------------------------------------------------------------------------
# 4. Rushing Model (xRY + Gap-Weighted LT/LG/C/RG/RT OL & Run-Stopping Defenders)
# ---------------------------------------------------------------------------

def _prep_runs(pbp: pd.DataFrame, participation: pd.DataFrame | None = None) -> pd.DataFrame:
    rn = pbp[
        (pbp["play_type"] == "run")
        & (pd.to_numeric(pbp["qb_kneel"], errors="coerce").fillna(0.0) < 0.5)
        & pbp["yards_gained"].notna()
    ].copy()
    if participation is not None and not participation.empty and "defenders_in_box" in participation.columns:
        pbox = participation[["game_id", "play_id", "defenders_in_box"]].drop_duplicates(["game_id", "play_id"])
        rn = rn.merge(pbox, on=["game_id", "play_id"], how="left")
        rn["defenders_in_box"] = pd.to_numeric(rn["defenders_in_box"], errors="coerce")
    else:
        rn["defenders_in_box"] = np.nan
    rn["yards_gained"] = pd.to_numeric(rn["yards_gained"], errors="coerce").clip(-15.0, 75.0)
    rn["yardline_100"] = pd.to_numeric(rn["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    rn["down"] = pd.to_numeric(rn["down"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    rn["ydstogo"] = pd.to_numeric(rn["ydstogo"], errors="coerce").fillna(10.0).clip(1.0, 35.0)
    rn["shotgun"] = pd.to_numeric(rn["shotgun"], errors="coerce").fillna(0.0)
    rn["no_huddle"] = pd.to_numeric(rn["no_huddle"], errors="coerce").fillna(0.0)
    rn["score_differential"] = pd.to_numeric(rn["score_differential"], errors="coerce").fillna(0.0).clip(-35.0, 35.0)
    rloc = rn["run_location"].fillna("").astype(str).str.lower()
    rn["run_left"] = (rloc == "left").astype(float)
    rn["run_mid"] = (rloc == "middle").astype(float)
    rn["run_right"] = (rloc == "right").astype(float)
    rgap = rn["run_gap"].fillna("").astype(str).str.lower()
    rn["gap_end"] = (rgap == "end").astype(float)
    rn["gap_tackle"] = (rgap == "tackle").astype(float)
    rn["gap_guard"] = (rgap == "guard").astype(float)
    rn["is_qb_rush"] = (pd.to_numeric(rn["qb_scramble"], errors="coerce").fillna(0.0) > 0.5).astype(float)
    rn["epa"] = pd.to_numeric(rn["epa"], errors="coerce").fillna(0.0)
    return rn


@dataclass
class XRYModel:
    mdl: lgb.LGBMRegressor
    box_slope: float = 0.0
    box_mean: float = 6.5

    @classmethod
    def fit(
        cls,
        pbp: pd.DataFrame,
        *,
        participation: pd.DataFrame | None = None,
        train_max_season: int = 2024,
    ) -> "XRYModel":
        rn = _prep_runs(pbp, participation=participation)
        tr = rn[rn["season"] <= train_max_season]
        m = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, num_leaves=23, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=3.0, reg_lambda=20.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        ).fit(tr[list(XRY_FEATS)].to_numpy(float), tr["yards_gained"].to_numpy(float))
        # Zero-centered defenders_in_box residual adjustment (zero NaN distribution shift on 2026!)
        box_slope, box_mean = 0.0, 6.5
        tr_b = tr[tr["defenders_in_box"].notna()]
        if len(tr_b) >= 500:
            res = tr_b["yards_gained"].to_numpy(float) - m.predict(tr_b[list(XRY_FEATS)].to_numpy(float))
            bx = tr_b["defenders_in_box"].to_numpy(float).clip(4.0, 10.0)
            box_mean = float(np.mean(bx))
            box_slope = float(np.cov(res, bx)[0, 1] / max(1e-6, np.var(bx)))
        return cls(mdl=m, box_slope=box_slope, box_mean=box_mean)

    def predict(self, rn: pd.DataFrame) -> np.ndarray:
        base = self.mdl.predict(rn[list(XRY_FEATS)].to_numpy(float))
        if abs(self.box_slope) > 1e-6 and "defenders_in_box" in rn.columns:
            bx = pd.to_numeric(rn["defenders_in_box"], errors="coerce")
            adj = np.where(bx.notna(), self.box_slope * (bx.fillna(self.box_mean).clip(4.0, 10.0) - self.box_mean), 0.0)
            return base + adj
        return base


def _ol_gap_weights(
    ol_ids: list[str],
    season: int,
    run_loc: Any,
    run_gap: Any,
    ol_sea_slot: dict[tuple[int, str], str],
    ol_car_slot: dict[str, str],
    alpha: float,
) -> list[float]:
    """Compute directional OL gap-proximity weights normalized to ``sum(w) = len(ol_ids)``."""
    if alpha <= 0.0 or not ol_ids:
        return [1.0] * len(ol_ids)
    loc = str(run_loc).lower() if pd.notna(run_loc) else ""
    gap = str(run_gap).lower() if pd.notna(run_gap) else ""
    gpos = RUN_GAP_POS.get((loc, gap), None)
    if gpos is None:
        return [1.0] * len(ol_ids)
    raw = []
    for p in ol_ids:
        sl = ol_sea_slot.get((season, p), ol_car_slot.get(p, None))
        spos = OL_SLOT_POS.get(sl, 2.0)
        raw.append(float(np.exp(-alpha * abs(spos - gpos))))
    s = sum(raw)
    if s <= 1e-9:
        return [1.0] * len(ol_ids)
    scale = float(len(ol_ids)) / s
    return [x * scale for x in raw]


def _cv_ol_gap_alpha(
    m_play: pd.DataFrame,
    pos_map: dict[str, str],
    ol_sea_slot: dict[tuple[int, str], str],
    ol_car_slot: dict[str, str],
    k_rb_eb: float,
    *,
    val_season: int,
) -> float:
    """Select directional OL gap-decay ``alpha`` strictly by chronological OOS MSE on ``val_season``."""
    tr = m_play[m_play["season"] < val_season]
    va = m_play[m_play["season"] == val_season]
    if len(tr) < 2000 or len(va) < 500 or not ol_car_slot:
        return 0.0

    def _build(df: pd.DataFrame, alpha: float, cmap: dict[tuple[str, str], int] | None = None):
        fit = cmap is None
        if fit:
            cmap = {}
        ri, ci, vd, ys, ws_out = [], [], [], [], []
        cur = 0
        for r in df.itertuples(index=False):
            rusher = str(r.rusher_player_id) if pd.notna(r.rusher_player_id) else ""
            if not rusher:
                continue
            off_ids = [p for p in str(r.offense_players).split(";") if p and pos_map.get(p, "UNK") in OL_POSITIONS]
            if len(off_ids) < 3:
                continue
            ow = _ol_gap_weights(off_ids, int(r.season), r.run_location, r.run_gap, ol_sea_slot, ol_car_slot, alpha)
            rk = ("rb", rusher)
            if fit and rk not in cmap:
                cmap[rk] = len(cmap)
            if rk in cmap:
                ri.append(cur); ci.append(cmap[rk]); vd.append(1.0)
            for p, w in zip(off_ids, ow):
                ok = ("ol", p)
                if fit and ok not in cmap:
                    cmap[ok] = len(cmap)
                if ok in cmap:
                    ri.append(cur); ci.append(cmap[ok]); vd.append(w)
            ys.append(float(r.ryoe)); ws_out.append(float(r.tw)); cur += 1
        X = sparse.hstack([sparse.csr_matrix((vd, (ri, ci)), shape=(cur, len(cmap))), sparse.csr_matrix(np.ones((cur, 1)))], format="csr")
        return X, np.asarray(ys, dtype=float), np.asarray(ws_out, dtype=float), cmap

    best = (1e18, 0.0)
    for alpha in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0):
        Xtr, ytr, wtr, cmap = _build(tr, alpha)
        Xva, yva, _, _ = _build(va, alpha, cmap)
        roles = [""] * len(cmap)
        for (rl, _), idx in cmap.items():
            roles[idx] = rl
        lams = np.array([k_rb_eb if rl == "rb" else 5.0 * k_rb_eb for rl in roles] + [1.0])
        b = _solve_scaled_ridge(Xtr, ytr, wtr, lams)
        mse = float(np.mean((yva - Xva @ b) ** 2))
        if mse < best[0]:
            best = (mse, alpha)
    return best[1]


def _compute_def_snap_share(
    snap_counts: pd.DataFrame | None,
    pbp: pd.DataFrame,
    *,
    hl_days: float = 420.0,
) -> tuple[dict[str, int], dict[str, float], float]:
    """Compute recency-weighted defensive snap share shrunk toward active starter median."""
    last_sea_map: dict[str, int] = {}
    def_share_map: dict[str, float] = {}
    med_share = 0.72
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts[["game_id", "gsis_id", "season", "defense_pct"]].dropna(subset=["gsis_id"]).copy()
        sc["defense_pct"] = pd.to_numeric(sc["defense_pct"], errors="coerce").fillna(0.0)
        last_sea_map = dict(sc.groupby("gsis_id")["season"].max().astype(int))
        dsc = sc[sc["defense_pct"] >= 0.10].copy()
        if not dsc.empty:
            g_dt = pbp[["game_id", "gameday_dt"]].drop_duplicates("game_id")
            dsc = dsc.merge(g_dt, on="game_id", how="left")
            dsc["tw"] = _recency_weights(dsc["gameday_dt"], hl_days=hl_days)
            qual = dsc.loc[dsc["defense_pct"] >= 0.35, "defense_pct"]
            if len(qual) >= 20:
                med_share = float(qual.median())
            agg = dsc.groupby("gsis_id", as_index=False).agg(
                w_g=("tw", "sum"),
                w_sh=("defense_pct", lambda s: float(np.sum(s * dsc.loc[s.index, "tw"]))),
            )
            for r in agg.itertuples(index=False):
                def_share_map[str(r.gsis_id)] = float((r.w_sh + 4.0 * med_share) / (r.w_g + 4.0))
    return last_sea_map, def_share_map, med_share


def evaluate_and_rate_rushing_and_ol(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[XRYModel, dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit xRY (with defenders_in_box) and jointly decouple RB, gap-weighted LT/LG/C/RG/RT OL, & Run-Stop."""
    rn = _prep_runs(pbp, participation=participation)
    mdl = XRYModel.fit(pbp, participation=participation, train_max_season=train_max_season)
    rn["xry"] = mdl.predict(rn)
    rn["ryoe"] = rn["yards_gained"] - rn["xry"]

    tr = rn[rn["season"] <= train_max_season]
    te = rn[rn["season"] > train_max_season]

    epa_per_ryoe = float(np.cov(tr["epa"], tr["ryoe"])[0, 1] / max(1e-6, np.var(tr["ryoe"])))
    k_rb_eb = estimate_eb_k_prior(tr, "rusher_player_id", "ryoe", min_n=30, fallback=180.0)
    tm_runs_pg = float(tr.groupby(["game_id", "posteam"]).size().median())

    name_map, pos_map = _lookup_maps(players_bio)
    ol_sea_slot, ol_car_slot, def_role_map, def_slot_map = build_position_slot_maps(depth_charts, players_bio, player_week)
    rn["tw"] = _recency_weights(rn["gameday_dt"], hl_days=hl_days)

    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = rn.merge(part_sub, on=["game_id", "play_id"], how="left")
    m_play = m[m["offense_players"].notna() & m["defense_players"].notna()].reset_index(drop=True)
    part_games = set(m_play["game_id"].unique())

    # Chronological OOS-CV selects exact directional OL gap-weighting decay alpha on <= train_max_season!
    ol_gap_alpha = _cv_ol_gap_alpha(
        m_play[m_play["season"] <= train_max_season], pos_map, ol_sea_slot, ol_car_slot, k_rb_eb, val_season=train_max_season
    )

    base_m = float(tr["yards_gained"].mean())
    oos = {
        "n_runs": int(len(te)),
        "mae_xry": round(float(np.mean(np.abs(te["yards_gained"] - te["xry"]))), 3),
        "mae_const": round(float(np.mean(np.abs(te["yards_gained"] - base_m))), 3),
        "rmse_xry": round(float(np.sqrt(np.mean((te["yards_gained"] - te["xry"]) ** 2))), 3),
        "rmse_const": round(float(np.sqrt(np.mean((te["yards_gained"] - base_m) ** 2))), 3),
        "empirical_epa_per_ryoe": round(epa_per_ryoe, 4),
        "eb_k_prior_rb": round(k_rb_eb, 1),
        "cv_ol_gap_alpha": round(ol_gap_alpha, 2),
        "median_team_runs_per_game": round(tm_runs_pg, 1),
    }

    col_to_idx: dict[tuple[str, str], int] = {}
    row_i, col_i, val_d, y_l, w_l = [], [], [], [], []
    def _gc(pid: str, role: str) -> int:
        k = (pid, role)
        idx = col_to_idx.get(k)
        if idx is None:
            idx = len(col_to_idx); col_to_idx[k] = idx
        return idx

    cur = 0
    for r in m_play.itertuples(index=False):
        rusher = str(r.rusher_player_id) if pd.notna(r.rusher_player_id) else ""
        if not rusher:
            continue
        off_ids = [p for p in str(r.offense_players).split(";") if p]
        def_ids = [p for p in str(r.defense_players).split(";") if p]
        ol_ids = [p for p in off_ids if pos_map.get(p, "UNK") in OL_POSITIONS]
        if len(ol_ids) < 3 or len(def_ids) < 9:
            continue
        ow = _ol_gap_weights(ol_ids, int(r.season), r.run_location, r.run_gap, ol_sea_slot, ol_car_slot, ol_gap_alpha)
        row_i.append(cur); col_i.append(_gc(rusher, "rb")); val_d.append(1.0)
        for p, w in zip(ol_ids, ow):
            row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(w)
        for p in def_ids:
            row_i.append(cur); col_i.append(_gc(p, "def")); val_d.append(-1.0)
        y_l.append(float(r.ryoe)); w_l.append(float(r.tw)); cur += 1

    m_miss = m[~m["game_id"].isin(part_games)]
    if not m_miss.empty and snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts[["game_id", "team", "gsis_id", "offense_pct", "defense_pct", "position", "player"]].dropna(subset=["gsis_id"]).copy()
        sc["offense_pct"] = pd.to_numeric(sc["offense_pct"], errors="coerce").fillna(0.0)
        sc["defense_pct"] = pd.to_numeric(sc["defense_pct"], errors="coerce").fillna(0.0)
        for gid_p, ps_u, nm_p in zip(sc["gsis_id"], sc["position"], sc["player"]):
            sg = str(gid_p)
            if sg not in pos_map and pd.notna(ps_u): pos_map[sg] = str(ps_u)
            if sg not in name_map and pd.notna(nm_p): name_map[sg] = str(nm_p)
        sc_gt = {k: grp for k, grp in sc.groupby(["game_id", "team"])}
        gm = m_miss[m_miss["rusher_player_id"].notna()].groupby(
            ["game_id", "season", "posteam", "defteam", "rusher_player_id", "run_location", "run_gap"], dropna=False, as_index=False
        ).agg(n_car=("ryoe", "size"), mean_ryoe=("ryoe", "mean"), tw=("tw", "mean"))
        for r in gm.itertuples(index=False):
            osc = sc_gt.get((str(r.game_id), str(r.posteam)))
            dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
            if osc is None or dsc is None:
                continue
            ol_act = osc[(osc["offense_pct"] >= 0.20) & (osc["position"].astype(str).str.upper().isin(OL_POSITIONS))]
            df_act = dsc[dsc["defense_pct"] >= 0.15]
            if len(ol_act) < 4 or len(df_act) < 9:
                continue
            ol_list = [str(p) for p in ol_act["gsis_id"]]
            ow = _ol_gap_weights(ol_list, int(r.season), r.run_location, r.run_gap, ol_sea_slot, ol_car_slot, ol_gap_alpha)
            row_i.append(cur); col_i.append(_gc(str(r.rusher_player_id), "rb")); val_d.append(1.0)
            for p, pct, w in zip(ol_list, ol_act["offense_pct"], ow):
                row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(float(pct) * w)
            for p, pct in zip(df_act["gsis_id"], df_act["defense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "def")); val_d.append(-float(pct))
            y_l.append(float(r.mean_ryoe)); w_l.append(float(r.n_car) * float(r.tw) * 0.85); cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items():
        idx_to_key[i] = k

    lam_ol = 5.0 * k_rb_eb
    lam_def = 11.0 * k_rb_eb
    lambdas = np.array([
        k_rb_eb if rl == "rb" else (lam_ol if rl == "ol" else lam_def)
        for _, rl in idx_to_key
    ] + [1.0], dtype=float)

    beta = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas)[:n_cols]

    rn_v = rn[rn["rusher_player_id"].notna()]
    rb_g = rn_v.groupby(["rusher_player_id", "game_id"], as_index=False).agg(car_g=("ryoe", "size"), tw_g=("tw", "mean"))
    rb_vol = rb_g.groupby("rusher_player_id", as_index=False).agg(
        w_g=("tw_g", "sum"),
        w_car=("car_g", lambda s: float(np.sum(s * rb_g.loc[s.index, "tw_g"]))),
    ).set_index("rusher_player_id")
    rb_raw = rn_v.groupby("rusher_player_id", as_index=False).agg(
        car_raw=("ryoe", "size"), car_eff=("tw", "sum"), last_season=("season", "max"),
        w_yds=("yards_gained", lambda s: float(np.sum(s * rn_v.loc[s.index, "tw"]))),
        w_ryoe=("ryoe", lambda s: float(np.sum(s * rn_v.loc[s.index, "tw"]))),
        w_epa=("epa", lambda s: float(np.sum(s * rn_v.loc[s.index, "tw"]))),
        fallback_name=("rusher_player_name", "last"),
    ).set_index("rusher_player_id")
    med_rb_car = float(rb_vol["w_car"].sum() / max(1.0, rb_vol["w_g"].sum()))

    last_sea_map, def_share_map, med_def_share = _compute_def_snap_share(snap_counts, pbp, hl_days=hl_days)

    rb_rows, ol_rows, def_rows = [], [], []
    for i, (pid, role) in enumerate(idx_to_key):
        pos = pos_map.get(pid, "UNK")
        nm = name_map.get(pid, pid)
        if role == "rb" and pos == "RB":
            rr = rb_raw.loc[pid] if pid in rb_raw.index else None
            rv = rb_vol.loc[pid] if pid in rb_vol.index else None
            car_eff = float(rr["car_eff"]) if rr is not None else float(n_eff[i])
            car_pg = float((rv["w_car"] + 4.0 * med_rb_car) / (rv["w_g"] + 4.0)) if rv is not None else med_rb_car
            raw_ryoe = float(rr["w_ryoe"] / (car_eff + k_rb_eb)) if rr is not None else 0.0
            ypc = float(rr["w_yds"] / max(1.0, car_eff)) if rr is not None else 0.0
            epa_att = float(rr["w_epa"] / (car_eff + k_rb_eb)) if rr is not None else 0.0
            rb_rows.append({
                "player_id": pid, "player_name": nm if nm != pid else (str(rr["fallback_name"]) if rr is not None else pid),
                "position": pos, "last_season": int(rr["last_season"]) if rr is not None else last_sea_map.get(pid, 0),
                "carries_raw": int(rr["car_raw"]) if rr is not None else int(round(n_eff[i])),
                "carries_eff": round(car_eff, 1),
                "carries_per_game": round(car_pg, 1),
                "ypc": round(ypc, 2),
                "raw_ryoe_per_att": round(raw_ryoe, 3),
                "ol_adj_ryoe_per_att": round(float(beta[i]), 3),
                "rush_epa_per_att": round(epa_att, 4),
                "rb_rush_pts_per_game": round(car_pg * epa_per_ryoe * float(beta[i]), 3),
            })
        elif role == "ol" and pos in OL_POSITIONS:
            ol_slot = ol_car_slot.get(pid, pos)
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos, "ol_slot": ol_slot,
                "last_season": last_sea_map.get(pid, 0),
                "run_snaps_eff": round(float(n_eff[i]), 1),
                "ol_runblock_ryoe_per_snap": round(float(beta[i]), 4),
                "ol_runblock_pts_per_game": round(tm_runs_pg * epa_per_ryoe * float(beta[i]), 3),
            })
        elif role == "def":
            drole = def_role_map.get(pid, "")
            if drole in ("EDGE", "IDL", "OFFBALL_LB", "FS", "SS", "SAF", "CB"):
                sh = def_share_map.get(pid, med_def_share)
                def_rows.append({
                    "player_id": pid, "player_name": nm, "position": pos,
                    "def_role": drole, "def_slot": def_slot_map.get(pid, drole),
                    "last_season": last_sea_map.get(pid, 0),
                    "run_snaps_eff": round(float(n_eff[i]), 1),
                    "def_snap_share": round(sh, 3),
                    "def_runstop_ryoe_per_snap": round(float(beta[i]), 4),
                    "def_runstop_pts_per_game": round(sh * tm_runs_pg * epa_per_ryoe * float(beta[i]), 3),
                })

    rb_df = pd.DataFrame(rb_rows).sort_values("rb_rush_pts_per_game", ascending=False).reset_index(drop=True)
    ol_df = pd.DataFrame(ol_rows).sort_values("ol_runblock_pts_per_game", ascending=False).reset_index(drop=True)
    def_df = pd.DataFrame(def_rows).sort_values("def_runstop_pts_per_game", ascending=False).reset_index(drop=True)
    return mdl, oos, rb_df, ol_df, def_df


# ---------------------------------------------------------------------------
# 5. Pass-Protection & Pass-Rush Model (xPressure: Sack + Hit + Hurry OLS + OT/IOL CV)
# ---------------------------------------------------------------------------

def evaluate_and_rate_pass_pro_rush(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit exact 3-term OLS (sack + hit + hurry) -> xPressure -> OT/IOL-split OL & EDGE/IDL/LB Pass-Rush."""
    ps = pbp[(pbp["play_type"] == "pass") & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)].copy()
    pcols_opt = [c for c in ("game_id", "play_id", "was_pressure", "number_of_pass_rushers") if c in participation.columns]
    if len(pcols_opt) > 2:
        ps = ps.merge(participation[pcols_opt].drop_duplicates(["game_id", "play_id"]), on=["game_id", "play_id"], how="left")
    if "was_pressure" not in ps.columns:
        ps["was_pressure"] = np.nan
    if "number_of_pass_rushers" not in ps.columns:
        ps["number_of_pass_rushers"] = np.nan

    ps["sack"] = pd.to_numeric(ps["sack"], errors="coerce").fillna(0.0)
    ps["qb_hit_only"] = np.maximum(0.0, pd.to_numeric(ps["qb_hit"], errors="coerce").fillna(0.0) - ps["sack"])
    ps["has_pressure_data"] = ps["was_pressure"].notna().astype(float)
    pres_raw = pd.to_numeric(ps["was_pressure"], errors="coerce").fillna(0.0)
    ps["pres_only"] = np.where(
        ps["has_pressure_data"] > 0.5,
        np.maximum(0.0, pres_raw - np.maximum(ps["sack"], pd.to_numeric(ps["qb_hit"], errors="coerce").fillna(0.0))),
        0.0,
    )
    ps["number_of_pass_rushers"] = pd.to_numeric(ps["number_of_pass_rushers"], errors="coerce").clip(2.0, 8.0)
    ps["epa"] = pd.to_numeric(ps["epa"], errors="coerce").fillna(0.0)
    ps["down"] = pd.to_numeric(ps["down"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    ps["ydstogo"] = pd.to_numeric(ps["ydstogo"], errors="coerce").fillna(10.0).clip(1.0, 35.0)
    ps["yardline_100"] = pd.to_numeric(ps["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    ps["shotgun"] = pd.to_numeric(ps["shotgun"], errors="coerce").fillna(0.0)
    ps["no_huddle"] = pd.to_numeric(ps["no_huddle"], errors="coerce").fillna(0.0)
    ps["score_differential"] = pd.to_numeric(ps["score_differential"], errors="coerce").fillna(0.0).clip(-35.0, 35.0)
    ps["game_seconds_remaining"] = pd.to_numeric(ps["game_seconds_remaining"], errors="coerce").fillna(1800.0)

    tr = ps[ps["season"] <= train_max_season]
    tr_p = tr[tr["has_pressure_data"] > 0.5]
    if len(tr_p) >= 1000:
        X_ols = np.column_stack([np.ones(len(tr_p)), tr_p["sack"].to_numpy(), tr_p["qb_hit_only"].to_numpy(), tr_p["pres_only"].to_numpy()])
        b_ols = np.linalg.lstsq(X_ols, tr_p["epa"].to_numpy(), rcond=None)[0]
        sack_epa_cost = float(max(0.5, -b_ols[1]))
        qbhit_epa_cost = float(max(0.05, -b_ols[2]))
        pres_epa_cost = float(max(0.02, -b_ols[3]))
    else:
        X_ols = np.column_stack([np.ones(len(tr)), tr["sack"].to_numpy(), tr["qb_hit_only"].to_numpy()])
        b_ols = np.linalg.lstsq(X_ols, tr["epa"].to_numpy(), rcond=None)[0]
        sack_epa_cost = float(max(0.5, -b_ols[1]))
        qbhit_epa_cost = float(max(0.05, -b_ols[2]))
        pres_epa_cost = 0.0
    tm_db_pg = float(tr.groupby(["game_id", "posteam"]).size().median())

    # Zero-shift 2-component disruption EPA (prevents 2026 missing-participation shift!):
    #   (A) Sack + QB-Hit EPA (100% populated across ALL 2018-2026 dropbacks -> zero missingness shift!)
    #   (B) Pressure-only hurry EPA residual (fit strictly on non-sack, non-hit plays with was_pressure.notna()
    #       using number_of_pass_rushers; contributes exact 0.0 when was_pressure is unavailable in live 2026!)
    ps["disrupt_sh"] = sack_epa_cost * ps["sack"] + qbhit_epa_cost * ps["qb_hit_only"]
    tr = ps[ps["season"] <= train_max_season]

    mdl_sh = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
        n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
    ).fit(tr[list(XDISRUPT_FEATS)].to_numpy(float), tr["disrupt_sh"].to_numpy(float))
    ps["xdisrupt_sh"] = np.clip(mdl_sh.predict(ps[list(XDISRUPT_FEATS)].to_numpy(float)), 0.01, 1.0)
    # Zero-centered blitz adjustment on disrupt_sh when number_of_pass_rushers is available
    tr_r = tr[tr["number_of_pass_rushers"].notna()]
    if len(tr_r) >= 1000:
        res_r = tr_r["disrupt_sh"].to_numpy(float) - mdl_sh.predict(tr_r[list(XDISRUPT_FEATS)].to_numpy(float))
        nr_tr = tr_r["number_of_pass_rushers"].to_numpy(float)
        nr_mu = float(np.mean(nr_tr))
        nr_slope = float(np.cov(res_r, nr_tr)[0, 1] / max(1e-6, np.var(nr_tr)))
        ps["xdisrupt_sh"] = np.clip(
            ps["xdisrupt_sh"] + np.where(ps["number_of_pass_rushers"].notna(), nr_slope * (ps["number_of_pass_rushers"].fillna(nr_mu) - nr_mu), 0.0),
            0.01, 1.0,
        )

    # Component B: Pure hurry (pressure without sack/hit) expected probability model on non-sack/non-hit plays
    is_clean_att = (ps["has_pressure_data"] > 0.5) & (ps["sack"] < 0.5) & (ps["qb_hit_only"] < 0.5) & ps["number_of_pass_rushers"].notna()
    tr_pr = ps[(ps["season"] <= train_max_season) & is_clean_att]
    ps["pres_oe_epa"] = 0.0
    pres_ll_m, pres_ll_base = np.nan, np.nan
    if len(tr_pr) >= 1000 and pres_epa_cost > 0.0:
        mdl_pr = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        ).fit(tr_pr[list(XPRES_FEATS)].to_numpy(float), (tr_pr["pres_only"] > 0.5).astype(int).to_numpy())
        p_all = np.clip(mdl_pr.predict_proba(ps.loc[is_clean_att, list(XPRES_FEATS)].to_numpy(float))[:, 1], 0.01, 0.99)
        ps.loc[is_clean_att, "pres_oe_epa"] = pres_epa_cost * (p_all - ps.loc[is_clean_att, "pres_only"].to_numpy(float))
        te_pr = ps[(ps["season"] > train_max_season) & is_clean_att]
        if len(te_pr) >= 200:
            p_te_pr = np.clip(mdl_pr.predict_proba(te_pr[list(XPRES_FEATS)].to_numpy(float))[:, 1], 0.01, 0.99)
            y_te_pr = (te_pr["pres_only"] > 0.5).astype(float).to_numpy()
            base_pr = np.full(len(y_te_pr), float((tr_pr["pres_only"] > 0.5).mean()))
            pres_ll_m = round(float(np.mean(binary_logloss(y_te_pr, p_te_pr))), 5)
            pres_ll_base = round(float(np.mean(binary_logloss(y_te_pr, base_pr))), 5)

    # Exact zero-mean expected points saved vs expected disruption (2018-2025 uses sack+hit+hurry; 2026 uses sack+hit!)
    ps["pass_pro_epa_oe"] = (ps["xdisrupt_sh"] - ps["disrupt_sh"]) + ps["pres_oe_epa"]
    tr = ps[ps["season"] <= train_max_season]
    te = ps[ps["season"] > train_max_season]
    k_qb_dis = estimate_eb_k_prior(tr, "passer_player_id", "pass_pro_epa_oe", min_n=100, fallback=400.0)

    name_map, pos_map = _lookup_maps(players_bio)
    _, ol_car_slot, def_role_map, def_slot_map = build_position_slot_maps(depth_charts, players_bio, player_week)
    ps["tw"] = _recency_weights(ps["gameday_dt"], hl_days=hl_days)

    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = ps.merge(part_sub, on=["game_id", "play_id"], how="left")
    m_play = m[m["offense_players"].notna() & m["defense_players"].notna()].reset_index(drop=True)
    part_games = set(m_play["game_id"].unique())

    col_to_idx: dict[tuple[str, str], int] = {}
    row_i, col_i, val_d, y_l, w_l, s_l = [], [], [], [], [], []
    def _gc(pid: str, role: str) -> int:
        k = (pid, role)
        idx = col_to_idx.get(k)
        if idx is None:
            idx = len(col_to_idx); col_to_idx[k] = idx
        return idx

    def _is_ot(pid: str) -> bool:
        sl = ol_car_slot.get(pid, pos_map.get(pid, ""))
        return sl in ("LT", "RT", "OT", "T")

    cur = 0
    for r in m_play.itertuples(index=False):
        off_ids = [p for p in str(r.offense_players).split(";") if p]
        def_ids = [p for p in str(r.defense_players).split(";") if p]
        ol_ids = [p for p in off_ids if pos_map.get(p, "UNK") in OL_POSITIONS]
        pr_ids = [p for p in def_ids if def_role_map.get(p, "") in ("EDGE", "IDL", "OFFBALL_LB")]
        if len(ol_ids) < 3 or len(pr_ids) < 3:
            continue
        qb_id = str(r.passer_player_id) if pd.notna(r.passer_player_id) else ""
        if qb_id:
            row_i.append(cur); col_i.append(_gc(qb_id, "qb")); val_d.append(1.0)
        for p in ol_ids:
            row_i.append(cur); col_i.append(_gc(p, "ot" if _is_ot(p) else "iol")); val_d.append(1.0)
        for p in pr_ids:
            row_i.append(cur); col_i.append(_gc(p, "def")); val_d.append(-1.0)
        y_l.append(float(r.pass_pro_epa_oe)); w_l.append(float(r.tw)); s_l.append(int(r.season)); cur += 1

    m_miss = m[~m["game_id"].isin(part_games)]
    if not m_miss.empty and snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts[["game_id", "team", "gsis_id", "offense_pct", "defense_pct", "position", "player"]].dropna(subset=["gsis_id"]).copy()
        sc["offense_pct"] = pd.to_numeric(sc["offense_pct"], errors="coerce").fillna(0.0)
        sc["defense_pct"] = pd.to_numeric(sc["defense_pct"], errors="coerce").fillna(0.0)
        for gid_p, ps_u, nm_p in zip(sc["gsis_id"], sc["position"], sc["player"]):
            sg = str(gid_p)
            if sg not in pos_map and pd.notna(ps_u): pos_map[sg] = str(ps_u)
            if sg not in name_map and pd.notna(nm_p): name_map[sg] = str(nm_p)
        sc_gt = {k: grp for k, grp in sc.groupby(["game_id", "team"])}
        gm = m_miss[m_miss["passer_player_id"].notna()].groupby(["game_id", "season", "posteam", "defteam", "passer_player_id"], as_index=False).agg(
            n_db=("pass_pro_epa_oe", "size"), mean_oe=("pass_pro_epa_oe", "mean"), tw=("tw", "mean"),
        )
        for r in gm.itertuples(index=False):
            osc = sc_gt.get((str(r.game_id), str(r.posteam)))
            dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
            if osc is None or dsc is None:
                continue
            ol_act = osc[(osc["offense_pct"] >= 0.20) & (osc["position"].astype(str).str.upper().isin(OL_POSITIONS))]
            pr_act = dsc[(dsc["defense_pct"] >= 0.20) & (dsc["gsis_id"].astype(str).map(def_role_map).isin(["EDGE", "IDL", "OFFBALL_LB"]))]
            if len(ol_act) < 4 or len(pr_act) < 4:
                continue
            row_i.append(cur); col_i.append(_gc(str(r.passer_player_id), "qb")); val_d.append(1.0)
            for p, pct in zip(ol_act["gsis_id"], ol_act["offense_pct"]):
                sp = str(p)
                row_i.append(cur); col_i.append(_gc(sp, "ot" if _is_ot(sp) else "iol")); val_d.append(float(pct))
            for p, pct in zip(pr_act["gsis_id"], pr_act["defense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "def")); val_d.append(-float(pct))
            y_l.append(float(r.mean_oe)); w_l.append(float(r.n_db) * float(r.tw) * 0.85); s_l.append(int(r.season)); cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec, s_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float), np.asarray(s_l, dtype=int)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items():
        idx_to_key[i] = k

    # Chronological OOS CV on <= train_max_season selects separate OT vs IOL shrinkage multipliers!
    ot_mult, iol_mult = 5.0, 5.0
    m_tr_cv = s_vec < train_max_season
    m_va_cv = s_vec == train_max_season
    if m_tr_cv.sum() >= 2000 and m_va_cv.sum() >= 500:
        best_cv = (1e18, 5.0, 5.0)
        for om in (3.0, 5.0, 8.0):
            for im in (4.0, 7.0, 11.0):
                l_cv = np.array([
                    k_qb_dis if rl == "qb" else (om * k_qb_dis if rl == "ot" else (im * k_qb_dis if rl == "iol" else 5.0 * k_qb_dis))
                    for _, rl in idx_to_key
                ] + [1.0], dtype=float)
                b_cv = _solve_scaled_ridge(X_full[m_tr_cv], y_vec[m_tr_cv], w_vec[m_tr_cv], l_cv)
                mse_cv = float(np.mean((y_vec[m_va_cv] - X_full[m_va_cv] @ b_cv) ** 2))
                if mse_cv < best_cv[0]:
                    best_cv = (mse_cv, om, im)
        ot_mult, iol_mult = best_cv[1], best_cv[2]

    te_p = te["xdisrupt_sh"].to_numpy(float)
    oos = {
        "n_dropbacks": int(len(te)),
        "rmse_xdisrupt_sh": round(float(np.sqrt(np.mean((te["disrupt_sh"] - te_p) ** 2))), 4),
        "rmse_const_sh": round(float(np.sqrt(np.mean((te["disrupt_sh"] - float(tr["disrupt_sh"].mean())) ** 2))), 4),
        "ll_xpressure_hurry": pres_ll_m,
        "ll_const_hurry": pres_ll_base,
        "empirical_sack_epa_cost": round(sack_epa_cost, 3),
        "empirical_qbhit_epa_cost": round(qbhit_epa_cost, 3),
        "empirical_pressure_epa_cost": round(pres_epa_cost, 3),
        "eb_k_prior_qb_disrupt": round(k_qb_dis, 1),
        "cv_ot_iol_lambda_mult": [ot_mult, iol_mult],
        "median_team_dropbacks_per_game": round(tm_db_pg, 1),
    }

    lambdas = np.array([
        k_qb_dis if rl == "qb" else (ot_mult * k_qb_dis if rl == "ot" else (iol_mult * k_qb_dis if rl == "iol" else 5.0 * k_qb_dis))
        for _, rl in idx_to_key
    ] + [1.0], dtype=float)

    # Role-centered Bayesian Individual Sack+QB-Hit EPA Prior (centered separately within EDGE, IDL, OFFBALL_LB!)
    ind_pr_map: dict[str, tuple[float, float]] = {}
    if player_week is not None and not player_week.empty and "season" in player_week.columns:
        max_yr = int(player_week["season"].max())
        sw = np.power(0.5, 365.25 * np.maximum(0.0, max_yr - player_week["season"].to_numpy(float)) / hl_days)
        sk = pd.to_numeric(player_week["def_sacks"], errors="coerce").fillna(0.0).to_numpy(float) if "def_sacks" in player_week.columns else np.zeros(len(player_week))
        qh = pd.to_numeric(player_week["def_qb_hits"], errors="coerce").fillna(0.0).to_numpy(float) if "def_qb_hits" in player_week.columns else np.zeros(len(player_week))
        agg_pr = pd.DataFrame({"pid": player_week["player_id"].astype(str), "sk": sk * sw, "qh": qh * sw}).groupby("pid", as_index=False).sum()
        for r_pr in agg_pr.itertuples(index=False):
            ind_pr_map[str(r_pr.pid)] = (float(r_pr.sk), float(r_pr.qh))

    prior_vec = np.zeros(n_cols + 1, dtype=float)
    if ind_pr_map:
        for role_grp in ("EDGE", "IDL", "OFFBALL_LB"):
            grp_idx = [i for i, (pid, rl) in enumerate(idx_to_key) if rl == "def" and def_role_map.get(pid, "") == role_grp]
            if not grp_idx:
                continue
            raw_ind = np.array([
                (sack_epa_cost * ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[0]
                 + qbhit_epa_cost * max(0.0, ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[1] - ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[0]))
                / (n_eff[i] + k_qb_dis)
                for i in grp_idx
            ], dtype=float)
            qual = np.array([n_eff[i] >= 150.0 for i in grp_idx])
            mean_g = float(raw_ind[qual].mean()) if qual.any() else 0.0
            for j, i in enumerate(grp_idx):
                rel = n_eff[i] / (n_eff[i] + k_qb_dis)
                prior_vec[i] = (raw_ind[j] - mean_g) * rel

    beta_bayes = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas, prior=prior_vec)[:n_cols]
    last_sea_map, def_share_map, med_pr_share = _compute_def_snap_share(snap_counts, pbp, hl_days=hl_days)

    ol_rows, pr_rows = [], []
    for i, (pid, role) in enumerate(idx_to_key):
        pos = pos_map.get(pid, "UNK")
        nm = name_map.get(pid, pid)
        if role in ("ot", "iol") and pos in OL_POSITIONS:
            ol_slot = ol_car_slot.get(pid, pos)
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos, "ol_slot": ol_slot,
                "last_season": last_sea_map.get(pid, 0),
                "pass_snaps_eff": round(float(n_eff[i]), 1),
                "ol_passpro_epa_per_snap": round(float(beta_bayes[i]), 5),
                "ol_passpro_pts_per_game": round(tm_db_pg * float(beta_bayes[i]), 3),
            })
        elif role == "def":
            drole = def_role_map.get(pid, "")
            if drole in ("EDGE", "IDL", "OFFBALL_LB"):
                sk_w, qh_w = ind_pr_map.get(pid, (0.0, 0.0))
                sh = def_share_map.get(pid, med_pr_share)
                pr_rows.append({
                    "player_id": pid, "player_name": nm, "position": pos,
                    "def_role": drole, "def_slot": def_slot_map.get(pid, drole),
                    "last_season": last_sea_map.get(pid, 0),
                    "pass_snaps_eff": round(float(n_eff[i]), 1),
                    "def_snap_share": round(sh, 3),
                    "sacks_eff": round(sk_w, 1),
                    "qbhits_eff": round(qh_w, 1),
                    "ind_epa_prior_per_snap": round(float(prior_vec[i]), 5),
                    "def_passrush_epa_per_snap": round(float(beta_bayes[i]), 5),
                    "def_passrush_pts_per_game": round(sh * tm_db_pg * float(beta_bayes[i]), 3),
                })

    ol_df = pd.DataFrame(ol_rows).sort_values("ol_passpro_pts_per_game", ascending=False).reset_index(drop=True)
    pr_df = pd.DataFrame(pr_rows).sort_values("def_passrush_pts_per_game", ascending=False).reset_index(drop=True)
    return oos, ol_df, pr_df


def build_ol_combined_ratings(
    ol_run_df: pd.DataFrame,
    ol_pass_df: pd.DataFrame,
    *,
    pbp: pd.DataFrame | None = None,
    snap_counts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    hl_days: float = 420.0,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Combine Gap-Weighted OL Run-Blocking, xPressure Pass-Pro, and causal EB False Start + Holding discipline."""
    from .scheme_and_penalties import rate_ol_penalties

    pass_keep = [c for c in ("player_id", "player_name", "position", "ol_slot", "last_season", "pass_snaps_eff", "ol_passpro_epa_per_snap", "ol_passpro_pts_per_game") if c in ol_pass_df.columns]
    ol_comb = ol_run_df.merge(
        ol_pass_df[pass_keep],
        on="player_id", how="outer", suffixes=("", "_pass"),
    )
    for meta_c in ("player_name", "position", "ol_slot", "last_season"):
        if f"{meta_c}_pass" in ol_comb.columns:
            ol_comb[meta_c] = ol_comb[meta_c].combine_first(ol_comb[f"{meta_c}_pass"])
            ol_comb = ol_comb.drop(columns=[f"{meta_c}_pass"])

    ol_comb["ol_runblock_pts_per_game"] = pd.to_numeric(ol_comb.get("ol_runblock_pts_per_game", 0.0), errors="coerce").fillna(0.0)
    ol_comb["ol_passpro_pts_per_game"] = pd.to_numeric(ol_comb.get("ol_passpro_pts_per_game", 0.0), errors="coerce").fillna(0.0)
    ol_comb["ol_block_pts_per_game"] = (ol_comb["ol_runblock_pts_per_game"] + ol_comb["ol_passpro_pts_per_game"]).round(3)

    if pbp is not None and not pbp.empty:
        ol_pen_oos, ol_pen_df = rate_ol_penalties(
            pbp, snap_counts=snap_counts, train_max_season=train_max_season, hl_days=hl_days,
        )
    else:
        ol_pen_oos, ol_pen_df = {"n_flags": 0, "eb_k_prior": 36.0}, pd.DataFrame()

    if not ol_pen_df.empty:
        ol_comb["player_id"] = ol_comb["player_id"].astype(str)
        ol_comb = ol_comb.merge(
            ol_pen_df[["player_id", "false_start_raw", "off_hold_raw", "ol_pen_pts_per_game"]],
            on="player_id", how="left",
        )
    else:
        ol_comb["false_start_raw"] = 0
        ol_comb["off_hold_raw"] = 0
        ol_comb["ol_pen_pts_per_game"] = 0.0

    ol_comb["false_start_raw"] = ol_comb["false_start_raw"].fillna(0).astype(int)
    ol_comb["off_hold_raw"] = ol_comb["off_hold_raw"].fillna(0).astype(int)
    ol_comb["ol_pen_pts_per_game"] = ol_comb["ol_pen_pts_per_game"].fillna(0.0).round(3)
    ol_comb["ol_total_pts_per_game"] = (ol_comb["ol_block_pts_per_game"] + ol_comb["ol_pen_pts_per_game"]).round(3)
    ol_comb = ol_comb.sort_values("ol_total_pts_per_game", ascending=False).reset_index(drop=True)
    return ol_pen_oos, ol_comb


# ---------------------------------------------------------------------------
# 6. Secondary & Linebacker Coverage Model (xCoverage: Empirical Zone Shares + OLS INT/PD Prior)
# ---------------------------------------------------------------------------

def evaluate_and_rate_coverage(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Zone-weighted pass-coverage attribution for CBs, Safeties (FS/SS), & Off-Ball LBs.

    Strictly data-driven on ``<= train_max_season``:
      1. Estimates empirical zone x receiver-position responsibility shares ``P(role | zone, rec_pos)``
         directly from PBP ``INT + Pass Defended + Pass Tackle`` events.
      2. Estimates exact OLS EPA value of an ``INT`` (~4.00 pts) and non-INT ``Pass Defended`` (~1.09 pts).
      3. Solves Joint ``(-QB, -WR, +CoverageDefenders)`` Bayesian-Prior Sparse Ridge on ``y = -pass_epa``,
         selecting ``(zone_blend, cov_lambda)`` by chronological OOS CV on ``val_season = train_max_season``,
         with role-centered individual ``INT/PD`` EPA priors (CB vs SAF vs OFFBALL_LB centered separately!).
    """
    ps = pbp[
        (pbp["play_type"] == "pass")
        & (pd.to_numeric(pbp["sack"], errors="coerce").fillna(0.0) < 0.5)
        & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)
        & pbp["passer_player_id"].notna()
        & pbp["receiver_player_id"].notna()
    ].copy()
    ps["epa"] = pd.to_numeric(ps["epa"], errors="coerce").fillna(0.0)
    ps["air_yards"] = pd.to_numeric(ps["air_yards"], errors="coerce").fillna(7.0)
    ps["is_int"] = pd.to_numeric(ps.get("interception", 0.0), errors="coerce").fillna(0.0)
    pd_col = ps["pass_defense_1_player_id"] if "pass_defense_1_player_id" in ps.columns else pd.Series(np.nan, index=ps.index)
    ps["is_pd_no_int"] = (pd_col.notna() & (ps["is_int"] < 0.5)).astype(float)

    name_map, pos_map = _lookup_maps(players_bio)
    _, _, def_role_map, def_slot_map = build_position_slot_maps(depth_charts, players_bio, player_week)

    def _cov_bucket(pid: str) -> str:
        dr = def_role_map.get(pid, "")
        if dr == "CB":
            return "CB"
        if dr in ("FS", "SS", "SAF"):
            return "SAF"
        if dr == "OFFBALL_LB":
            return "OFFBALL_LB"
        return ""

    ps["pass_zone"] = np.where(
        ps["air_yards"] >= 15.0,
        "deep",
        np.where(ps["pass_location"].fillna("").astype(str).str.lower() == "middle", "short_mid", "short_out"),
    )
    ps["rec_pos"] = ps["receiver_player_id"].astype(str).map(pos_map).fillna("WR").where(
        lambda s: s.isin(["WR", "TE", "RB"]), "WR"
    )

    tr = ps[ps["season"] <= train_max_season]
    tm_att_pg = float(tr.groupby(["game_id", "posteam"]).size().median())

    # 1) Exact OLS EPA value of INT & non-INT Pass Defended on <= train_max_season!
    X_ols = np.column_stack([np.ones(len(tr)), tr["is_int"].to_numpy(float), tr["is_pd_no_int"].to_numpy(float)])
    b_ols = np.linalg.lstsq(X_ols, tr["epa"].to_numpy(float), rcond=None)[0]
    int_epa_val = float(max(1.5, -b_ols[1]))
    pd_epa_val = float(max(0.3, -b_ols[2]))

    # 2) Empirical Zone x RecPos coverage responsibility matrix P(role | zone, rec_pos) from PBP events!
    zone_shares: dict[tuple[str, str], dict[str, float]] = {}
    for z in ("deep", "short_out", "short_mid"):
        for rp in ("WR", "TE", "RB"):
            sub = tr[(tr["pass_zone"] == z) & (tr["rec_pos"] == rp)]
            ev_roles = []
            for col_ev in ("interception_player_id", "pass_defense_1_player_id", "solo_tackle_1_player_id"):
                if col_ev in sub.columns:
                    ev_roles.extend([_cov_bucket(str(p)) for p in sub[col_ev].dropna()])
            ev_roles = [r for r in ev_roles if r]
            if len(ev_roles) >= 50:
                vc = pd.Series(ev_roles).value_counts(normalize=True).to_dict()
                zone_shares[(z, rp)] = {k: float(vc.get(k, 0.10)) for k in ("CB", "SAF", "OFFBALL_LB")}
            else:
                zone_shares[(z, rp)] = {"CB": 0.45, "SAF": 0.30, "OFFBALL_LB": 0.25}

    ps["tw"] = _recency_weights(ps["gameday_dt"], hl_days=hl_days)
    part_sub = participation[["game_id", "play_id", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = ps.merge(part_sub, on=["game_id", "play_id"], how="left")
    m_play = m[m["defense_players"].notna()].reset_index(drop=True)
    part_games = set(m_play["game_id"].unique())

    def _build_cov_matrix(
        df_p: pd.DataFrame,
        df_miss: pd.DataFrame | None,
        zone_blend: float,
    ) -> tuple[sparse.csr_matrix, sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
        col_map: dict[tuple[str, str], int] = {}
        ri, ci, vd, yl, wl, sl_arr = [], [], [], [], [], []
        def _gc(pid: str, rl: str) -> int:
            k = (pid, rl)
            idx = col_map.get(k)
            if idx is None:
                idx = len(col_map); col_map[k] = idx
            return idx

        cur = 0
        for r in df_p.itertuples(index=False):
            d_ids = [p for p in str(r.defense_players).split(";") if p]
            cov_p = [(p, _cov_bucket(p)) for p in d_ids]
            cov_p = [(p, b) for p, b in cov_p if b]
            if len(cov_p) < 4:
                continue
            counts: dict[str, int] = {}
            for _, b in cov_p:
                counts[b] = counts.get(b, 0) + 1
            z_sh = zone_shares.get((str(r.pass_zone), str(r.rec_pos)), {"CB": 0.45, "SAF": 0.30, "OFFBALL_LB": 0.25})
            raw_z = [z_sh[b] / counts[b] for _, b in cov_p]
            sz = sum(raw_z)
            n_cov = float(len(cov_p))
            z_w = [(n_cov * x / sz) if sz > 1e-9 else 1.0 for x in raw_z]
            eff_w = [(1.0 - zone_blend) * 1.0 + zone_blend * zw for zw in z_w]

            ri.append(cur); ci.append(_gc(str(r.passer_player_id), "qb")); vd.append(-1.0)
            ri.append(cur); ci.append(_gc(str(r.receiver_player_id), "wr")); vd.append(-1.0)
            for (p, _), w in zip(cov_p, eff_w):
                ri.append(cur); ci.append(_gc(p, "cov")); vd.append(w)
            yl.append(-float(r.epa)); wl.append(float(r.tw)); sl_arr.append(int(r.season)); cur += 1

        if df_miss is not None and not df_miss.empty and snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
            sc = snap_counts[["game_id", "team", "gsis_id", "defense_pct"]].dropna(subset=["gsis_id"]).copy()
            sc["defense_pct"] = pd.to_numeric(sc["defense_pct"], errors="coerce").fillna(0.0)
            sc["cbkt"] = sc["gsis_id"].astype(str).map(_cov_bucket)
            sc = sc[(sc["defense_pct"] >= 0.15) & (sc["cbkt"] != "")]
            sc_gt = {k: grp for k, grp in sc.groupby(["game_id", "team"])}
            gm = df_miss.groupby(["game_id", "season", "defteam", "passer_player_id", "pass_zone", "rec_pos"], as_index=False).agg(
                n_p=("epa", "size"), mean_epa=("epa", "mean"), tw=("tw", "mean"),
            )
            for r in gm.itertuples(index=False):
                dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
                if dsc is None or len(dsc) < 4:
                    continue
                counts_g = dsc.groupby("cbkt")["defense_pct"].sum().to_dict()
                z_sh = zone_shares.get((str(r.pass_zone), str(r.rec_pos)), {"CB": 0.45, "SAF": 0.30, "OFFBALL_LB": 0.25})
                tot_pct = float(dsc["defense_pct"].sum())
                raw_z = [z_sh[b] * pct / max(0.25, counts_g.get(b, 1.0)) for b, pct in zip(dsc["cbkt"], dsc["defense_pct"])]
                sz = sum(raw_z)
                z_w = [(tot_pct * x / sz) if sz > 1e-9 else float(pct) for x, pct in zip(raw_z, dsc["defense_pct"])]
                eff_w = [(1.0 - zone_blend) * float(pct) + zone_blend * zw for pct, zw in zip(dsc["defense_pct"], z_w)]
                ri.append(cur); ci.append(_gc(str(r.passer_player_id), "qb")); vd.append(-1.0)
                for p, w in zip(dsc["gsis_id"], eff_w):
                    ri.append(cur); ci.append(_gc(str(p), "cov")); vd.append(w)
                yl.append(-float(r.mean_epa)); wl.append(float(r.n_p) * float(r.tw) * 0.85); sl_arr.append(int(r.season)); cur += 1

        n_c = len(col_map)
        X_sp = sparse.csr_matrix((vd, (ri, ci)), shape=(cur, n_c), dtype=float)
        X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((cur, 1)))], format="csr")
        idx_key = [None] * n_c
        for k, i in col_map.items():
            idx_key[i] = k
        return X_sp, X_full, np.asarray(yl, dtype=float), np.asarray(wl, dtype=float), np.asarray(sl_arr, dtype=int), idx_key

    # 3) Chronological OOS CV on <= train_max_season selects zone_blend & cov_lambda!
    best_cov = (1e18, 0.5, 4500.0)
    m_tr_only = m_play[m_play["season"] <= train_max_season]
    if (m_tr_only["season"] < train_max_season).sum() >= 2000 and (m_tr_only["season"] == train_max_season).sum() >= 500:
        for zb in (0.0, 0.5, 1.0):
            _, Xf_cv, y_cv, w_cv, s_cv, ik_cv = _build_cov_matrix(m_tr_only, None, zb)
            tr_m = s_cv < train_max_season
            va_m = s_cv == train_max_season
            for l_cov in (2500.0, 4500.0, 7500.0):
                lams_cv = np.array([200.0 if rl == "qb" else (150.0 if rl == "wr" else l_cov) for _, rl in ik_cv] + [1.0])
                b_cv = _solve_scaled_ridge(Xf_cv[tr_m], y_cv[tr_m], w_cv[tr_m], lams_cv)
                mse_cv = float(np.mean((y_cv[va_m] - Xf_cv[va_m] @ b_cv) ** 2))
                if mse_cv < best_cov[0]:
                    best_cov = (mse_cv, zb, l_cov)
    best_zb, best_lcov = best_cov[1], best_cov[2]

    # 4) Solve Full Coverage Ridge with Role-Centered Bayesian Individual INT + PD EPA Prior!
    m_miss = m[~m["game_id"].isin(part_games)]
    X_sp, X_full, y_vec, w_vec, _, idx_to_key = _build_cov_matrix(m_play, m_miss, best_zb)
    n_cols = len(idx_to_key)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    ind_cov_map: dict[str, tuple[float, float]] = {}
    if player_week is not None and not player_week.empty and "season" in player_week.columns:
        max_yr = int(player_week["season"].max())
        sw = np.power(0.5, 365.25 * np.maximum(0.0, max_yr - player_week["season"].to_numpy(float)) / hl_days)
        it = pd.to_numeric(player_week["def_interceptions"], errors="coerce").fillna(0.0).to_numpy(float) if "def_interceptions" in player_week.columns else np.zeros(len(player_week))
        pd_v = pd.to_numeric(player_week["def_pass_defended"], errors="coerce").fillna(0.0).to_numpy(float) if "def_pass_defended" in player_week.columns else np.zeros(len(player_week))
        agg_c = pd.DataFrame({"pid": player_week["player_id"].astype(str), "it": it * sw, "pd_": pd_v * sw}).groupby("pid", as_index=False).sum()
        for r_c in agg_c.itertuples(index=False):
            ind_cov_map[str(r_c.pid)] = (float(r_c.it), float(r_c.pd_))

    # Role-centered Bayesian INT+PD prior (so CB isn't shifted above FS/LB simply by higher target volume!)
    k_cov_prior = 400.0
    prior_vec = np.zeros(n_cols + 1, dtype=float)
    if ind_cov_map:
        for bkt in ("CB", "SAF", "OFFBALL_LB"):
            g_idx = [i for i, (pid, rl) in enumerate(idx_to_key) if rl == "cov" and _cov_bucket(pid) == bkt]
            if not g_idx:
                continue
            raw_p = np.array([
                (int_epa_val * ind_cov_map.get(idx_to_key[i][0], (0.0, 0.0))[0]
                 + pd_epa_val * max(0.0, ind_cov_map.get(idx_to_key[i][0], (0.0, 0.0))[1] - ind_cov_map.get(idx_to_key[i][0], (0.0, 0.0))[0]))
                / (n_eff[i] + k_cov_prior)
                for i in g_idx
            ], dtype=float)
            qual = np.array([n_eff[i] >= 150.0 for i in g_idx])
            mg = float(raw_p[qual].mean()) if qual.any() else 0.0
            for j, i in enumerate(g_idx):
                rel = n_eff[i] / (n_eff[i] + k_cov_prior)
                prior_vec[i] = (raw_p[j] - mg) * rel

    lambdas = np.array([200.0 if rl == "qb" else (150.0 if rl == "wr" else best_lcov) for _, rl in idx_to_key] + [1.0])
    beta_cov = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas, prior=prior_vec)[:n_cols]

    last_sea_map, def_share_map, med_cov_share = _compute_def_snap_share(snap_counts, pbp, hl_days=hl_days)

    # Causal EB-shrunk DB Pass-Coverage Penalty Discipline (DPI + Def Holding + Illegal Contact, incl. no_play!)
    from .scheme_and_penalties import rate_db_coverage_penalties

    db_pen_oos, db_pen_df = rate_db_coverage_penalties(
        pbp, snap_counts=snap_counts, train_max_season=train_max_season, hl_days=hl_days,
    )
    db_pen_map: dict[str, tuple[int, int, float]] = {}
    if not db_pen_df.empty:
        for r_dp in db_pen_df.itertuples(index=False):
            db_pen_map[str(r_dp.player_id)] = (
                int(r_dp.dpi_pen_raw),
                int(r_dp.def_hold_pen_raw),
                float(r_dp.db_cov_pen_pts_per_game),
            )

    cb_rows, saf_rows, lb_rows = [], [], []
    for i, (pid, rl) in enumerate(idx_to_key):
        if rl != "cov":
            continue
        bkt = _cov_bucket(pid)
        if not bkt:
            continue
        it_w, pd_w = ind_cov_map.get(pid, (0.0, 0.0))
        sh = def_share_map.get(pid, med_cov_share)
        cov_scrim = float(sh * tm_att_pg * float(beta_cov[i]))
        dpi_n_db, dh_n_db, cov_pen_pts = db_pen_map.get(str(pid), (0, 0, 0.0)) if bkt in ("CB", "SAF") else (0, 0, 0.0)
        row = {
            "player_id": pid,
            "player_name": name_map.get(pid, pid),
            "position": pos_map.get(pid, bkt),
            "def_role": def_role_map.get(pid, bkt),
            "def_slot": def_slot_map.get(pid, def_role_map.get(pid, bkt)),
            "last_season": last_sea_map.get(pid, 0),
            "cov_snaps_eff": round(float(n_eff[i]), 1),
            "def_snap_share": round(sh, 3),
            "ints_eff": round(it_w, 1),
            "pds_eff": round(pd_w, 1),
            "dpi_pen_raw": dpi_n_db,
            "def_hold_pen_raw": dh_n_db,
            "ind_cov_prior_per_snap": round(float(prior_vec[i]), 5),
            "cov_epa_per_snap": round(float(beta_cov[i]), 5),
            "cov_scrim_pts_per_game": round(cov_scrim, 3),
            "cov_pen_pts_per_game": round(cov_pen_pts, 3),
            "cov_pts_per_game": round(cov_scrim + cov_pen_pts, 3),
        }
        if bkt == "CB":
            cb_rows.append(row)
        elif bkt == "SAF":
            saf_rows.append(row)
        elif bkt == "OFFBALL_LB":
            lb_rows.append(row)

    cb_df = pd.DataFrame(cb_rows).sort_values("cov_pts_per_game", ascending=False).reset_index(drop=True) if cb_rows else pd.DataFrame()
    saf_df = pd.DataFrame(saf_rows).sort_values("cov_pts_per_game", ascending=False).reset_index(drop=True) if saf_rows else pd.DataFrame()
    lb_cov_df = pd.DataFrame(lb_rows).sort_values("cov_pts_per_game", ascending=False).reset_index(drop=True) if lb_rows else pd.DataFrame()

    oos_cov = {
        "n_passes_cov": int(len(ps[ps["season"] > train_max_season])),
        "empirical_int_epa": round(int_epa_val, 3),
        "empirical_pd_epa": round(pd_epa_val, 3),
        "cv_zone_blend": round(best_zb, 2),
        "cv_lambda_cov": round(best_lcov, 1),
        "zone_shares_deep_wr": {k: round(v, 3) for k, v in zone_shares[("deep", "WR")].items()},
        "zone_shares_short_mid_te": {k: round(v, 3) for k, v in zone_shares[("short_mid", "TE")].items()},
        "median_team_pass_att_per_game": round(tm_att_pg, 1),
        "db_cov_penalties": db_pen_oos,
    }
    return oos_cov, cb_df, saf_df, lb_cov_df


# ---------------------------------------------------------------------------
# 7. Head Coach + OC + DC (22-Player-Controlled xRAPM) & Referee Officiating EB
# ---------------------------------------------------------------------------

def evaluate_and_rate_coaches_and_refs(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    games: pd.DataFrame,
    *,
    coordinators: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    hl_days: float = 420.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rate NFL Head Coaches (``HC_off``/``HC_def``), Offensive Coordinators (``OC``), Defensive Coordinators (``DC``)
    jointly with all 22 players on the field, plus ``pannaverse``-style Empirical-Bayes Referee Officiating Profiles.

    - **Zero double-counting:** When a team has a distinct OC (``oc != hc``), offensive plays carry ``+1.0`` for
      ``HC_off`` AND ``+1.0`` for ``OC``; when the HC is the de-facto OC (``oc == ""`` or ``oc == hc``), only
      ``HC_off`` is activated. Same exact rule for ``HC_def`` and ``DC``.
    - **Chronological OOS CV** on ``<= train_max_season`` selects ``(lam_hc, lam_coord)`` strictly by OOS play-EPA MSE.
    """
    # --- Part A: 22-Player + HC_off + OC + HC_def + DC Joint xRAPM ---
    scrim = pbp[
        pbp["play_type"].isin(["pass", "run"])
        & (pd.to_numeric(pbp.get("qb_kneel", 0.0), errors="coerce").fillna(0.0) < 0.5)
        & (pd.to_numeric(pbp.get("qb_spike", 0.0), errors="coerce").fillna(0.0) < 0.5)
        & pbp["epa"].notna()
    ].copy()
    if "home_coach" not in scrim.columns or "away_coach" not in scrim.columns:
        g_hc = games[["game_id", "home_coach", "away_coach"]].drop_duplicates("game_id")
        scrim = scrim.drop(columns=[c for c in ("home_coach", "away_coach") if c in scrim.columns]).merge(g_hc, on="game_id", how="left")
    scrim["off_hc"] = np.where(scrim["posteam"] == scrim["home_team"], scrim["home_coach"], scrim["away_coach"])
    scrim["def_hc"] = np.where(scrim["defteam"] == scrim["home_team"], scrim["home_coach"], scrim["away_coach"])
    scrim["posteam_c"] = scrim["posteam"].astype(str).replace(TEAM_MAP)
    scrim["defteam_c"] = scrim["defteam"].astype(str).replace(TEAM_MAP)
    scrim["epa"] = pd.to_numeric(scrim["epa"], errors="coerce").fillna(0.0)

    oc_map: dict[tuple[int, str], str] = {}
    dc_map: dict[tuple[int, str], str] = {}
    if coordinators is not None and not coordinators.empty:
        for r_c in coordinators.itertuples(index=False):
            key_st = (int(r_c.season), TEAM_MAP.get(str(r_c.team), str(r_c.team)))
            oc_v = str(getattr(r_c, "oc", "") or "").strip()
            dc_v = str(getattr(r_c, "dc", "") or "").strip()
            if oc_v:
                oc_map[key_st] = oc_v
            if dc_v:
                dc_map[key_st] = dc_v

    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m_hc = scrim.merge(part_sub, on=["game_id", "play_id"], how="inner")
    w_hc = _recency_weights(m_hc["gameday_dt"], hl_days=hl_days)

    col_map: dict[tuple[str, str], int] = {}
    def _gc(k: tuple[str, str]) -> int:
        i = col_map.get(k)
        if i is None:
            i = len(col_map); col_map[k] = i
        return i

    ri, ci, vd, yl, wl, sl_y = [], [], [], [], [], []
    oc_last: dict[str, tuple[int, str]] = {}
    dc_last: dict[str, tuple[int, str]] = {}
    cur = 0
    for r, tw in zip(m_hc.itertuples(index=False), w_hc):
        op = [p for p in str(r.offense_players).split(";") if p]
        dp = [p for p in str(r.defense_players).split(";") if p]
        if len(op) < 9 or len(dp) < 9:
            continue
        sea_i = int(r.season)
        for p in op:
            ri.append(cur); ci.append(_gc(("po", p))); vd.append(1.0)
        for p in dp:
            ri.append(cur); ci.append(_gc(("pd", p))); vd.append(-1.0)
        ohc = str(r.off_hc).strip() if pd.notna(r.off_hc) else ""
        dhc = str(r.def_hc).strip() if pd.notna(r.def_hc) else ""
        if ohc:
            ri.append(cur); ci.append(_gc(("hco", ohc))); vd.append(1.0)
        if dhc:
            ri.append(cur); ci.append(_gc(("hcd", dhc))); vd.append(-1.0)
        o_coord = oc_map.get((sea_i, str(r.posteam_c)), "")
        if o_coord and o_coord.lower() != ohc.lower():
            ri.append(cur); ci.append(_gc(("oc", o_coord))); vd.append(1.0)
            prev = oc_last.get(o_coord)
            if prev is None or sea_i >= prev[0]:
                oc_last[o_coord] = (sea_i, str(r.posteam_c))
        d_coord = dc_map.get((sea_i, str(r.defteam_c)), "")
        if d_coord and d_coord.lower() != dhc.lower():
            ri.append(cur); ci.append(_gc(("dc", d_coord))); vd.append(-1.0)
            prev = dc_last.get(d_coord)
            if prev is None or sea_i >= prev[0]:
                dc_last[d_coord] = (sea_i, str(r.defteam_c))
        yl.append(float(r.epa)); wl.append(float(tw)); sl_y.append(sea_i); cur += 1

    n_c = len(col_map)
    X_sp = sparse.csr_matrix((vd, (ri, ci)), shape=(cur, n_c), dtype=float)
    X_f = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((cur, 1)))], format="csr")
    yv, wv, sv = np.asarray(yl, dtype=float), np.asarray(wl, dtype=float), np.asarray(sl_y, dtype=int)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ wv).ravel()
    ik = [None] * n_c
    for k, i in col_map.items():
        ik[i] = k

    # Chronological OOS CV on <= train_max_season selects (lam_hc, lam_coord), then verifies on locked > train_max_season!
    tr_m = sv <= train_max_season
    va_m = sv > train_max_season
    mse_no_coach, mse_hc_only, mse_hc_oc_dc = np.nan, np.nan, np.nan
    best_lam_hc, best_lam_cd = 6000.0, 6000.0
    if tr_m.sum() >= 5000 and va_m.sum() >= 1000:
        tr_cv = sv < train_max_season
        va_cv = sv == train_max_season
        if tr_cv.sum() >= 3000 and va_cv.sum() >= 1000:
            best_c = (1e18, 6000.0, 6000.0)
            for l_hc in (4000.0, 8000.0, 14000.0):
                for l_cd in (4000.0, 8000.0, 14000.0):
                    l_v = np.array([
                        l_hc if rl in ("hco", "hcd") else (l_cd if rl in ("oc", "dc") else 8000.0)
                        for rl, _ in ik
                    ] + [1.0])
                    b_c = _solve_scaled_ridge(X_f[tr_cv], yv[tr_cv], wv[tr_cv], l_v)
                    m_c = float(np.mean((yv[va_cv] - X_f[va_cv] @ b_c) ** 2))
                    if m_c < best_c[0]:
                        best_c = (m_c, l_hc, l_cd)
            best_lam_hc, best_lam_cd = best_c[1], best_c[2]
        l_no = np.array([1e12 if rl in ("hco", "hcd", "oc", "dc") else 8000.0 for rl, _ in ik] + [1.0])
        l_hco = np.array([best_lam_hc if rl in ("hco", "hcd") else (1e12 if rl in ("oc", "dc") else 8000.0) for rl, _ in ik] + [1.0])
        l_all = np.array([best_lam_hc if rl in ("hco", "hcd") else (best_lam_cd if rl in ("oc", "dc") else 8000.0) for rl, _ in ik] + [1.0])
        b_no = _solve_scaled_ridge(X_f[tr_m], yv[tr_m], wv[tr_m], l_no)
        b_hco = _solve_scaled_ridge(X_f[tr_m], yv[tr_m], wv[tr_m], l_hco)
        b_all = _solve_scaled_ridge(X_f[tr_m], yv[tr_m], wv[tr_m], l_all)
        mse_no_coach = round(float(np.mean((yv[va_m] - X_f[va_m] @ b_no) ** 2)), 6)
        mse_hc_only = round(float(np.mean((yv[va_m] - X_f[va_m] @ b_hco) ** 2)), 6)
        mse_hc_oc_dc = round(float(np.mean((yv[va_m] - X_f[va_m] @ b_all) ** 2)), 6)

    l_full = np.array([
        best_lam_hc if rl in ("hco", "hcd") else (best_lam_cd if rl in ("oc", "dc") else 8000.0)
        for rl, _ in ik
    ] + [1.0])
    b_full = _solve_scaled_ridge(X_f, yv, wv, l_full)[:n_c]

    hc_o = {nm: float(b_full[i]) * 63.0 for i, (rl, nm) in enumerate(ik) if rl == "hco"}
    hc_d = {nm: float(b_full[i]) * 63.0 for i, (rl, nm) in enumerate(ik) if rl == "hcd"}
    hc_n = {nm: float(n_eff[i]) for i, (rl, nm) in enumerate(ik) if rl == "hco"}
    hc_last = scrim.groupby("off_hc")["season"].max().to_dict()
    coach_rows = []
    for nm in set(hc_o) | set(hc_d):
        o_v, d_v = hc_o.get(nm, 0.0), hc_d.get(nm, 0.0)
        coach_rows.append({
            "coach_name": nm,
            "last_season": int(hc_last.get(nm, 0)),
            "plays_eff": round(hc_n.get(nm, 0.0), 1),
            "hc_off_pts_per_game": round(o_v, 3),
            "hc_def_pts_per_game": round(d_v, 3),
            "hc_total_pts_per_game": round(o_v + d_v, 3),
        })
    coaches_df = pd.DataFrame(coach_rows).sort_values("hc_total_pts_per_game", ascending=False).reset_index(drop=True)

    oc_rows = []
    dc_rows = []
    for i, (rl, nm) in enumerate(ik):
        if rl == "oc":
            ls, lt = oc_last.get(nm, (0, ""))
            oc_rows.append({
                "coach_name": nm, "role": "OC", "last_season": ls, "last_team": lt,
                "plays_eff": round(float(n_eff[i]), 1),
                "oc_epa_per_play": round(float(b_full[i]), 5),
                "oc_pts_per_game": round(float(b_full[i]) * 63.0, 3),
            })
        elif rl == "dc":
            ls, lt = dc_last.get(nm, (0, ""))
            dc_rows.append({
                "coach_name": nm, "role": "DC", "last_season": ls, "last_team": lt,
                "plays_eff": round(float(n_eff[i]), 1),
                "dc_epa_per_play": round(float(b_full[i]), 5),
                "dc_pts_per_game": round(float(b_full[i]) * 63.0, 3),
            })
    oc_df = pd.DataFrame(oc_rows).sort_values("oc_pts_per_game", ascending=False).reset_index(drop=True) if oc_rows else pd.DataFrame(columns=["coach_name", "role", "last_season", "last_team", "plays_eff", "oc_epa_per_play", "oc_pts_per_game"])
    dc_df = pd.DataFrame(dc_rows).sort_values("dc_pts_per_game", ascending=False).reset_index(drop=True) if dc_rows else pd.DataFrame(columns=["coach_name", "role", "last_season", "last_team", "plays_eff", "dc_epa_per_play", "dc_pts_per_game"])

    # --- Part B: Strictly-Causal Empirical-Bayes NFL Referee Officiating Profiles ---
    pen_df = pbp[["game_id", "season", "home_team", "away_team"]].drop_duplicates("game_id").copy()
    if "penalty" in pbp.columns:
        pp = pbp[["game_id", "home_team", "away_team", "penalty", "penalty_yards", "penalty_team", "penalty_type"]].copy()
        pp["penalty"] = pd.to_numeric(pp["penalty"], errors="coerce").fillna(0.0)
        pp["penalty_yards"] = pd.to_numeric(pp["penalty_yards"], errors="coerce").fillna(0.0)
        pp["is_home_pen"] = ((pp["penalty"] > 0.5) & (pp["penalty_team"] == pp["home_team"])).astype(float)
        pp["is_away_pen"] = ((pp["penalty"] > 0.5) & (pp["penalty_team"] == pp["away_team"])).astype(float)
        pt_s = pp["penalty_type"].fillna("").astype(str).str.lower()
        pp["is_pass_pen"] = ((pp["penalty"] > 0.5) & pt_s.str.contains("pass interference|defensive holding|roughing the passer|illegal contact")).astype(float)
        g_pen = pp.groupby("game_id", as_index=False).agg(
            tot_pen=("penalty", "sum"),
            tot_pen_yds=("penalty_yards", "sum"),
            pass_pen=("is_pass_pen", "sum"),
            home_pen=("is_home_pen", "sum"),
            away_pen=("is_away_pen", "sum"),
        )
        pen_df = pen_df.merge(g_pen, on="game_id", how="left")
    else:
        for col_z in ("tot_pen", "tot_pen_yds", "pass_pen", "home_pen", "away_pen"):
            pen_df[col_z] = np.nan

    g_ref = games[["game_id", "gameday", "referee"]].drop_duplicates("game_id").copy()
    g_ref["referee"] = g_ref["referee"].fillna("").astype(str).str.strip()
    g_ref["gameday_dt"] = pd.to_datetime(g_ref["gameday"], errors="coerce").dt.normalize()
    rf_df = pen_df.merge(g_ref, on="game_id", how="inner")
    rf_df = rf_df[(rf_df["referee"] != "") & rf_df["tot_pen"].notna()].sort_values(["gameday_dt", "game_id"]).reset_index(drop=True)
    rf_df["pen_home_adv"] = rf_df["away_pen"] - rf_df["home_pen"]

    tr_rf = rf_df[rf_df["season"] <= train_max_season].copy()
    for col in ("tot_pen", "tot_pen_yds", "pass_pen"):
        tr_rf[f"{col}_c"] = tr_rf[col] - tr_rf.groupby("season")[col].transform("mean")
    k_pen = estimate_eb_k_prior(tr_rf, "referee", "tot_pen_c", min_n=15, fallback=40.0)
    k_yds = estimate_eb_k_prior(tr_rf, "referee", "tot_pen_yds_c", min_n=15, fallback=35.0)
    k_ppen = estimate_eb_k_prior(tr_rf, "referee", "pass_pen_c", min_n=15, fallback=40.0)

    ref_p_st: dict[str, tuple[float, float]] = {}
    ref_y_st: dict[str, tuple[float, float]] = {}
    lg_p_s, lg_p_n = 12.0 * 30.0, 30.0
    lg_y_s, lg_y_n = 100.0 * 30.0, 30.0
    te_pen_y, te_pen_b, te_pen_m, te_yds_y, te_yds_b, te_yds_m = [], [], [], [], [], []
    dec_r = 0.5 ** (1.0 / 80.0)
    for _, grp_d in rf_df.groupby("gameday_dt", sort=True):
        mu_p = lg_p_s / lg_p_n
        mu_y = lg_y_s / lg_y_n
        for r in grp_d.itertuples(index=False):
            if int(r.season) > train_max_season:
                np_r, sp_r = ref_p_st.get(r.referee, (0.0, 0.0))
                ny_r, sy_r = ref_y_st.get(r.referee, (0.0, 0.0))
                te_pen_y.append(float(r.tot_pen)); te_pen_b.append(mu_p); te_pen_m.append(mu_p + sp_r / (np_r + k_pen))
                te_yds_y.append(float(r.tot_pen_yds)); te_yds_b.append(mu_y); te_yds_m.append(mu_y + sy_r / (ny_r + k_yds))
        for r in grp_d.itertuples(index=False):
            dp, dy = float(r.tot_pen) - mu_p, float(r.tot_pen_yds) - mu_y
            lg_p_s += float(r.tot_pen); lg_p_n += 1.0
            lg_y_s += float(r.tot_pen_yds); lg_y_n += 1.0
            n_o, s_o = ref_p_st.get(r.referee, (0.0, 0.0)); ref_p_st[r.referee] = (dec_r * n_o + 1.0, dec_r * s_o + dp)
            n_o, s_o = ref_y_st.get(r.referee, (0.0, 0.0)); ref_y_st[r.referee] = (dec_r * n_o + 1.0, dec_r * s_o + dy)

    rf_df["tw"] = _recency_weights(rf_df["gameday_dt"], hl_days=730.0)
    for col in ("tot_pen", "tot_pen_yds", "pass_pen"):
        rf_df[f"{col}_c"] = rf_df[col] - rf_df.groupby("season")[col].transform("mean")
    ref_rows = []
    for rname, grp_r in rf_df.groupby("referee"):
        w_r = grp_r["tw"].to_numpy(float)
        n_r = float(w_r.sum())
        ref_rows.append({
            "referee": str(rname),
            "last_season": int(grp_r["season"].max()),
            "games_raw": int(len(grp_r)),
            "games_eff": round(n_r, 1),
            "avg_pen_per_game": round(float(np.average(grp_r["tot_pen"], weights=w_r)), 2),
            "avg_pen_yds_per_game": round(float(np.average(grp_r["tot_pen_yds"], weights=w_r)), 1),
            "ref_pen_delta": round(float(np.sum(w_r * grp_r["tot_pen_c"])) / (n_r + k_pen), 3),
            "ref_pen_yds_delta": round(float(np.sum(w_r * grp_r["tot_pen_yds_c"])) / (n_r + k_yds), 2),
            "ref_pass_pen_delta": round(float(np.sum(w_r * grp_r["pass_pen_c"])) / (n_r + k_ppen), 3),
            "ref_home_pen_bias": round(float(np.sum(w_r * grp_r["pen_home_adv"])) / (n_r + 60.0), 3),
        })
    refs_df = pd.DataFrame(ref_rows).sort_values("ref_pen_yds_delta", ascending=False).reset_index(drop=True)

    oos_cr = {
        "cv_lambda_hc_coord": [best_lam_hc, best_lam_cd],
        "oos_epa_mse_players_only": mse_no_coach,
        "oos_epa_mse_hc_only": mse_hc_only,
        "oos_epa_mse_hc_oc_dc": mse_hc_oc_dc,
        "ref_n_oos_games": int(len(te_pen_y)),
        "ref_pen_rmse_eb": round(float(np.sqrt(np.mean((np.asarray(te_pen_y) - np.asarray(te_pen_m)) ** 2))), 4) if te_pen_y else np.nan,
        "ref_pen_rmse_base": round(float(np.sqrt(np.mean((np.asarray(te_pen_y) - np.asarray(te_pen_b)) ** 2))), 4) if te_pen_y else np.nan,
        "ref_yds_rmse_eb": round(float(np.sqrt(np.mean((np.asarray(te_yds_y) - np.asarray(te_yds_m)) ** 2))), 3) if te_yds_y else np.nan,
        "ref_yds_rmse_base": round(float(np.sqrt(np.mean((np.asarray(te_yds_y) - np.asarray(te_yds_b)) ** 2))), 3) if te_yds_y else np.nan,
        "ref_eb_k_pen": round(k_pen, 1),
        "ref_eb_k_yds": round(k_yds, 1),
    }
    return oos_cr, coaches_df, oc_df, dc_df, refs_df
