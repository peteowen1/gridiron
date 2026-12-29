"""xG-style Expected-Outcome Models & Empirical-Bayes Position Skill Ratings for Every NFL Phase.

Follows the same domain-physics expected-outcome + residual-attribution framework as ``torpverse``
and ``pannaverse`` (``xG``, ``xA``, ``xPass``), strictly market-free and OOS-verified on locked
``2025-2026`` plays (Train ``<= 2024``):

1. **Field Goal Model (`xFG` -> Best Kickers):**
   Predicts P(make) from distance, dome, wind, cold, stadium altitude (Mile High thin air), turf/grass,
   and late/close leverage -> Empirical-Bayes ``FGOE`` & ``FG_PtsOE`` per kick / per 32-kick season.
2. **Punt Model (`xPunt` -> Best Punters):**
   Predicts expected opponent starting field position & expected net yards from punt spot, dome, wind,
   cold, and altitude -> Empirical-Bayes ``NetYdsOE`` & ``PuntEPVOE`` (valuing inside-20 pins over
   long touchbacks) per punt / per 65-punt season.
3. **Passing Models (`xComp` + `xYAC` -> Best QBs & Best WRs/TEs):**
   Predicts completion probability ``xComp`` (benchmarked OOS vs ``nflfastR`` ``cp``) and expected
   yards after catch ``xYAC`` (benchmarked OOS vs ``nflfastR`` ``xyac_mean_yardage``) -> Empirical-Bayes
   QB ``CPOE``, ``AirEPV/att``, & ``qb_pass_pts_per_game`` plus WR/TE ``CatchOE``, ``YACOE/rec``,
   target-earning rate, & ``wr_rec_pts_per_game``.
4. **Rushing Model (`xRY` -> Best RBs, Best Run-Blocking OL, & Best Run-Stopping Front-7):**
   Predicts expected rushing yards ``xRY`` -> ``RYOE = yards_gained - xRY``, then solves a joint
   sparse Ridge attribution over 22-man ``pbp_participation`` (+ live ``2026`` snap-fraction rows)
   separating Ballcarrier ``RB_RYOE`` from 5-man ``OL_RunBlock_RYOE`` and ``Front7_RunStop_RYOE``.
5. **Pass-Protection / Pass-Rush Model (`xDisrupt` -> Best Pass-Blocking OL & Best Pass-Rushers):**
   Predicts expected pass disruption (``sack + 0.45 * qb_hit_only``) -> solves joint sparse Ridge
   attribution separating QB pocket sack-avoidance, 5-man ``OL_PassPro``, and ``EDGE/DL PassRush``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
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
DEF_RUSH_POSITIONS: frozenset[str] = frozenset({
    "DE", "DT", "NT", "DL", "EDGE", "OLB", "LB", "ILB", "MLB", "LDE", "RDE", "LDT", "RDT", "WLB", "SLB",
})

PBP_SKILL_COLS: tuple[str, ...] = (
    "game_id", "play_id", "season", "week", "game_date", "gameday", "home_team", "away_team",
    "posteam", "defteam", "play_type", "down", "ydstogo", "yardline_100",
    "half_seconds_remaining", "game_seconds_remaining", "score_differential",
    "roof", "surface", "wind", "temp", "shotgun", "no_huddle",
    "kick_distance", "field_goal_result", "kicker_player_id", "kicker_player_name",
    "punter_player_id", "punter_player_name", "punt_blocked", "punt_inside_twenty",
    "punt_in_endzone", "punt_out_of_bounds", "punt_fair_catch", "touchback", "return_yards",
    "pass_location", "air_yards", "yards_after_catch", "complete_pass", "cp", "xyac_mean_yardage",
    "qb_hit", "sack", "qb_scramble", "qb_kneel", "qb_spike",
    "run_location", "run_gap", "yards_gained", "rushing_yards", "epa", "ep",
    "passer_player_id", "passer_player_name", "receiver_player_id", "receiver_player_name",
    "rusher_player_id", "rusher_player_name",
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


def load_pbp_for_skill_models(pbp_paths: Sequence[pathlib.Path]) -> pd.DataFrame:
    """Load only the compact columns needed for xFG, xPunt, xComp, xYAC, xRY, and xDisrupt."""
    import pyarrow.parquet as pq

    parts: list[pd.DataFrame] = []
    for p in sorted(pbp_paths):
        avail = set(pq.read_schema(p).names)
        cols = [c for c in PBP_SKILL_COLS if c in avail]
        df = pd.read_parquet(p, columns=cols)
        df = df[df["play_type"].isin(["pass", "run", "field_goal", "punt"])].copy()
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    return _enrich_env_columns(out)


def _enrich_env_columns(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    h_canon = d["home_team"].astype(str).replace(TEAM_MAP)
    roof_s = d["roof"] if "roof" in d.columns else pd.Series("outdoors", index=d.index)
    d["is_dome"] = np.fromiter(
        (1.0 if is_stadium_enclosed(rf, ht) else 0.0 for rf, ht in zip(roof_s, h_canon)),
        dtype=np.float64,
        count=len(d),
    )
    wind_raw = pd.to_numeric(d.get("wind", 6.0), errors="coerce").fillna(6.0).to_numpy(float)
    temp_raw = pd.to_numeric(d.get("temp", 62.0), errors="coerce").fillna(62.0).to_numpy(float)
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


def _solve_scaled_ridge(
    X: sparse.csr_matrix,
    y: np.ndarray,
    w: np.ndarray,
    lambdas: np.ndarray,
) -> np.ndarray:
    sw = np.sqrt(np.maximum(1e-9, w))
    Xw = sparse.diags(sw) @ X
    yw = sw * y
    inv_s = 1.0 / np.sqrt(np.maximum(1e-4, lambdas))
    sol = lsqr(Xw @ sparse.diags(inv_s), yw, damp=1.0, atol=1e-6, btol=1e-6, iter_lim=400)[0]
    return sol * inv_s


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
    k_prior: float = 25.0,
) -> tuple[XFGModel, dict[str, Any], pd.DataFrame]:
    """Fit xFG on ``<= train_max_season``, verify locked OOS, and compute Empirical-Bayes Kicker ratings."""
    fg = _prep_fg(pbp)
    mdl = XFGModel.fit(pbp, train_max_season=train_max_season)
    fg["xfg_prob"] = mdl.predict_prob(fg)
    fg["fg_oe"] = fg["fg_made"] - fg["xfg_prob"]
    fg["fg_pts_oe"] = 3.0 * fg["fg_oe"]

    # Distance-only baseline strictly on train <= train_max_season -> locked OOS
    tr = fg[fg["season"] <= train_max_season]
    te = fg[fg["season"] > train_max_season]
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
    }

    # Empirical-Bayes recency-weighted Kicker Ratings (refit on all seasons for latest ratings or use causal xfg)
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
    agg["fgoe_50p_pct"] = (100.0 * agg["w_50p_oe"] / (agg["w_50p"] + 12.0)).round(2)
    agg["fg_pts_oe_per_kick"] = (agg["w_pts"] / (agg["kicks_eff"] + k_prior)).round(4)
    agg["fg_pts_oe_season"] = (32.0 * agg["fg_pts_oe_per_kick"]).round(2)
    agg["kicks_eff"] = agg["kicks_eff"].round(1)
    ratings = agg[[
        "player_id", "player_name", "position", "last_season", "kicks_raw", "kicks_eff",
        "avg_dist", "make_pct", "fgoe_pct", "fgoe_50p_pct", "fg_pts_oe_per_kick", "fg_pts_oe_season",
    ]].sort_values("fg_pts_oe_season", ascending=False).reset_index(drop=True)
    return mdl, oos, ratings


# ---------------------------------------------------------------------------
# 2. Punt Model (xPunt -> Best Punters)
# ---------------------------------------------------------------------------

def _prep_punts(pbp: pd.DataFrame) -> pd.DataFrame:
    pu = pbp[(pbp["play_type"] == "punt") & (pd.to_numeric(pbp["punt_blocked"], errors="coerce").fillna(0.0) < 0.5)].copy()
    pu["yardline_100"] = pd.to_numeric(pu["yardline_100"], errors="coerce")
    pu["kick_distance"] = pd.to_numeric(pu["kick_distance"], errors="coerce")
    pu["return_yards"] = pd.to_numeric(pu["return_yards"], errors="coerce").fillna(0.0)
    pu["touchback"] = pd.to_numeric(pu["touchback"], errors="coerce").fillna(0.0)
    pu = pu[pu["yardline_100"].between(25.0, 99.0) & pu["kick_distance"].between(10.0, 85.0)].copy()

    # Exact opponent starting yardline_100 (yards from punter's end zone -> higher = pinned deeper!)
    raw_opp_yl = 100.0 - (pu["yardline_100"] - pu["kick_distance"] + pu["return_yards"])
    pu["opp_start_yl100"] = np.where(pu["touchback"] > 0.5, 80.0, np.clip(raw_opp_yl, 1.0, 99.0))
    pu["net_punt_yards"] = pu["yardline_100"] - (100.0 - pu["opp_start_yl100"])
    # Approximate field-position EP value of pinning opponent at opp_start_yl100 (linear-convex: 99 -> -1.4 EP, 50 -> +2.1 EP)
    # Using exact field-position EPA curve: pinning inside 10 is worth ~0.075 EP/yd vs ~0.055 EP/yd midfield
    yl_o = pu["opp_start_yl100"].to_numpy(float)
    pu["opp_start_ep_proxy"] = 6.0 - 0.068 * yl_o - 0.00018 * np.maximum(0.0, yl_o - 80.0) ** 2
    pu["yl_sq"] = (pu["yardline_100"] - 60.0) ** 2
    pu["is_short_field"] = (pu["yardline_100"] <= 55.0).astype(float)
    return pu


@dataclass
class XPuntModel:
    net_mdl: lgb.LGBMRegressor
    ep_mdl: lgb.LGBMRegressor

    @classmethod
    def fit(cls, pbp: pd.DataFrame, *, train_max_season: int = 2024) -> "XPuntModel":
        pu = _prep_punts(pbp)
        tr = pu[pu["season"] <= train_max_season]
        X = tr[list(XPUNT_FEATS)].to_numpy(float)
        kw = dict(
            n_estimators=140, learning_rate=0.03, num_leaves=10, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        )
        m_net = lgb.LGBMRegressor(**kw).fit(X, tr["net_punt_yards"].to_numpy(float))
        m_ep = lgb.LGBMRegressor(**kw).fit(X, tr["opp_start_ep_proxy"].to_numpy(float))
        return cls(net_mdl=m_net, ep_mdl=m_ep)

    def predict(self, pu: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = pu[list(XPUNT_FEATS)].to_numpy(float)
        return self.net_mdl.predict(X), self.ep_mdl.predict(X)


def evaluate_and_rate_punters(
    pbp: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
    k_prior: float = 45.0,
) -> tuple[XPuntModel, dict[str, Any], pd.DataFrame]:
    """Fit xPunt on ``<= train_max_season``, verify locked OOS, and compute Empirical-Bayes Punter ratings."""
    pu = _prep_punts(pbp)
    mdl = XPuntModel.fit(pbp, train_max_season=train_max_season)
    x_net, x_ep = mdl.predict(pu)
    pu["xnet_yards"] = x_net
    pu["net_yds_oe"] = pu["net_punt_yards"] - x_net
    # Positive punt_epv_oe means opponent starts with LOWER expected points than expected (better punt!)
    pu["punt_epv_oe"] = x_ep - pu["opp_start_ep_proxy"]

    tr = pu[pu["season"] <= train_max_season]
    te = pu[pu["season"] > train_max_season]
    base_mean = float(tr["net_punt_yards"].mean())
    oos = {
        "n_punts": int(len(te)),
        "net_mae_xpunt": round(float(np.mean(np.abs(te["net_punt_yards"] - te["xnet_yards"]))), 3),
        "net_mae_const": round(float(np.mean(np.abs(te["net_punt_yards"] - base_mean))), 3),
        "net_rmse_xpunt": round(float(np.sqrt(np.mean((te["net_punt_yards"] - te["xnet_yards"]) ** 2))), 3),
        "net_rmse_const": round(float(np.sqrt(np.mean((te["net_punt_yards"] - base_mean) ** 2))), 3),
        "r2_net_yards": round(float(1.0 - np.var(te["net_punt_yards"] - te["xnet_yards"]) / np.var(te["net_punt_yards"])), 4),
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
    agg["punt_pts_oe_season"] = (65.0 * agg["punt_epv_oe_per_punt"]).round(2)
    agg["punts_eff"] = agg["punts_eff"].round(1)
    ratings = agg[[
        "player_id", "player_name", "position", "last_season", "punts_raw", "punts_eff",
        "avg_net_yds", "i20_pct", "net_yds_oe_per_punt", "punt_epv_oe_per_punt", "punt_pts_oe_season",
    ]].sort_values("punt_pts_oe_season", ascending=False).reset_index(drop=True)
    return mdl, oos, ratings


# ---------------------------------------------------------------------------
# 3. Passing Models (xComp + xYAC -> Best QBs & Best WRs/TEs)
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


def evaluate_and_rate_passing(
    pbp: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 365.0,
) -> tuple[XPassingModels, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit xComp & xYAC on ``<= train_max_season``, benchmark vs nflfastR OOS, and rate QBs & WRs/TEs."""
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
    }

    name_map, pos_map = _lookup_maps(players_bio)
    ps["tw"] = _recency_weights(ps["gameday_dt"], hl_days=hl_days)

    # ---- QB Passing Ratings (CPOE + Air-adjusted Pass EPA + Sack-inclusive Dropback EPA) ----
    all_db = pbp[(pbp["play_type"] == "pass") & pbp["passer_player_id"].notna()].copy()
    all_db["epa"] = pd.to_numeric(all_db["epa"], errors="coerce").fillna(0.0)
    all_db["sack"] = pd.to_numeric(all_db["sack"], errors="coerce").fillna(0.0)
    all_db["tw"] = _recency_weights(all_db["gameday_dt"], hl_days=hl_days)
    all_db["w_epa"] = all_db["epa"] * all_db["tw"]
    all_db["w_sack"] = all_db["sack"] * all_db["tw"]
    qb_db = all_db.groupby("passer_player_id", as_index=False).agg(
        db_raw=("epa", "size"), db_eff=("tw", "sum"), last_season=("season", "max"),
        w_epa=("w_epa", "sum"), w_sack=("w_sack", "sum"), fallback_name=("passer_player_name", "last"),
    ).rename(columns={"passer_player_id": "player_id"})

    ps_q = ps[ps["passer_player_id"].notna()].copy()
    ps_q["w_cpoe"] = ps_q["cpoe_play"] * ps_q["tw"]
    ps_q["w_air"] = ps_q["air_yards"] * ps_q["tw"]
    qb_cp = ps_q.groupby("passer_player_id", as_index=False).agg(
        att_eff=("tw", "sum"), w_cpoe=("w_cpoe", "sum"), w_air=("w_air", "sum"),
    ).rename(columns={"passer_player_id": "player_id"})

    qb = qb_db.merge(qb_cp, on="player_id", how="inner")
    qb["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(qb["player_id"], qb["fallback_name"])]
    qb["position"] = [pos_map.get(str(p), "QB") for p in qb["player_id"]]
    qb = qb[qb["position"] == "QB"].copy()
    lg_epa = float(qb["w_epa"].sum() / max(1.0, qb["db_eff"].sum()))
    lg_sack = float(qb["w_sack"].sum() / max(1.0, qb["db_eff"].sum()))
    qb["cpoe_pct"] = (100.0 * qb["w_cpoe"] / (qb["att_eff"] + 160.0)).round(2)
    qb["adot"] = (qb["w_air"] / np.maximum(1.0, qb["att_eff"])).round(1)
    qb["sack_rate_pct"] = (100.0 * (qb["w_sack"] + 120.0 * lg_sack) / (qb["db_eff"] + 120.0)).round(2)
    qb["pass_epa_oe_per_db"] = ((qb["w_epa"] - qb["db_eff"] * lg_epa) / (qb["db_eff"] + 180.0)).round(4)
    # Composite Passing Skill (pts per 35-dropback game): blend CPOE accuracy value (~0.015 EPA per 1% CPOE) + Dropback EPA OE
    qb["qb_pass_pts_per_game"] = (35.0 * (0.65 * qb["pass_epa_oe_per_db"] + 0.35 * (0.014 * qb["cpoe_pct"]))).round(2)
    qb["db_eff"] = qb["db_eff"].round(1)
    qb_ratings = qb[[
        "player_id", "player_name", "position", "last_season", "db_raw", "db_eff",
        "adot", "cpoe_pct", "sack_rate_pct", "pass_epa_oe_per_db", "qb_pass_pts_per_game",
    ]].sort_values("qb_pass_pts_per_game", ascending=False).reset_index(drop=True)

    # ---- WR / TE Receiving Ratings (CatchOE + YACOE + Target-Earning + Rec EPA/snap) ----
    ps_r = ps[ps["receiver_player_id"].notna()].copy()
    ps_r["w_catch_oe"] = ps_r["cpoe_play"] * ps_r["tw"]
    ps_r["w_yac_oe"] = ps_r["yac_oe_play"].fillna(0.0) * ps_r["tw"]
    ps_r["w_comp"] = ps_r["complete_pass"] * ps_r["tw"]
    ps_r["w_epa"] = ps_r["epa"] * ps_r["tw"]
    ps_r["w_yds"] = pd.to_numeric(ps_r["yards_gained"], errors="coerce").fillna(0.0) * ps_r["tw"]
    ps_r["w_air"] = ps_r["air_yards"] * ps_r["tw"]
    rec = ps_r.groupby("receiver_player_id", as_index=False).agg(
        tgt_raw=("epa", "size"), tgt_eff=("tw", "sum"), last_season=("season", "max"),
        w_comp=("w_comp", "sum"), w_catch_oe=("w_catch_oe", "sum"), w_yac_oe=("w_yac_oe", "sum"),
        w_epa=("w_epa", "sum"), w_yds=("w_yds", "sum"), w_air=("w_air", "sum"),
        fallback_name=("receiver_player_name", "last"),
    ).rename(columns={"receiver_player_id": "player_id"})

    # Merge recency-weighted offensive snaps so target-earning rate (targets/snap) & Rec EPA/snap are exact!
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        g_dt = pbp[["game_id", "gameday_dt"]].drop_duplicates("game_id")
        sc = snap_counts[["game_id", "gsis_id", "offense_snaps"]].dropna(subset=["gsis_id"]).merge(g_dt, on="game_id", how="inner")
        sc["tw"] = _recency_weights(sc["gameday_dt"], hl_days=hl_days)
        sc["w_snaps"] = pd.to_numeric(sc["offense_snaps"], errors="coerce").fillna(0.0) * sc["tw"]
        sc_agg = sc.groupby("gsis_id", as_index=False)["w_snaps"].sum().rename(columns={"gsis_id": "player_id", "w_snaps": "snaps_eff"})
        rec = rec.merge(sc_agg, on="player_id", how="left")
        rec["snaps_eff"] = rec["snaps_eff"].fillna(rec["tgt_eff"] * 4.5)
    else:
        rec["snaps_eff"] = rec["tgt_eff"] * 4.5

    rec["player_name"] = [name_map.get(str(p), str(fn)) for p, fn in zip(rec["player_id"], rec["fallback_name"])]
    rec["position"] = [pos_map.get(str(p), "WR") for p in rec["player_id"]]
    rec = rec[rec["position"].isin(["WR", "TE"])].copy()
    rec["snaps_eff"] = np.maximum(rec["snaps_eff"], rec["tgt_eff"] * 2.5)
    rec["catch_oe_pct"] = (100.0 * rec["w_catch_oe"] / (rec["tgt_eff"] + 55.0)).round(2)
    rec["yac_oe_per_rec"] = (rec["w_yac_oe"] / (rec["w_comp"] + 35.0)).round(2)
    rec["tgt_per_snap"] = (rec["tgt_eff"] / (rec["snaps_eff"] + 250.0)).round(4)
    rec["yds_per_snap"] = (rec["w_yds"] / (rec["snaps_eff"] + 250.0)).round(3)
    rec["rec_epa_per_snap"] = (rec["w_epa"] / (rec["snaps_eff"] + 280.0)).round(4)
    # Position-baseline centered Receiving Points Over Average per game (50 snaps/g)
    # Combines per-snap receiving EPA (volume + efficiency) + CatchOE + YACOE
    pos_base_epa = rec.groupby("position")["rec_epa_per_snap"].transform("median")
    raw_val_snap = (rec["rec_epa_per_snap"] - pos_base_epa) + 0.0012 * rec["catch_oe_pct"] + 0.0025 * rec["yac_oe_per_rec"]
    rec["wr_rec_pts_per_game"] = (50.0 * raw_val_snap).round(2)
    rec["tgt_eff"] = rec["tgt_eff"].round(1)
    rec["snaps_eff"] = rec["snaps_eff"].round(1)
    wr_ratings = rec[[
        "player_id", "player_name", "position", "last_season", "tgt_raw", "tgt_eff", "snaps_eff",
        "catch_oe_pct", "yac_oe_per_rec", "tgt_per_snap", "yds_per_snap", "rec_epa_per_snap", "wr_rec_pts_per_game",
    ]].sort_values("wr_rec_pts_per_game", ascending=False).reset_index(drop=True)

    return mdl, oos, qb_ratings, wr_ratings


# ---------------------------------------------------------------------------
# 4. Rushing Model (xRY -> Best RBs, Run-Blocking OL, & Run-Stopping Front-7)
# ---------------------------------------------------------------------------

def _prep_runs(pbp: pd.DataFrame) -> pd.DataFrame:
    rn = pbp[
        (pbp["play_type"] == "run")
        & (pd.to_numeric(pbp["qb_kneel"], errors="coerce").fillna(0.0) < 0.5)
        & pbp["yards_gained"].notna()
    ].copy()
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

    @classmethod
    def fit(cls, pbp: pd.DataFrame, *, train_max_season: int = 2024) -> "XRYModel":
        rn = _prep_runs(pbp)
        tr = rn[rn["season"] <= train_max_season]
        m = lgb.LGBMRegressor(
            n_estimators=180, learning_rate=0.03, num_leaves=23, min_child_samples=80,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=3.0, reg_lambda=20.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        ).fit(tr[list(XRY_FEATS)].to_numpy(float), tr["yards_gained"].to_numpy(float))
        return cls(mdl=m)

    def predict(self, rn: pd.DataFrame) -> np.ndarray:
        return self.mdl.predict(rn[list(XRY_FEATS)].to_numpy(float))


def evaluate_and_rate_rushing_and_ol(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[XRYModel, dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit xRY (RYOE) on ``<= train_max_season`` and jointly decouple RB, Run-Blocking OL, & Front-7 Run-Stop."""
    rn = _prep_runs(pbp)
    mdl = XRYModel.fit(pbp, train_max_season=train_max_season)
    rn["xry"] = mdl.predict(rn)
    rn["ryoe"] = rn["yards_gained"] - rn["xry"]

    tr = rn[rn["season"] <= train_max_season]
    te = rn[rn["season"] > train_max_season]
    base_m = float(tr["yards_gained"].mean())
    oos = {
        "n_runs": int(len(te)),
        "mae_xry": round(float(np.mean(np.abs(te["yards_gained"] - te["xry"]))), 3),
        "mae_const": round(float(np.mean(np.abs(te["yards_gained"] - base_m))), 3),
        "rmse_xry": round(float(np.sqrt(np.mean((te["yards_gained"] - te["xry"]) ** 2))), 3),
        "rmse_const": round(float(np.sqrt(np.mean((te["yards_gained"] - base_m) ** 2))), 3),
    }

    name_map, pos_map = _lookup_maps(players_bio)
    rn["tw"] = _recency_weights(rn["gameday_dt"], hl_days=hl_days)

    # Joint Sparse Ridge Decomposition on Rushing Plays:
    #   ryoe_play = beta_RB[rusher] + sum(beta_OL[ol in 5 OL]) - sum(beta_DEF[def in Front-7/11])
    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = rn.merge(part_sub, on=["game_id", "play_id"], how="left")
    m_play = m[m["offense_players"].notna() & m["defense_players"].notna()].reset_index(drop=True)
    part_games = set(m_play["game_id"].unique())

    col_to_idx: dict[tuple[str, str], int] = {}
    row_i: list[int] = []
    col_i: list[int] = []
    val_d: list[float] = []
    y_l: list[float] = []
    w_l: list[float] = []

    def _gc(pid: str, role: str) -> int:
        k = (pid, role)
        idx = col_to_idx.get(k)
        if idx is None:
            idx = len(col_to_idx)
            col_to_idx[k] = idx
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
        row_i.append(cur); col_i.append(_gc(rusher, "rb")); val_d.append(1.0)
        for p in ol_ids:
            row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(1.0)
        for p in def_ids:
            row_i.append(cur); col_i.append(_gc(p, "def")); val_d.append(-1.0)
        y_l.append(float(r.ryoe))
        w_l.append(float(r.tw))
        cur += 1

    # Seamless 2026 snap-fraction extension for games lacking play-level participation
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
        gm = m_miss[m_miss["rusher_player_id"].notna()].groupby(["game_id", "posteam", "defteam", "rusher_player_id"], as_index=False).agg(
            n_car=("ryoe", "size"), mean_ryoe=("ryoe", "mean"), tw=("tw", "mean"),
        )
        for r in gm.itertuples(index=False):
            osc = sc_gt.get((str(r.game_id), str(r.posteam)))
            dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
            if osc is None or dsc is None:
                continue
            ol_act = osc[(osc["offense_pct"] >= 0.20) & (osc["position"].astype(str).str.upper().isin(OL_POSITIONS))]
            df_act = dsc[dsc["defense_pct"] >= 0.15]
            if len(ol_act) < 4 or len(df_act) < 9:
                continue
            row_i.append(cur); col_i.append(_gc(str(r.rusher_player_id), "rb")); val_d.append(1.0)
            for p, pct in zip(ol_act["gsis_id"], ol_act["offense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "ol")); val_d.append(float(pct))
            for p, pct in zip(df_act["gsis_id"], df_act["defense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "def")); val_d.append(-float(pct))
            y_l.append(float(r.mean_ryoe))
            w_l.append(float(r.n_car) * float(r.tw) * 0.85)
            cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items():
        idx_to_key[i] = k

    # Bayesian shrinkage lambdas (yards^2 / tau^2): RB=180 carries, OL=1,800 run snaps, DEF=2,600 run snaps
    lambdas = np.full(n_cols + 1, 2600.0, dtype=float)
    for i, (_, role) in enumerate(idx_to_key):
        if role == "rb":
            lambdas[i] = 180.0
        elif role == "ol":
            lambdas[i] = 1800.0
        else:
            lambdas[i] = 2600.0
    lambdas[n_cols] = 1.0

    beta = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas)[:n_cols]

    # Raw RB stats for reference alongside OL-adjusted rb_ryoe_skill
    rb_raw = rn[rn["rusher_player_id"].notna()].groupby("rusher_player_id", as_index=False).agg(
        car_raw=("ryoe", "size"),
        car_eff=("tw", "sum"),
        last_season=("season", "max"),
        w_yds=("yards_gained", lambda s: float(np.sum(s * rn.loc[s.index, "tw"]))),
        w_ryoe=("ryoe", lambda s: float(np.sum(s * rn.loc[s.index, "tw"]))),
        w_epa=("epa", lambda s: float(np.sum(s * rn.loc[s.index, "tw"]))),
        fallback_name=("rusher_player_name", "last"),
    ).rename(columns={"rusher_player_id": "player_id"})
    rb_raw_idx = rb_raw.set_index("player_id")

    # Last season per player from snaps/pbp
    last_sea_map: dict[str, int] = {}
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        last_sea_map = dict(snap_counts.dropna(subset=["gsis_id"]).groupby("gsis_id")["season"].max().astype(int))

    rb_rows, ol_rows, def_rows = [], [], []
    for i, (pid, role) in enumerate(idx_to_key):
        pos = pos_map.get(pid, "UNK")
        nm = name_map.get(pid, pid)
        if role == "rb" and pos == "RB":
            rr = rb_raw_idx.loc[pid] if pid in rb_raw_idx.index else None
            car_eff = float(rr["car_eff"]) if rr is not None else float(n_eff[i])
            raw_ryoe = float(rr["w_ryoe"] / (car_eff + 140.0)) if rr is not None else 0.0
            ypc = float(rr["w_yds"] / max(1.0, car_eff)) if rr is not None else 0.0
            epa_att = float(rr["w_epa"] / (car_eff + 140.0)) if rr is not None else 0.0
            rb_rows.append({
                "player_id": pid, "player_name": nm if nm != pid else (str(rr["fallback_name"]) if rr is not None else pid),
                "position": pos, "last_season": int(rr["last_season"]) if rr is not None else last_sea_map.get(pid, 0),
                "carries_raw": int(rr["car_raw"]) if rr is not None else int(round(n_eff[i])),
                "carries_eff": round(car_eff, 1),
                "ypc": round(ypc, 2),
                "raw_ryoe_per_att": round(raw_ryoe, 3),
                "ol_adj_ryoe_per_att": round(float(beta[i]), 3),
                "rush_epa_per_att": round(epa_att, 4),
                # ~0.075 EPA per rushing yard * 16 carries/game -> RB Rush Pts Over Average per game
                "rb_rush_pts_per_game": round(16.0 * 0.075 * float(beta[i]), 3),
            })
        elif role == "ol" and pos in OL_POSITIONS:
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "run_snaps_eff": round(float(n_eff[i]), 1),
                "ol_runblock_ryoe_per_snap": round(float(beta[i]), 4),
                # 26 run snaps/game * 0.075 EPA/yd
                "ol_runblock_pts_per_game": round(26.0 * 0.075 * float(beta[i]), 3),
            })
        elif role == "def" and pos in DEF_RUSH_POSITIONS:
            def_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "run_snaps_eff": round(float(n_eff[i]), 1),
                "def_runstop_ryoe_per_snap": round(float(beta[i]), 4),
                "def_runstop_pts_per_game": round(24.0 * 0.075 * float(beta[i]), 3),
            })

    rb_df = pd.DataFrame(rb_rows).sort_values("ol_adj_ryoe_per_att", ascending=False).reset_index(drop=True)
    ol_df = pd.DataFrame(ol_rows).sort_values("ol_runblock_ryoe_per_snap", ascending=False).reset_index(drop=True)
    def_df = pd.DataFrame(def_rows).sort_values("def_runstop_ryoe_per_snap", ascending=False).reset_index(drop=True)
    return mdl, oos, rb_df, ol_df, def_df


# ---------------------------------------------------------------------------
# 5. Pass-Protection & Pass-Rush Model (xDisrupt -> Pass-Block OL & EDGE/DL)
# ---------------------------------------------------------------------------

def evaluate_and_rate_pass_pro_rush(
    pbp: pd.DataFrame,
    participation: pd.DataFrame,
    *,
    snap_counts: pd.DataFrame | None = None,
    player_week: pd.DataFrame | None = None,
    train_max_season: int = 2024,
    players_bio: pd.DataFrame | None = None,
    hl_days: float = 420.0,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit expected pass disruption (sack + 0.45*qb_hit) and jointly decouple Pass-Blocking OL & EDGE/DL Pass-Rush."""
    ps = pbp[(pbp["play_type"] == "pass") & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)].copy()
    ps["sack"] = pd.to_numeric(ps["sack"], errors="coerce").fillna(0.0)
    ps["qb_hit"] = pd.to_numeric(ps["qb_hit"], errors="coerce").fillna(0.0)
    ps["disrupt"] = np.clip(ps["sack"] + 0.45 * np.maximum(0.0, ps["qb_hit"] - ps["sack"]), 0.0, 1.0)
    ps["down"] = pd.to_numeric(ps["down"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    ps["ydstogo"] = pd.to_numeric(ps["ydstogo"], errors="coerce").fillna(10.0).clip(1.0, 35.0)
    ps["yardline_100"] = pd.to_numeric(ps["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    ps["shotgun"] = pd.to_numeric(ps["shotgun"], errors="coerce").fillna(0.0)
    ps["no_huddle"] = pd.to_numeric(ps["no_huddle"], errors="coerce").fillna(0.0)
    ps["score_differential"] = pd.to_numeric(ps["score_differential"], errors="coerce").fillna(0.0).clip(-35.0, 35.0)
    ps["game_seconds_remaining"] = pd.to_numeric(ps["game_seconds_remaining"], errors="coerce").fillna(1800.0)

    tr = ps[ps["season"] <= train_max_season]
    te = ps[ps["season"] > train_max_season]
    mdl = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
        n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
    ).fit(tr[list(XDISRUPT_FEATS)].to_numpy(float), tr["disrupt"].to_numpy(float))
    ps["xdisrupt"] = np.clip(mdl.predict(ps[list(XDISRUPT_FEATS)].to_numpy(float)), 0.01, 0.50)
    # Positive pass_pro_oe = FEWER sacks/hits than expected (good for OL & QB; negative = good for EDGE/DL!)
    ps["pass_pro_oe"] = ps["xdisrupt"] - ps["disrupt"]

    te_p = np.clip(mdl.predict(te[list(XDISRUPT_FEATS)].to_numpy(float)), 0.01, 0.50)
    oos = {
        "n_dropbacks": int(len(te)),
        "rmse_xdisrupt": round(float(np.sqrt(np.mean((te["disrupt"] - te_p) ** 2))), 5),
        "rmse_const": round(float(np.sqrt(np.mean((te["disrupt"] - float(tr["disrupt"].mean())) ** 2))), 5),
    }

    name_map, pos_map = _lookup_maps(players_bio)
    ps["tw"] = _recency_weights(ps["gameday_dt"], hl_days=hl_days)

    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = ps.merge(part_sub, on=["game_id", "play_id"], how="left")
    m_play = m[m["offense_players"].notna() & m["defense_players"].notna()].reset_index(drop=True)
    part_games = set(m_play["game_id"].unique())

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
        off_ids = [p for p in str(r.offense_players).split(";") if p]
        def_ids = [p for p in str(r.defense_players).split(";") if p]
        ol_ids = [p for p in off_ids if pos_map.get(p, "UNK") in OL_POSITIONS]
        pr_ids = [p for p in def_ids if pos_map.get(p, "UNK") in DEF_RUSH_POSITIONS]
        if len(ol_ids) < 3 or len(pr_ids) < 3:
            continue
        qb_id = str(r.passer_player_id) if pd.notna(r.passer_player_id) else ""
        if qb_id:
            row_i.append(cur); col_i.append(_gc(qb_id, "qb")); val_d.append(1.0)
        for p in ol_ids:
            row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(1.0)
        for p in pr_ids:
            # Subtract defense so positive beta_def means MORE sacks/hits generated (better pass rusher!)
            row_i.append(cur); col_i.append(_gc(p, "def")); val_d.append(-1.0)
        y_l.append(float(r.pass_pro_oe))
        w_l.append(float(r.tw))
        cur += 1

    # 2026 live snap-fraction extension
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
        gm = m_miss[m_miss["passer_player_id"].notna()].groupby(["game_id", "posteam", "defteam", "passer_player_id"], as_index=False).agg(
            n_db=("pass_pro_oe", "size"), mean_oe=("pass_pro_oe", "mean"), tw=("tw", "mean"),
        )
        for r in gm.itertuples(index=False):
            osc = sc_gt.get((str(r.game_id), str(r.posteam)))
            dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
            if osc is None or dsc is None: continue
            ol_act = osc[(osc["offense_pct"] >= 0.20) & (osc["position"].astype(str).str.upper().isin(OL_POSITIONS))]
            pr_act = dsc[(dsc["defense_pct"] >= 0.20) & (dsc["position"].astype(str).str.upper().isin(DEF_RUSH_POSITIONS))]
            if len(ol_act) < 4 or len(pr_act) < 4: continue
            row_i.append(cur); col_i.append(_gc(str(r.passer_player_id), "qb")); val_d.append(1.0)
            for p, pct in zip(ol_act["gsis_id"], ol_act["offense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "ol")); val_d.append(float(pct))
            for p, pct in zip(pr_act["gsis_id"], pr_act["defense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "def")); val_d.append(-float(pct))
            y_l.append(float(r.mean_oe))
            w_l.append(float(r.n_db) * float(r.tw) * 0.85)
            cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items():
        idx_to_key[i] = k

    lambdas = np.full(n_cols + 1, 2200.0, dtype=float)
    for i, (_, role) in enumerate(idx_to_key):
        lambdas[i] = 450.0 if role == "qb" else (2400.0 if role == "ol" else 2000.0)
    lambdas[n_cols] = 1.0
    beta = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas)[:n_cols]

    # Individual sack + QB-hit per-pass-snap Empirical-Bayes prior for Pass-Rushers
    # (separates true individual pass rushers like Garrett/Bonitto/Hutchinson from off-ball LBs in blitz schemes!)
    ind_pr_rate: dict[str, tuple[float, float]] = {}  # pid -> (sacks_eff, qbhits_eff)
    if player_week is not None and not player_week.empty:
        pws = player_week.copy()
        if "season" in pws.columns:
            max_yr = int(pws["season"].max())
            sw = np.power(0.65, np.maximum(0, max_yr - pws["season"].to_numpy(float)))
            sk = pd.to_numeric(pws["def_sacks"], errors="coerce").fillna(0.0).to_numpy(float) if "def_sacks" in pws.columns else np.zeros(len(pws))
            qh = pd.to_numeric(pws["def_qb_hits"], errors="coerce").fillna(0.0).to_numpy(float) if "def_qb_hits" in pws.columns else np.zeros(len(pws))
            tmp_pr = pd.DataFrame({"pid": pws["player_id"].astype(str), "sk": sk * sw, "qh": qh * sw})
            agg_pr = tmp_pr.groupby("pid", as_index=False).sum()
            for r_pr in agg_pr.itertuples(index=False):
                ind_pr_rate[str(r_pr.pid)] = (float(r_pr.sk), float(r_pr.qh))

    last_sea_map: dict[str, int] = {}
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        last_sea_map = dict(snap_counts.dropna(subset=["gsis_id"]).groupby("gsis_id")["season"].max().astype(int))

    ol_rows, pr_rows = [], []
    for i, (pid, role) in enumerate(idx_to_key):
        pos = pos_map.get(pid, "UNK")
        nm = name_map.get(pid, pid)
        if role == "ol" and pos in OL_POSITIONS:
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "pass_snaps_eff": round(float(n_eff[i]), 1),
                "ol_passpro_oe_pct": round(100.0 * float(beta[i]), 3),
                # ~1.65 EPA per sack-equivalent * 36 pass snaps/game
                "ol_passpro_pts_per_game": round(36.0 * 1.65 * float(beta[i]), 3),
            })
        elif role == "def" and pos in DEF_RUSH_POSITIONS:
            sk_w, qh_w = ind_pr_rate.get(pid, (0.0, 0.0))
            # Individual disruption rate (sacks + 0.45 * extra QB hits) per pass snap, shrunk with k=250 pass snaps
            ind_disrupt = (sk_w + 0.45 * max(0.0, qh_w - sk_w)) / (float(n_eff[i]) + 250.0)
            pr_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "pass_snaps_eff": round(float(n_eff[i]), 1),
                "sacks_eff": round(sk_w, 1),
                "qbhits_eff": round(qh_w, 1),
                "ind_disrupt_pct": round(100.0 * ind_disrupt, 2),
                "onoff_passrush_oe_pct": round(100.0 * float(beta[i]), 3),
            })

    ol_df = pd.DataFrame(ol_rows).sort_values("ol_passpro_oe_pct", ascending=False).reset_index(drop=True)
    pr_df = pd.DataFrame(pr_rows)
    if not pr_df.empty:
        # Center individual disruption rate around qualified Front-7 mean & combine with 22-man on/off disruption!
        qual_m = pr_df["pass_snaps_eff"] >= 150.0
        base_ind = float(pr_df.loc[qual_m, "ind_disrupt_pct"].mean()) if qual_m.any() else 0.0
        ind_oe = pr_df["ind_disrupt_pct"] - base_ind
        pr_df["def_passrush_oe_pct"] = (0.65 * ind_oe + 0.35 * pr_df["onoff_passrush_oe_pct"]).round(3)
        pr_df["def_passrush_pts_per_game"] = (32.0 * 1.65 * (pr_df["def_passrush_oe_pct"] / 100.0)).round(3)
        pr_df = pr_df.sort_values("def_passrush_oe_pct", ascending=False).reset_index(drop=True)
    return oos, ol_df, pr_df
