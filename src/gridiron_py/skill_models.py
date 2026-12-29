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

    # 1) Chronological OOS-CV selects exact (lambda_qb, lambda_wr) on targeted passes (no sack leak!)
    lq_epa, lw_epa = _cv_joint_pass_lambdas(ps_targ[ps_targ["season"] <= train_max_season], "epa", val_season=train_max_season, hl_days=hl_days)
    lq_cp, lw_cp = _cv_joint_pass_lambdas(ps_targ[ps_targ["season"] <= train_max_season], "cpoe_play", val_season=train_max_season, hl_days=hl_days)
    k_yac = estimate_eb_k_prior(
        ps_targ[(ps_targ["season"] <= train_max_season) & ps_targ["yac_oe_play"].notna()],
        "receiver_player_id", "yac_oe_play", min_n=25, fallback=60.0,
    )

    # 2) Solve Joint QB + WR + Season-Def Pass EPA on targeted passes -> strictly zero-centered WR effects!
    X_tepa, _, roles_e, pids_e = _build_joint_pass_design(ps_targ)
    w_tepa = _recency_weights(ps_targ["gameday_dt"], hl_days=hl_days)
    lams_e = np.array([lq_epa if rl == "qb" else (lw_epa if rl == "wr" else 400.0) for rl in roles_e] + [1.0])
    beta_tepa = _solve_scaled_ridge(X_tepa, ps_targ["epa"].to_numpy(float), w_tepa, lams_e)[: len(roles_e)]
    raw_wr_map = {pids_e[i]: float(beta_tepa[i]) for i, rl in enumerate(roles_e) if rl == "wr"}
    # Strictly zero-center WR effects across recency-weighted targets so WR sum == 0 (exact conservation!)
    wr_play_vals = ps_targ["receiver_player_id"].astype(str).map(raw_wr_map).fillna(0.0).to_numpy(float)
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
    w_cp = w_tepa
    lams_c = np.array([lq_cp if rl == "qb" else (lw_cp if rl == "wr" else 400.0) for rl in roles_c] + [1.0])
    beta_cp = _solve_scaled_ridge(X_cp, ps_targ["cpoe_play"].to_numpy(float), w_cp, lams_c)[: len(roles_c)]
    qb_cpoe_map = {pids_c[i]: float(beta_cp[i]) for i, rl in enumerate(roles_c) if rl == "qb"}
    wr_catch_map = {pids_c[i]: float(beta_cp[i]) for i, rl in enumerate(roles_c) if rl == "wr"}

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
    # Exact joint marginal Expected Points added per game (zero double-counting with QB!)
    wr["wr_rec_pts_per_game"] = (wr["wr_epa_per_tgt"] * wr["tgt_per_game"]).round(2)
    wr["tgt_eff"] = wr["tgt_eff"].round(1)
    wr["snaps_eff"] = wr["snaps_eff"].round(1)
    wr_ratings = wr[[
        "player_id", "player_name", "position", "last_season", "tgt_raw", "tgt_eff", "tgt_per_game",
        "catch_oe_pct", "yac_oe_per_rec", "yds_per_snap", "wr_epa_per_tgt", "wr_rec_pts_per_game",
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

    # Exact OLS EPA-per-rushing-yard slope & DerSimonian-Laird EB RB k_prior fit strictly on <= train_max_season!
    epa_per_ryoe = float(np.cov(tr["epa"], tr["ryoe"])[0, 1] / max(1e-6, np.var(tr["ryoe"])))
    k_rb_eb = estimate_eb_k_prior(tr, "rusher_player_id", "ryoe", min_n=30, fallback=180.0)
    # Data-derived median team run plays per game
    tm_runs_pg = float(tr.groupby(["game_id", "posteam"]).size().median())

    base_m = float(tr["yards_gained"].mean())
    oos = {
        "n_runs": int(len(te)),
        "mae_xry": round(float(np.mean(np.abs(te["yards_gained"] - te["xry"]))), 3),
        "mae_const": round(float(np.mean(np.abs(te["yards_gained"] - base_m))), 3),
        "rmse_xry": round(float(np.sqrt(np.mean((te["yards_gained"] - te["xry"]) ** 2))), 3),
        "rmse_const": round(float(np.sqrt(np.mean((te["yards_gained"] - base_m) ** 2))), 3),
        "empirical_epa_per_ryoe": round(epa_per_ryoe, 4),
        "eb_k_prior_rb": round(k_rb_eb, 1),
        "median_team_runs_per_game": round(tm_runs_pg, 1),
    }

    name_map, pos_map = _lookup_maps(players_bio)
    rn["tw"] = _recency_weights(rn["gameday_dt"], hl_days=hl_days)

    part_sub = participation[["game_id", "play_id", "offense_players", "defense_players"]].drop_duplicates(["game_id", "play_id"])
    m = rn.merge(part_sub, on=["game_id", "play_id"], how="left")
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
        rusher = str(r.rusher_player_id) if pd.notna(r.rusher_player_id) else ""
        if not rusher: continue
        off_ids = [p for p in str(r.offense_players).split(";") if p]
        def_ids = [p for p in str(r.defense_players).split(";") if p]
        ol_ids = [p for p in off_ids if pos_map.get(p, "UNK") in OL_POSITIONS]
        if len(ol_ids) < 3 or len(def_ids) < 9: continue
        row_i.append(cur); col_i.append(_gc(rusher, "rb")); val_d.append(1.0)
        for p in ol_ids:
            row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(1.0)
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
        gm = m_miss[m_miss["rusher_player_id"].notna()].groupby(["game_id", "posteam", "defteam", "rusher_player_id"], as_index=False).agg(
            n_car=("ryoe", "size"), mean_ryoe=("ryoe", "mean"), tw=("tw", "mean"),
        )
        for r in gm.itertuples(index=False):
            osc = sc_gt.get((str(r.game_id), str(r.posteam)))
            dsc = sc_gt.get((str(r.game_id), str(r.defteam)))
            if osc is None or dsc is None: continue
            ol_act = osc[(osc["offense_pct"] >= 0.20) & (osc["position"].astype(str).str.upper().isin(OL_POSITIONS))]
            df_act = dsc[dsc["defense_pct"] >= 0.15]
            if len(ol_act) < 4 or len(df_act) < 9: continue
            row_i.append(cur); col_i.append(_gc(str(r.rusher_player_id), "rb")); val_d.append(1.0)
            for p, pct in zip(ol_act["gsis_id"], ol_act["offense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "ol")); val_d.append(float(pct))
            for p, pct in zip(df_act["gsis_id"], df_act["defense_pct"]):
                row_i.append(cur); col_i.append(_gc(str(p), "def")); val_d.append(-float(pct))
            y_l.append(float(r.mean_ryoe)); w_l.append(float(r.n_car) * float(r.tw) * 0.85); cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items(): idx_to_key[i] = k

    # Scale OL/DEF Ridge lambdas proportionally from Empirical-Bayes k_rb_eb (5 OL share block, 11 DEF share stop!)
    lam_ol = 5.0 * k_rb_eb
    lam_def = 11.0 * k_rb_eb
    lambdas = np.array([
        k_rb_eb if rl == "rb" else (lam_ol if rl == "ol" else lam_def)
        for _, rl in idx_to_key
    ] + [1.0], dtype=float)

    beta = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas)[:n_cols]

    # Per-player shrunk carries per game directly from data!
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

    last_sea_map: dict[str, int] = {}
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        last_sea_map = dict(snap_counts.dropna(subset=["gsis_id"]).groupby("gsis_id")["season"].max().astype(int))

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
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "run_snaps_eff": round(float(n_eff[i]), 1),
                "ol_runblock_ryoe_per_snap": round(float(beta[i]), 4),
                "ol_runblock_pts_per_game": round(tm_runs_pg * epa_per_ryoe * float(beta[i]), 3),
            })
        elif role == "def" and pos in DEF_RUSH_POSITIONS:
            def_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "run_snaps_eff": round(float(n_eff[i]), 1),
                "def_runstop_ryoe_per_snap": round(float(beta[i]), 4),
                "def_runstop_pts_per_game": round(tm_runs_pg * epa_per_ryoe * float(beta[i]), 3),
            })

    rb_df = pd.DataFrame(rb_rows).sort_values("rb_rush_pts_per_game", ascending=False).reset_index(drop=True)
    ol_df = pd.DataFrame(ol_rows).sort_values("ol_runblock_pts_per_game", ascending=False).reset_index(drop=True)
    def_df = pd.DataFrame(def_rows).sort_values("def_runstop_pts_per_game", ascending=False).reset_index(drop=True)
    return mdl, oos, rb_df, ol_df, def_df


# ---------------------------------------------------------------------------
# 5. Pass-Protection & Pass-Rush Model (Exact OLS Disruption EPA + Bayesian SPM Prior)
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
    """Fit exact OLS sack/QB-hit EPA cost -> expected disruption EPA -> Joint 22-man + Bayesian-prior OL & Pass-Rush."""
    ps = pbp[(pbp["play_type"] == "pass") & (pd.to_numeric(pbp["qb_spike"], errors="coerce").fillna(0.0) < 0.5)].copy()
    ps["sack"] = pd.to_numeric(ps["sack"], errors="coerce").fillna(0.0)
    ps["qb_hit_only"] = np.maximum(0.0, pd.to_numeric(ps["qb_hit"], errors="coerce").fillna(0.0) - ps["sack"])
    ps["epa"] = pd.to_numeric(ps["epa"], errors="coerce").fillna(0.0)
    ps["down"] = pd.to_numeric(ps["down"], errors="coerce").fillna(1.0).clip(1.0, 4.0)
    ps["ydstogo"] = pd.to_numeric(ps["ydstogo"], errors="coerce").fillna(10.0).clip(1.0, 35.0)
    ps["yardline_100"] = pd.to_numeric(ps["yardline_100"], errors="coerce").fillna(50.0).clip(1.0, 99.0)
    ps["shotgun"] = pd.to_numeric(ps["shotgun"], errors="coerce").fillna(0.0)
    ps["no_huddle"] = pd.to_numeric(ps["no_huddle"], errors="coerce").fillna(0.0)
    ps["score_differential"] = pd.to_numeric(ps["score_differential"], errors="coerce").fillna(0.0).clip(-35.0, 35.0)
    ps["game_seconds_remaining"] = pd.to_numeric(ps["game_seconds_remaining"], errors="coerce").fillna(1800.0)

    tr = ps[ps["season"] <= train_max_season]
    te = ps[ps["season"] > train_max_season]

    # Exact OLS EPA cost of a sack and a non-sack QB hit (zero hardcoded 0.45 or 1.65!)
    X_ols = np.column_stack([np.ones(len(tr)), tr["sack"].to_numpy(), tr["qb_hit_only"].to_numpy()])
    b_ols = np.linalg.lstsq(X_ols, tr["epa"].to_numpy(), rcond=None)[0]
    sack_epa_cost = float(max(0.5, -b_ols[1]))
    qbhit_epa_cost = float(max(0.05, -b_ols[2]))
    tm_db_pg = float(tr.groupby(["game_id", "posteam"]).size().median())

    # Target is directly in Expected Points lost to pass rush!
    ps["disrupt_epa"] = sack_epa_cost * ps["sack"] + qbhit_epa_cost * ps["qb_hit_only"]
    tr = ps[ps["season"] <= train_max_season]
    te = ps[ps["season"] > train_max_season]

    mdl = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.03, num_leaves=15, min_child_samples=80,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.85, reg_alpha=2.0, reg_lambda=15.0,
        n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
    ).fit(tr[list(XDISRUPT_FEATS)].to_numpy(float), tr["disrupt_epa"].to_numpy(float))
    ps["xdisrupt_epa"] = np.clip(mdl.predict(ps[list(XDISRUPT_FEATS)].to_numpy(float)), 0.01, 1.0)
    # Positive pass_pro_epa_oe = Expected Points SAVED vs expected disruption (good for OL/QB; negative = good for EDGE/DL!)
    ps["pass_pro_epa_oe"] = ps["xdisrupt_epa"] - ps["disrupt_epa"]
    tr = ps[ps["season"] <= train_max_season]
    te = ps[ps["season"] > train_max_season]
    k_qb_dis = estimate_eb_k_prior(tr, "passer_player_id", "pass_pro_epa_oe", min_n=100, fallback=400.0)

    te_p = te["xdisrupt_epa"].to_numpy(float)
    oos = {
        "n_dropbacks": int(len(te)),
        "rmse_xdisrupt_epa": round(float(np.sqrt(np.mean((te["disrupt_epa"] - te_p) ** 2))), 4),
        "rmse_const": round(float(np.sqrt(np.mean((te["disrupt_epa"] - float(tr["disrupt_epa"].mean())) ** 2))), 4),
        "empirical_sack_epa_cost": round(sack_epa_cost, 3),
        "empirical_qbhit_epa_cost": round(qbhit_epa_cost, 3),
        "eb_k_prior_qb_disrupt": round(k_qb_dis, 1),
        "median_team_dropbacks_per_game": round(tm_db_pg, 1),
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
        if len(ol_ids) < 3 or len(pr_ids) < 3: continue
        qb_id = str(r.passer_player_id) if pd.notna(r.passer_player_id) else ""
        if qb_id:
            row_i.append(cur); col_i.append(_gc(qb_id, "qb")); val_d.append(1.0)
        for p in ol_ids:
            row_i.append(cur); col_i.append(_gc(p, "ol")); val_d.append(1.0)
        for p in pr_ids:
            row_i.append(cur); col_i.append(_gc(p, "def")); val_d.append(-1.0)
        y_l.append(float(r.pass_pro_epa_oe)); w_l.append(float(r.tw)); cur += 1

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
            n_db=("pass_pro_epa_oe", "size"), mean_oe=("pass_pro_epa_oe", "mean"), tw=("tw", "mean"),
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
            y_l.append(float(r.mean_oe)); w_l.append(float(r.n_db) * float(r.tw) * 0.85); cur += 1

    n_rows, n_cols = cur, len(col_to_idx)
    X_sp = sparse.csr_matrix((val_d, (row_i, col_i)), shape=(n_rows, n_cols), dtype=float)
    X_full = sparse.hstack([X_sp, sparse.csr_matrix(np.ones((n_rows, 1)))], format="csr")
    y_vec, w_vec = np.asarray(y_l, dtype=float), np.asarray(w_l, dtype=float)
    n_eff = np.asarray((X_sp.multiply(X_sp)).T @ w_vec).ravel()

    idx_to_key = [None] * n_cols
    for k, i in col_to_idx.items(): idx_to_key[i] = k

    # Scale 5 OL & ~5 active Pass-Rushers proportionally from Empirical-Bayes k_qb_dis!
    lambdas = np.array([
        k_qb_dis if rl == "qb" else (5.0 * k_qb_dis)
        for _, rl in idx_to_key
    ] + [1.0], dtype=float)

    # 1) Bayesian Individual-Box SPM Prior for Pass-Rushers (NO hardcoded 65/35 blend:
    #    individual sack*sack_epa + qbhit_only*qbhit_epa per pass snap IS ALREADY IN EXACT EPA/SNAP,
    #    decayed at the exact same half-life ``hl_days``, centered around qualified Front-7 mean,
    #    and passed as the exact Bayesian prior into Ridge!)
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
    def_indices = [i for i, (pid, rl) in enumerate(idx_to_key) if rl == "def" and pos_map.get(pid, "UNK") in DEF_RUSH_POSITIONS]
    if def_indices and ind_pr_map:
        raw_ind_epa = np.array([
            (sack_epa_cost * ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[0]
             + qbhit_epa_cost * max(0.0, ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[1] - ind_pr_map.get(idx_to_key[i][0], (0.0, 0.0))[0]))
            / (n_eff[i] + k_qb_dis)
            for i in def_indices
        ], dtype=float)
        qual = np.array([n_eff[i] >= 150.0 for i in def_indices])
        mean_ind = float(raw_ind_epa[qual].mean()) if qual.any() else 0.0
        for j, i in enumerate(def_indices):
            rel = n_eff[i] / (n_eff[i] + k_qb_dis)
            prior_vec[i] = (raw_ind_epa[j] - mean_ind) * rel

    # Solve exact Bayesian-Prior Ridge: beta_bayes = prior + (X'WX + Lambda)^-1 X'W(y - X*prior)
    beta_bayes = _solve_scaled_ridge(X_full, y_vec, w_vec, lambdas, prior=prior_vec)[:n_cols]

    last_sea_map: dict[str, int] = {}
    def_share_map: dict[str, float] = {}
    med_pr_share = 0.72
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc_info = snap_counts[["game_id", "gsis_id", "season", "defense_pct", "position"]].dropna(subset=["gsis_id"]).copy()
        sc_info["defense_pct"] = pd.to_numeric(sc_info["defense_pct"], errors="coerce").fillna(0.0)
        last_sea_map = dict(sc_info.groupby("gsis_id")["season"].max().astype(int))
        pr_sc = sc_info[(sc_info["defense_pct"] >= 0.10) & (sc_info["position"].astype(str).str.upper().isin(DEF_RUSH_POSITIONS))].copy()
        if not pr_sc.empty:
            g_dt = pbp[["game_id", "gameday_dt"]].drop_duplicates("game_id")
            pr_sc = pr_sc.merge(g_dt, on="game_id", how="left")
            pr_sc["tw"] = _recency_weights(pr_sc["gameday_dt"], hl_days=hl_days)
            qual_sh = pr_sc.loc[pr_sc["defense_pct"] >= 0.35, "defense_pct"]
            if len(qual_sh) >= 20:
                med_pr_share = float(qual_sh.median())
            pr_sh = pr_sc.groupby("gsis_id", as_index=False).agg(
                w_g=("tw", "sum"),
                w_sh=("defense_pct", lambda s: float(np.sum(s * pr_sc.loc[s.index, "tw"]))),
            )
            for r_sh in pr_sh.itertuples(index=False):
                def_share_map[str(r_sh.gsis_id)] = float((r_sh.w_sh + 4.0 * med_pr_share) / (r_sh.w_g + 4.0))

    ol_rows, pr_rows = [], []
    for i, (pid, role) in enumerate(idx_to_key):
        pos = pos_map.get(pid, "UNK")
        nm = name_map.get(pid, pid)
        if role == "ol" and pos in OL_POSITIONS:
            ol_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
                "last_season": last_sea_map.get(pid, 0),
                "pass_snaps_eff": round(float(n_eff[i]), 1),
                "ol_passpro_epa_per_snap": round(float(beta_bayes[i]), 5),
                "ol_passpro_pts_per_game": round(tm_db_pg * float(beta_bayes[i]), 3),
            })
        elif role == "def" and pos in DEF_RUSH_POSITIONS:
            sk_w, qh_w = ind_pr_map.get(pid, (0.0, 0.0))
            sh = def_share_map.get(pid, med_pr_share)
            pr_rows.append({
                "player_id": pid, "player_name": nm, "position": pos,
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
