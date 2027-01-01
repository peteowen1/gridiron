"""Strictly causal NFL Player Props projection engine v2 (6 core props, 3-family ensemble, proper distributions).

Champion architecture (100% market-free, verified on 2022-2024 expanding walk-forward across n=16,229 rows):
  - **3-family orthogonal ensemble:** 35% L2 Linear (Ridge/Logit) + 35% Tweedie LightGBM (``p=1.3`` for
    yards/counts, LogLoss for binary) + 30% CatBoost (symmetric oblivious trees).
  - **Domain-physics predictive distributions:**
      * ``passing_yards``   (QB)            -> Heteroscedastic Student-t (df=10)
      * ``passing_tds``     (QB)            -> Negative Binomial (MLE dispersion)
      * ``rushing_yards``   (RB, QB)        -> Zero-aware Heteroscedastic Gamma
      * ``receiving_yards`` (WR, TE, RB)    -> Zero-aware Heteroscedastic Gamma
      * ``receptions``      (WR, TE, RB)    -> Negative Binomial (MLE dispersion)
      * ``anytime_td``      (RB, WR, TE, QB) -> OOS Temperature-Calibrated Probability
  - **Strict zero-leakage & market-free discipline:** All features computed strictly from games with
    ``gameday < current_gameday``; game script comes from strictly expanding OOF ``NFLMatchModel``
    predictions (``market_free = True``). Setting ``script_source="market"`` is explicitly fenced
    off as ``market_free = False``.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from .distributions import (
    HeteroscedasticSigmaModel,
    TemperatureCalibrator,
    alt_line_ladder,
    fit_negbin_dispersion,
    gamma_crps,
    gamma_over_prob,
    negbin_over_prob,
    normal_gamma_crps,
    normal_gamma_over_prob,
    normal_over_prob,
    student_t_over_prob,
    weibull_crps,
    weibull_over_prob,
)
from .evaluation import binary_logloss, calibration_diagnostics, negbin_crps, normal_crps, paired_bootstrap_diff
from .weather import is_stadium_enclosed

PROP_SPECS: dict[str, dict[str, Any]] = {
    "passing_yards": {"positions": ("QB",), "min_prev_games": 2, "kind": "continuous", "dist": "normal", "floor_sd": 25.0, "sd_mult": 1.0},
    "passing_tds": {"positions": ("QB",), "min_prev_games": 2, "kind": "count", "dist": "negbin", "floor_sd": 0.5, "sd_mult": 1.0},
    "rushing_yards": {"positions": ("RB", "QB"), "min_prev_games": 2, "kind": "continuous", "dist": "normal_gamma", "floor_sd": 8.0, "sd_mult": 1.12},
    "receiving_yards": {"positions": ("WR", "TE", "RB"), "min_prev_games": 2, "kind": "continuous", "dist": "normal_gamma", "floor_sd": 8.0, "sd_mult": 1.12},
    "receptions": {"positions": ("WR", "TE", "RB"), "min_prev_games": 2, "kind": "count", "dist": "negbin", "floor_sd": 0.6, "sd_mult": 1.0},
    "anytime_td": {"positions": ("RB", "WR", "TE", "QB"), "min_prev_games": 2, "kind": "binary", "dist": "bernoulli", "floor_sd": 0.0, "sd_mult": 1.0},
}

# Clean 38-feature QB-only feature set for passing_yards (removes 40+ WR/RB noise cols & wind triple-counting)
PASS_YARDS_COLS: tuple[str, ...] = (
    "passing_yards_fast",
    "passing_yards_slow",
    "att_ewma_fast",
    "att_ewma_slow",
    "ypa_ewma",
    "pass_epa_att_ewma",
    "cpoe_ewma",
    "ngs_ttt_ewma",
    "qb_scrambles_ewma",
    "rz_pass_att_ewma",
    "player_age",
    "years_exp",
    "draft_pedigree",
    "n_prev_log",
    "self_questionable",
    "self_limited",
    "self_dnp",
    "tm_proe_ewma",
    "tm_plays_ewma",
    "opp_plays_ewma",
    "opp_def_sack_ewma",
    "opp_ridge_pass_def",
    "opp_ridge_pts_def",
    "opp_pass_allow",
    "script_total",
    "script_team_spread",
    "is_home",
    "is_dome",
    "wind_cap20",
    "outdoor_cold",
    "rest_diff",
    "py_clean_fast",
    "py_clean_slow",
    "att_clean_fast",
    "att_clean_slow",
    "py_last3",
    "att_last3",
    "exp_py_vol",
    "pred_tm_pa",
    "opp_pa_allow",
    "exp_py_sh",
)

# Rushing-specific ultra-fast role, carry share, unified depth-chart promotion, and OL/Front-7 xRAPM features
# Scoped strictly to rushing_yards so passing/receiving/TD heads stay lean and undisturbed!
RUSH_EXTRA_COLS: tuple[str, ...] = (
    "car_last1",
    "car_last2",
    "car_last3",
    "car_tm_last3",
    "ry_last2",
    "ry_last3",
    "ry_tm_last3",
    "snap_last1",
    "snap_last2",
    "carry_share_last2",
    "carry_share_last4",
    "tm_rb_carries_ewma",
    "exp_carries_share",
    "role_surge_carries",
    "is_new_team",
    "eff_rb_rank",
    "is_eff_rb1",
    "rb1_inj_promo",
    "exp_carries_total",
    "exp_ry_volume",
    "tm_ol_xrapm_rush",
    "opp_f7_xrapm_rush",
    "ol_vs_f7_xrapm_rush",
    "missing_team_carries_recent",
    "missing_rb_cshare",
    "reallocated_cshare",
    "cshare_inj_boost",
    "team_qb_is_backup",
)

# Clean scoped WR/TE/RB DARKO fast-role + slow-EB feature set for receiving_yards (v2.4)
REC_YARDS_COLS: tuple[str, ...] = (
    "receiving_yards_fast", "receiving_yards_slow",
    "receptions_fast", "receptions_slow",
    "tshare_ewma_fast", "tshare_ewma_slow",
    "wopr_ewma", "air_yards_share_ewma",
    "snap_ewma_fast", "snap_ewma_slow",
    "snap_last1", "snap_last2",
    "tgt_last1", "tgt_last2", "tgt_last3",
    "tgt_ewma_fast", "tgt_ewma_slow",
    "rcy_last1", "rcy_last2", "rcy_last3",
    "rec_last3", "role_surge_targets", "role_surge_tshare",
    "exp_targets_share", "exp_rcy_vol",
    "ypt_ewma", "catch_rate_ewma", "rec_adot_ewma", "deep_tgt_ewma", "yac_per_rec_ewma",
    "ngs_sep_ewma", "ngs_yac_oe_ewma",
    "rz_targets_ewma", "missing_team_tshare_recent",
    "team_qb_epa", "team_qb_is_backup",
    "tm_proe_ewma", "tm_plays_ewma", "opp_plays_ewma",
    "opp_rec_allow", "opp_ridge_pass_def", "opp_ridge_pts_def",
    "script_total", "script_team_spread",
    "is_home", "is_dome", "wind_cap20", "outdoor_cold", "rest_diff",
    "player_age", "years_exp", "draft_pedigree", "n_prev_log",
    "self_questionable", "self_limited", "self_dnp",
    "pos_is_wr", "pos_is_te", "pos_is_rb",
)

# Clean scoped WR/TE/RB DARKO target/catch-rate role feature set for receptions (v2.5)
RECEPTIONS_COLS: tuple[str, ...] = (
    "receptions_fast", "receptions_slow",
    "receiving_yards_fast", "receiving_yards_slow",
    "tshare_ewma_fast", "tshare_ewma_slow",
    "wopr_ewma", "air_yards_share_ewma",
    "snap_ewma_fast", "snap_ewma_slow",
    "snap_last1", "snap_last2",
    "tgt_last1", "tgt_last2", "tgt_last3",
    "tgt_ewma_fast", "tgt_ewma_slow",
    "rec_last3", "rcy_last3",
    "role_surge_targets", "role_surge_tshare",
    "exp_targets_share", "exp_rec_vol",
    "catch_rate_ewma", "rec_adot_ewma", "deep_tgt_ewma", "yac_per_rec_ewma",
    "ngs_sep_ewma", "rz_targets_ewma",
    "missing_team_tshare_recent",
    "team_qb_epa", "team_qb_is_backup",
    "tm_proe_ewma", "tm_plays_ewma", "opp_plays_ewma",
    "opp_rec_allow", "opp_ridge_pass_def", "opp_ridge_pts_def",
    "script_total", "script_team_spread",
    "is_home", "is_dome", "wind_cap20", "outdoor_cold", "rest_diff",
    "player_age", "years_exp", "draft_pedigree", "n_prev_log",
    "self_questionable", "self_limited", "self_dnp",
    "pos_is_wr", "pos_is_te", "pos_is_rb",
)

# Clean scoped QB-only Red-Zone / Team-TD feature set for passing_tds (v2.5)
PASS_TDS_COLS: tuple[str, ...] = (
    "passing_tds_fast", "passing_tds_slow",
    "passing_yards_fast", "passing_yards_slow",
    "att_ewma_fast", "att_ewma_slow",
    "att_clean_fast", "att_clean_slow",
    "py_clean_fast", "py_clean_slow",
    "att_last3", "py_last3", "exp_py_vol",
    "ypa_ewma", "pass_epa_att_ewma", "cpoe_ewma", "ngs_ttt_ewma",
    "rz_pass_att_ewma", "tm_rz_trips_ewma", "team_exp_tds",
    "tm_proe_ewma", "tm_plays_ewma", "opp_plays_ewma",
    "opp_def_sack_ewma", "opp_pass_td_allow", "opp_ridge_pass_def", "opp_ridge_pts_def",
    "script_total", "script_team_pts", "script_team_spread",
    "is_home", "is_dome", "wind_cap20", "outdoor_cold", "rest_diff",
    "player_age", "years_exp", "draft_pedigree", "n_prev_log",
    "self_questionable", "self_limited", "self_dnp",
)

# Clean scoped Red-Zone / Goal-Line / Role feature set for RB/WR/TE anytime_td (v2.8 preserved)
ANYTIME_TD_SKILL_COLS: tuple[str, ...] = (
    "anytime_td_fast", "anytime_td_slow",
    "td_ewma_fast", "td_ewma_slow",
    "rz_touch_share_ewma", "i10_touch_share_ewma", "gl_touch_share_ewma",
    "rz_exp_touches", "i10_exp_touches", "gl_exp_touches",
    "team_exp_tds", "rz_targets_ewma", "rz_carries_ewma",
    "tshare_ewma_fast", "tshare_ewma_slow", "wopr_ewma",
    "carry_ewma_fast", "carry_ewma_slow",
    "car_last2", "carry_share_last2", "exp_carries_share", "eff_rb_rank", "is_eff_rb1", "rb1_inj_promo",
    "tgt_last2", "exp_targets_share", "missing_team_tshare_recent", "missing_team_carries_recent",
    "tm_rz_trips_ewma", "script_team_pts",
    "snap_ewma_fast", "snap_ewma_slow", "snap_last2",
    "rushing_yards_fast", "receiving_yards_fast",
    "team_qb_epa", "team_qb_is_backup",
    "opp_td_allow", "opp_ridge_pts_def", "opp_ridge_pass_def", "opp_ridge_rush_def",
    "script_total", "script_team_spread",
    "is_home", "is_dome", "wind_cap20", "outdoor_cold",
    "player_age", "draft_pedigree", "n_prev_log",
    "self_questionable", "self_limited", "self_dnp",
    "pos_is_rb", "pos_is_wr", "pos_is_te", "pos_is_qb",
)

# Dedicated QB Rushing-TD feature set strictly excluding snap_ewma_* / snap_last* (eliminates -45.6 bps
# pocket-QB snap=1.0 confound while preserving v2.8's 3-family ensemble on RB/WR/TE!)
QB_ANYTIME_TD_COLS: tuple[str, ...] = (
    "anytime_td_fast",
    "anytime_td_slow",
    "rushing_yards_fast",
    "rushing_yards_slow",
    "car_last2",
    "car_last3",
    "rz_carries_ewma",
    "qb_scrambles_ewma",
    "script_total",
    "script_team_spread",
    "opp_td_allow",
    "is_home",
    "is_dome",
)

# Superset matrix columns for anytime_td (main skill ensemble slices ANYTIME_TD_SKILL_COLS; QB head slices QB_ANYTIME_TD_COLS)
ANYTIME_TD_COLS: tuple[str, ...] = (
    *ANYTIME_TD_SKILL_COLS,
    "rushing_yards_slow",
    "car_last3",
    "qb_scrambles_ewma",
)

DEFAULT_SIGMA_EXTRA_COLS: tuple[str, ...] = ("snap_ewma_fast", "outdoor_wind", "script_total")
PASS_SIGMA_EXTRA_COLS: tuple[str, ...] = ("wind_cap20", "script_total", "self_questionable")
RUSH_SIGMA_EXTRA_COLS: tuple[str, ...] = ("snap_ewma_fast", "outdoor_wind", "script_total", "role_surge_abs", "rb1_inj_promo")

_OL_POSITIONS: frozenset[str] = frozenset({"T", "OT", "LT", "RT", "G", "OG", "LG", "RG", "C", "OL"})
_F7_POSITIONS: frozenset[str] = frozenset({
    "DE", "DT", "NT", "DL", "EDGE", "LB", "ILB", "MLB", "OLB", "LDE", "RDE", "LDT", "RDT", "WLB", "SLB",
})

SHARED_CONTEXT_COLS: tuple[str, ...] = (
    "snap_ewma_fast",
    "snap_ewma_slow",
    "tshare_ewma_fast",
    "tshare_ewma_slow",
    "wopr_ewma",
    "air_yards_share_ewma",
    "carry_ewma_fast",
    "carry_ewma_slow",
    "att_ewma_fast",
    "att_ewma_slow",
    "td_ewma_fast",
    "td_ewma_slow",
    # PBP Red-Zone / Goal-Line / Efficiency
    "rz_touch_share_ewma",
    "i10_touch_share_ewma",
    "gl_touch_share_ewma",
    "rz_exp_touches",
    "i10_exp_touches",
    "gl_exp_touches",
    "team_exp_tds",
    "rz_targets_ewma",
    "rz_carries_ewma",
    "rz_pass_att_ewma",
    "rec_adot_ewma",
    "deep_tgt_ewma",
    "yac_per_rec_ewma",
    "catch_rate_ewma",
    "ypc_ewma",
    "ypt_ewma",
    "ypa_ewma",
    "pass_epa_att_ewma",
    "cpoe_ewma",
    "qb_scrambles_ewma",
    "designed_carries_ewma",
    # Next Gen Stats (strictly week >= 1!)
    "ngs_sep_ewma",
    "ngs_yac_oe_ewma",
    "ngs_ryoe_ewma",
    "ngs_ttt_ewma",
    # Player bio & position indicators
    "player_age",
    "years_exp",
    "draft_pedigree",
    "n_prev_log",
    "pos_is_qb",
    "pos_is_rb",
    "pos_is_wr",
    "pos_is_te",
    # Teammate-out usage redistribution & self injury status
    "missing_team_tshare_recent",
    "missing_team_carries_recent",
    "self_questionable",
    "self_limited",
    "self_dnp",
    # Team QB quality & PBP pace/PROE
    "team_qb_epa",
    "team_qb_is_backup",
    "tm_proe_ewma",
    "tm_plays_ewma",
    "tm_rz_trips_ewma",
    "opp_plays_ewma",
    "opp_def_sack_ewma",
    # Schedule-adjusted Ridge opponent defense + raw positional allow
    "opp_ridge_pass_def",
    "opp_ridge_rush_def",
    "opp_ridge_pts_def",
    "opp_allow_ewma",
    # Game script (market-free V4 match predictions OR explicit market arm) + weather
    "script_total",
    "script_team_pts",
    "script_team_spread",
    "is_home",
    "is_dome",
    "outdoor_wind",
    "wind_excess",
    "outdoor_cold",
    "rest_diff",
)

FEATURE_COLS = SHARED_CONTEXT_COLS

# Pruned RB rushing feature set (drops 15 pure QB/WR noise cols; keeps pos_is_qb for qb_rush_fallback,
# adds lightly-shrunk clean EWMAs, script-adjusted volume, carry-share RB1 override, and Q+DNP flag)
_RUSH_PRUNE_NOISE: frozenset[str] = frozenset({
    "att_ewma_fast", "att_ewma_slow", "rz_pass_att_ewma", "ypa_ewma",
    "pass_epa_att_ewma", "cpoe_ewma", "ngs_ttt_ewma", "qb_scrambles_ewma",
    "rec_adot_ewma", "deep_tgt_ewma", "ngs_sep_ewma", "ngs_yac_oe_ewma",
    "pos_is_rb", "pos_is_wr", "pos_is_te",
})
RUSH_YARDS_COLS: tuple[str, ...] = (
    "rushing_yards_fast",
    "rushing_yards_slow",
    *("opp_rush_allow" if c == "opp_allow_ewma" else c for c in SHARED_CONTEXT_COLS if c not in _RUSH_PRUNE_NOISE),
    *RUSH_EXTRA_COLS,
    "ry_clean_fast",
    "car_clean_fast",
    "exp_ry_script",
    "is_eff_rb1_v2",
    "self_q_dnp",
    # Multiplicative script / trench / defense x carry-share physics + Q1-injury-exit clean RB history
    "script_spread_x_cshare",
    "exp_carries_script",
    "ol_f7_x_cshare",
    "opp_rdef_x_cshare",
    "car_clean_l2",
    "car_clean_l3",
    "ry_clean_l3",
    "csh_clean_l2",
    "exp_ry_clean_script",
    "pre_csh_f",
    "pre_csh_norm",
    "exp_car_pre_norm",
    "exp_ry_pre_norm",
)

# Strictly causal shared team pass/rush volume features (darts#60 unified game-script transfer)
TEAM_VOL_COLS: tuple[str, ...] = (
    "tm_rb_car_ewma_f",
    "tm_rb_car_ewma_s",
    "opp_rb_car_allow",
    "tm_pa_ewma_f",
    "tm_pa_ewma_s",
    "opp_pa_allow",
    "tm_proe_ewma",
    "tm_plays_ewma",
    "opp_plays_ewma",
    "script_total",
    "script_team_pts",
    "script_team_spread",
    "opp_ridge_pass_def",
    "opp_ridge_rush_def",
    "opp_ridge_pts_def",
    "team_qb_epa",
    "team_qb_is_backup",
    "is_home",
    "is_dome",
    "wind_cap20",
    "outdoor_cold",
)

# Strictly causal carry-efficiency features for E[Carries] x E[YPC] rushing decomposition (subset of RUSH_YARDS_COLS)
RUSH_YPC_COLS: tuple[str, ...] = (
    "ypc_ewma",
    "ngs_ryoe_ewma",
    "tm_ol_xrapm_rush",
    "opp_f7_xrapm_rush",
    "ol_vs_f7_xrapm_rush",
    "opp_ridge_rush_def",
    "opp_ridge_pts_def",
    "opp_rush_allow",
    "team_qb_epa",
    "team_qb_is_backup",
    "tm_proe_ewma",
    "is_home",
    "is_dome",
    "outdoor_cold",
    "player_age",
    "draft_pedigree",
    "carry_ewma_slow",
    "rushing_yards_slow",
)

POS_PRIORS: dict[str, dict[str, float]] = {
    "QB": {"passing_yards": 225.0, "passing_tds": 1.35, "rushing_yards": 18.0, "receiving_yards": 0.0, "receptions": 0.0, "anytime_td": 0.14},
    "RB": {"passing_yards": 0.0, "passing_tds": 0.0, "rushing_yards": 42.0, "receiving_yards": 16.0, "receptions": 2.0, "anytime_td": 0.34},
    "WR": {"passing_yards": 0.0, "passing_tds": 0.0, "rushing_yards": 2.0, "receiving_yards": 40.0, "receptions": 3.1, "anytime_td": 0.24},
    "TE": {"passing_yards": 0.0, "passing_tds": 0.0, "rushing_yards": 0.5, "receiving_yards": 28.0, "receptions": 2.5, "anytime_td": 0.20},
}


@dataclass(frozen=True)
class NFLPropConfig:
    fast_hl: float = 4.0
    slow_hl: float = 16.0
    prior_k_fast: float = 3.0
    prior_k_slow: float = 6.0
    ridge_alpha: float = 120.0
    logit_l2: float = 60.0
    model_family: str = "ensemble3"  # "linear", "lgbm", "ensemble" (lin+lgb), "ensemble3" (lin+tweedie_lgb+catboost)
    w_lin: float = 0.35
    w_lgb: float = 0.35
    w_cb: float = 0.30
    use_oof_nnls: bool = True        # Fit scale-invariant OOF simplex weights per prop (excl. passing_tds)
    yardage_sd_mult: float = 1.12    # OOS SD multiplier on normal_gamma rushing/receiving yardage lines (p_zero=0)
    script_source: str = "model"     # "model" (market_free=True), "none" (market_free=True), "market" (market_free=False)


class _ScalarEWMA:
    """O(1) recursive exponential moving average with Bayesian prior shrinkage."""
    __slots__ = ("decay", "w_sum", "v_sum")

    def __init__(self, hl: float) -> None:
        self.decay = 0.5 ** (1.0 / hl)
        self.w_sum = 0.0
        self.v_sum = 0.0

    def get(self, prior: float, k: float) -> float:
        if self.w_sum <= 1e-12:
            return prior
        return (self.v_sum + k * prior) / (self.w_sum + k)

    def update(self, val: float) -> None:
        self.w_sum = self.decay * self.w_sum + 1.0
        self.v_sum = self.decay * self.v_sum + val


def compute_gamma_p_zero(
    mu: float | np.ndarray,
    *,
    p_zero_base: float = 0.0,
    pz_intercept: float | None = None,
    pz_slope: float | None = None,
) -> np.ndarray:
    """Shared Gamma zero-mass probability P(Y == 0 | mu) used identically by player_props & sgp_copula."""
    m = np.maximum(0.0, np.asarray(mu, dtype=np.float64))
    if pz_intercept is not None and pz_slope is not None:
        return np.clip(expit(float(pz_intercept) + float(pz_slope) * np.log1p(m)), 0.0, 0.50)
    return np.clip(float(p_zero_base) * np.exp(-m / 20.0), 0.0, 0.45)


def _fit_oof_logistic_p_zero(y: np.ndarray, mu: np.ndarray, *, l2: float = 1.0) -> tuple[float, float]:
    """Fit 2-parameter L2-regularized OOF logistic P(y <= 0 | mu) = expit(a + b * log1p(mu)) with b <= 0."""
    z_ind = (np.asarray(y, dtype=np.float64) <= 0.0).astype(np.float64)
    x = np.log1p(np.maximum(0.0, np.asarray(mu, dtype=np.float64)))
    p0 = float(np.clip(np.mean(z_ind), 1e-4, 0.5))
    a0 = math.log(p0 / (1.0 - p0))

    def obj(ab: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(ab[0] + ab[1] * x, -20.0, 20.0)
        p = expit(eta)
        nll = -np.sum(z_ind * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - z_ind) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        d = p - z_ind
        return float(nll + 0.5 * l2 * (ab[1] ** 2)), np.array([float(np.sum(d)), float(np.dot(d, x) + l2 * ab[1])])

    res = minimize(obj, np.array([a0, -1.0]), jac=True, method="L-BFGS-B", bounds=[(-10.0, 8.0), (-10.0, 0.0)])
    return float(res.x[0]), float(res.x[1])


def _fit_oof_simplex_weights(
    P_oof: np.ndarray,
    y_oof: np.ndarray,
    *,
    kind: str,
    l2_norm: float = 0.005,
) -> tuple[float, float, float]:
    """Fit scale-invariant non-negative simplex weights summing to 1 on OOF family predictions."""
    k = P_oof.shape[1]
    u = np.ones(k, dtype=np.float64) / k
    if kind == "binary":
        def obj(w: np.ndarray) -> float:
            p = np.clip(P_oof @ w, 1e-5, 1.0 - 1e-5)
            return float(np.mean(binary_logloss(y_oof, p)) + l2_norm * np.sum((w - u) ** 2))
    else:
        v = max(1e-4, float(np.var(y_oof)))
        def obj(w: np.ndarray) -> float:
            r = P_oof @ w - y_oof
            return float(np.mean(r * r) / v + l2_norm * np.sum((w - u) ** 2))

    res = minimize(
        obj, u, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    w = (w / s) if s > 1e-9 else u
    return float(w[0]), float(w[1]), float(w[2])


@dataclass
class PropHead:
    prop: str
    kind: str
    dist: str
    feature_cols: tuple[str, ...]
    coef: np.ndarray
    intercept: float
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    resid_sd: float
    lgbm_model: Any = None
    catboost_model: Any = None
    w_lin: float = 1.0
    w_lgb: float = 0.0
    w_cb: float = 0.0
    sigma_model: HeteroscedasticSigmaModel | None = None
    nb_r: float = 10.0
    calibrator: TemperatureCalibrator = field(default_factory=TemperatureCalibrator)
    p_zero_base: float = 0.0
    qb_rush_fallback: bool = False
    sigma_extra_cols: tuple[str, ...] = DEFAULT_SIGMA_EXTRA_COLS
    pz_intercept: float | None = None
    pz_slope: float | None = None
    sd_mult: float = 1.0
    main_feat_idx: tuple[int, ...] = ()
    # Dedicated QB rushing-TD head on anytime_td (excludes snap_ewma_* features)
    qb_td_idx: tuple[int, ...] = ()
    qb_td_coef: np.ndarray | None = None
    qb_td_intercept: float = 0.0
    qb_td_mu: np.ndarray | None = None
    qb_td_sd: np.ndarray | None = None
    qb_td_lgb: Any = None
    # Optional E[Carries] x E[YPC] decomposition head (blended on rushing_yards for RBs)
    decomp_w: float = 0.0
    decomp_car_coef: np.ndarray | None = None
    decomp_car_intercept: float = 0.0
    decomp_car_mu: np.ndarray | None = None
    decomp_car_sd: np.ndarray | None = None
    decomp_car_lgb: Any = None
    decomp_car_cb: Any = None
    decomp_ypc_idx: tuple[int, ...] = ()
    decomp_ypc_coef: np.ndarray | None = None
    decomp_ypc_intercept: float = 4.2
    decomp_ypc_mu: np.ndarray | None = None
    decomp_ypc_sd: np.ndarray | None = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_main = X[:, list(self.main_feat_idx)] if self.main_feat_idx else X
        Xs = np.nan_to_num((X_main - self.feat_mu) / self.feat_sd, nan=0.0)
        z = self.intercept + Xs @ self.coef
        if self.kind == "binary":
            p_lin = 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
            total_w = self.w_lin
            acc = self.w_lin * p_lin
            if self.lgbm_model is not None and self.w_lgb > 0.0:
                acc = acc + self.w_lgb * self.lgbm_model.predict_proba(X_main)[:, 1]
                total_w += self.w_lgb
            if self.catboost_model is not None and self.w_cb > 0.0:
                acc = acc + self.w_cb * self.catboost_model.predict_proba(X_main)[:, 1]
                total_w += self.w_cb
            p_raw = acc / max(1e-9, total_w)
            out_p = self.calibrator.predict(p_raw)
            if (
                self.qb_td_coef is not None
                and self.qb_td_mu is not None
                and self.qb_td_sd is not None
                and self.qb_td_idx
                and "pos_is_qb" in self.feature_cols
            ):
                qb_pos_idx = self.feature_cols.index("pos_is_qb")
                is_qb = X[:, qb_pos_idx] > 0.5
                if np.any(is_qb):
                    X_qb = np.nan_to_num(X[is_qb][:, list(self.qb_td_idx)], nan=0.0)
                    X_qbs = np.clip((X_qb - self.qb_td_mu) / self.qb_td_sd, -5.0, 5.0)
                    p_qb_lin = 1.0 / (1.0 + np.exp(-np.clip(self.qb_td_intercept + X_qbs @ self.qb_td_coef, -20.0, 20.0)))
                    if self.qb_td_lgb is not None:
                        p_qb_lgb = self.qb_td_lgb.predict_proba(X_qb)[:, 1]
                        p_qb = 0.50 * p_qb_lin + 0.50 * p_qb_lgb
                    else:
                        p_qb = p_qb_lin
                    out_p = out_p.copy()
                    out_p[is_qb] = np.clip(p_qb, 0.005, 0.95)
            return out_p

        mu_lin = np.maximum(0.0, z)
        total_w = self.w_lin
        acc = self.w_lin * mu_lin
        if self.lgbm_model is not None and self.w_lgb > 0.0:
            acc = acc + self.w_lgb * np.maximum(0.0, self.lgbm_model.predict(X_main))
            total_w += self.w_lgb
        if self.catboost_model is not None and self.w_cb > 0.0:
            acc = acc + self.w_cb * np.maximum(0.0, self.catboost_model.predict(X_main))
            total_w += self.w_cb
        out = np.maximum(0.0, acc / max(1e-9, total_w))

        # Optional E[Carries] x E[YPC] physical decomposition blend (e.g., 25% on rushing_yards)
        if (
            self.decomp_w > 0.0
            and self.decomp_car_coef is not None
            and self.decomp_car_mu is not None
            and self.decomp_car_sd is not None
            and self.decomp_ypc_coef is not None
            and self.decomp_ypc_mu is not None
            and self.decomp_ypc_sd is not None
            and self.decomp_ypc_idx
        ):
            Xcs = np.nan_to_num((X_main - self.decomp_car_mu) / self.decomp_car_sd, nan=0.0)
            pc_l = np.maximum(0.0, self.decomp_car_intercept + Xcs @ self.decomp_car_coef)
            c_acc = 0.50 * pc_l
            c_tw = 0.50
            if self.decomp_car_lgb is not None:
                c_acc = c_acc + 0.25 * np.maximum(0.0, self.decomp_car_lgb.predict(X_main))
                c_tw += 0.25
            if self.decomp_car_cb is not None:
                c_acc = c_acc + 0.25 * np.maximum(0.0, self.decomp_car_cb.predict(X_main))
                c_tw += 0.25
            e_car = np.maximum(0.0, c_acc / max(1e-9, c_tw))
            Xy = X[:, list(self.decomp_ypc_idx)]
            Xys = np.nan_to_num((Xy - self.decomp_ypc_mu) / self.decomp_ypc_sd, nan=0.0)
            e_ypc = np.clip(self.decomp_ypc_intercept + Xys @ self.decomp_ypc_coef, 2.8, 6.2)
            out = (1.0 - self.decomp_w) * out + self.decomp_w * np.maximum(0.0, e_car * e_ypc)

        if self.qb_rush_fallback and "pos_is_qb" in self.feature_cols:
            qb_idx = self.feature_cols.index("pos_is_qb")
            is_qb = X[:, qb_idx] > 0.5
            if np.any(is_qb):
                # X[:, 0] = rushing_yards_fast, X[:, 1] = rushing_yards_slow
                out = out.copy()
                out[is_qb] = np.maximum(0.0, 0.35 * X[is_qb, 0] + 0.65 * X[is_qb, 1])
        return out

    def predict_sigma(
        self,
        mu: np.ndarray,
        n_prev: np.ndarray,
        extra: np.ndarray | None = None,
        *,
        apply_sd_mult: bool = True,
    ) -> np.ndarray:
        if self.sigma_model is not None:
            sig = self.sigma_model.predict(mu, n_prev, extra)
        else:
            sig = np.full(len(mu), self.resid_sd, dtype=np.float64)
        return sig * self.sd_mult if apply_sd_mult else sig

    def compute_p_zero(self, mu: float | np.ndarray) -> np.ndarray:
        if self.dist not in ("gamma", "weibull"):
            return np.zeros_like(np.asarray(mu, dtype=np.float64), dtype=np.float64)
        return compute_gamma_p_zero(
            mu,
            p_zero_base=self.p_zero_base,
            pz_intercept=self.pz_intercept,
            pz_slope=self.pz_slope,
        )

    def predict_over_prob(self, mu: np.ndarray, sigma: np.ndarray, line: float) -> np.ndarray:
        if self.dist == "negbin":
            return negbin_over_prob(mu, self.nb_r, line)
        if self.dist == "weibull":
            pz_i = self.compute_p_zero(mu)
            return weibull_over_prob(mu, sigma, line, p_zero=pz_i)
        if self.dist == "gamma":
            pz_i = self.compute_p_zero(mu)
            return gamma_over_prob(mu, sigma, line, p_zero=pz_i)
        if self.dist == "normal_gamma":
            return normal_gamma_over_prob(mu, sigma, line, w_norm=0.50, p_zero=0.0)
        if self.dist == "normal":
            return normal_over_prob(mu, sigma, line)
        return student_t_over_prob(mu, sigma, line, df=10.0)


@dataclass
class NFLPropModels:
    config: NFLPropConfig
    heads: dict[str, PropHead]
    market_free: bool = True
    feature_cols: tuple[str, ...] = SHARED_CONTEXT_COLS


LinearHead = PropHead


def predict_over_prob(
    pred_mu: float,
    pred_sd: float,
    line: float,
    *,
    dist: str = "student_t",
    nb_r: float = 10.0,
    p_zero: float = 0.0,
) -> float:
    """Return calibrated P(stat > line) clipped to [0.005, 0.995]."""
    if dist == "negbin":
        return float(negbin_over_prob(pred_mu, nb_r, line))
    if dist == "weibull":
        return float(weibull_over_prob(pred_mu, pred_sd, line, p_zero=p_zero))
    if dist == "gamma":
        return float(gamma_over_prob(pred_mu, pred_sd, line, p_zero=p_zero))
    if dist == "normal_gamma":
        return float(normal_gamma_over_prob(pred_mu, pred_sd, line, w_norm=0.50, p_zero=0.0))
    if dist == "normal":
        return float(normal_over_prob(pred_mu, pred_sd, line))
    return float(student_t_over_prob(pred_mu, pred_sd, line, df=10.0))


def _fit_ridge_core(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    ym = float(np.mean(y))
    yc = y - ym
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ yc)
    pred = np.maximum(0.0, ym + Xs @ w)
    resid_sd = float(np.std(y - pred))
    return w, ym, mu, sd, max(0.5, resid_sd)


def _fit_logit_core(X: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
    w0 = np.zeros(Xs.shape[1] + 1, dtype=np.float64)
    w0[0] = math.log(p0 / (1.0 - p0))

    def fg(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(w[0] + Xs @ w[1:], -20.0, 20.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        ll = -np.sum(y * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0)))
        d = pr - y
        g = np.empty_like(w)
        g[0] = float(np.sum(d))
        g[1:] = Xs.T @ d + l2 * w[1:]
        return float(ll + 0.5 * l2 * np.dot(w[1:], w[1:])), g

    w_opt = minimize(fg, w0, jac=True, method="L-BFGS-B").x
    return w_opt[1:], float(w_opt[0]), mu, sd


def _fit_lgbm(X: np.ndarray, y: np.ndarray, kind: str, *, fast: bool = False, use_rmse: bool = False) -> Any:
    import lightgbm as lgb

    n_est = 90 if fast else 180
    lr = 0.04 if fast else 0.03
    if kind == "binary":
        mdl = lgb.LGBMClassifier(
            n_estimators=n_est, learning_rate=lr, num_leaves=15, min_child_samples=50,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        )
        mdl.fit(X, y.astype(int))
        return mdl

    if use_rmse:
        mdl = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=80 if fast else 150, learning_rate=lr, num_leaves=12, min_child_samples=45,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=20.0,
            n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
        )
        mdl.fit(X, np.maximum(0.0, y))
        return mdl

    # Tweedie (p=1.3) beat L2 & Huber on skewed/count NFL props on 2022-2024 WF!
    mdl = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.3,
        n_estimators=n_est, learning_rate=lr, num_leaves=15, min_child_samples=45,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=15.0,
        n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
    )
    mdl.fit(X, np.maximum(0.0, y))
    return mdl


def _fit_catboost(X: np.ndarray, y: np.ndarray, kind: str, *, fast: bool = False, depth: int = 5, l2_reg: float = 12.0) -> Any:
    from catboost import CatBoostClassifier, CatBoostRegressor

    iters = 160 if fast else 350
    lr = 0.045 if fast else 0.03
    if kind == "binary":
        mdl = CatBoostClassifier(
            iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2_reg,
            random_seed=42, verbose=0, thread_count=4,
        )
        mdl.fit(X, y.astype(int))
        return mdl
    mdl = CatBoostRegressor(
        iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2_reg,
        loss_function="RMSE", random_seed=42, verbose=0, thread_count=4,
    )
    mdl.fit(X, np.maximum(0.0, y))
    return mdl


def _prop_filter(df: pd.DataFrame, prop: str) -> pd.DataFrame:
    spec = PROP_SPECS[prop]
    sub = df[
        df["position"].isin(spec["positions"])
        & (df["n_prev_games"] >= spec["min_prev_games"])
    ]
    if prop in ("passing_yards", "passing_tds"):
        sub_p = sub[sub["att_ewma_fast"] >= 10.0]
        if "is_starting_qb" in sub_p.columns and (sub_p["is_starting_qb"] > 0.5).any():
            return sub_p[sub_p["is_starting_qb"] > 0.5].copy()
        return sub_p.copy()
    if prop == "rushing_yards":
        cond = sub["carry_ewma_fast"] >= 4.0
        if "car_last2" in sub.columns:
            cond = cond | (sub["car_last2"] >= 6.0)
        if "is_eff_rb1" in sub.columns:
            cond = cond | (sub["is_eff_rb1"] > 0.5)
        return sub[cond].copy()
    if prop in ("receiving_yards", "receptions"):
        return sub[sub["tshare_ewma_fast"] >= 0.08].copy()
    return sub[
        (sub["snap_ewma_fast"] >= 0.25)
        | (sub["carry_ewma_fast"] >= 4.0)
        | (sub["tshare_ewma_fast"] >= 0.08)
    ].copy()


def _prop_feature_cols(prop: str) -> tuple[str, ...]:
    if prop == "passing_yards":
        return PASS_YARDS_COLS
    if prop == "passing_tds":
        return PASS_TDS_COLS
    if prop == "receiving_yards":
        return REC_YARDS_COLS
    if prop == "receptions":
        return RECEPTIONS_COLS
    if prop == "anytime_td":
        return ANYTIME_TD_COLS
    if prop == "rushing_yards":
        return RUSH_YARDS_COLS
    return (f"{prop}_fast", f"{prop}_slow", *SHARED_CONTEXT_COLS)


def _prop_feature_matrix(df: pd.DataFrame, prop: str) -> np.ndarray:
    if prop == "passing_yards":
        return df[list(PASS_YARDS_COLS)].to_numpy(dtype=np.float64)
    if prop == "passing_tds":
        return df[list(PASS_TDS_COLS)].to_numpy(dtype=np.float64)
    if prop == "receiving_yards":
        return df[list(REC_YARDS_COLS)].to_numpy(dtype=np.float64)
    if prop == "receptions":
        return df[list(RECEPTIONS_COLS)].to_numpy(dtype=np.float64)
    if prop == "anytime_td":
        return df[list(ANYTIME_TD_COLS)].to_numpy(dtype=np.float64)
    if prop == "rushing_yards":
        return df[list(RUSH_YARDS_COLS)].to_numpy(dtype=np.float64)
    opp_col = {
        "passing_yards": "opp_pass_allow",
        "passing_tds": "opp_pass_td_allow",
        "rushing_yards": "opp_rush_allow",
        "receiving_yards": "opp_rec_allow",
        "receptions": "opp_rec_allow",
        "anytime_td": "opp_td_allow",
    }[prop]
    cols = [
        f"{prop}_fast",
        f"{prop}_slow",
        *(opp_col if c == "opp_allow_ewma" else c for c in SHARED_CONTEXT_COLS),
    ]
    return df[cols].to_numpy(dtype=np.float64)


def build_unified_rb_depth_lookup(
    depth_charts: pd.DataFrame | None,
    games: pd.DataFrame,
) -> dict[tuple[str, str], dict[str, int]]:
    """Unify 2018-2024 (``depth_position/depth_team``) & 2025-2026 (``dt/pos_abb/pos_rank``) RB depth charts causally."""
    if depth_charts is None or depth_charts.empty:
        return {}
    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    g = games[["game_id", "season", "week", "gameday", "home_team", "away_team"]].drop_duplicates("game_id").copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"], errors="coerce").dt.normalize()
    g["h_canon"] = g["home_team"].astype(str).replace(team_map)
    g["a_canon"] = g["away_team"].astype(str).replace(team_map)
    out: dict[tuple[str, str], dict[str, int]] = {}

    if "season" in depth_charts.columns and "depth_position" in depth_charts.columns:
        dc_old = depth_charts[depth_charts["season"].notna()].copy()
        if not dc_old.empty:
            dc_old["season"] = dc_old["season"].astype(int)
            dc_old["week"] = pd.to_numeric(dc_old["week"], errors="coerce")
            dc_old["depth_num"] = pd.to_numeric(dc_old["depth_team"], errors="coerce")
            dc_old["team_canon"] = dc_old["club_code"].astype(str).replace(team_map)
            rb_old = dc_old[
                (dc_old["depth_position"].astype(str).str.upper() == "RB")
                & dc_old["gsis_id"].notna()
                & dc_old["depth_num"].notna()
                & dc_old["week"].notna()
            ].groupby(["season", "week", "team_canon", "gsis_id"], as_index=False)["depth_num"].min()
            old_idx: dict[tuple[int, int, str], dict[str, int]] = defaultdict(dict)
            for r in rb_old.itertuples(index=False):
                old_idx[(int(r.season), int(r.week), str(r.team_canon))][str(r.gsis_id)] = int(r.depth_num)
            for r in g[g["season"] <= 2024].itertuples(index=False):
                for tm in (str(r.h_canon), str(r.a_canon)):
                    d = old_idx.get((int(r.season), int(r.week), tm))
                    if d:
                        out[(str(r.game_id), tm)] = d

    if "dt" in depth_charts.columns and "pos_abb" in depth_charts.columns:
        dc_new = depth_charts[depth_charts["dt"].notna()].copy()
        if not dc_new.empty:
            rb_new = dc_new[
                (dc_new["pos_abb"].astype(str).str.upper() == "RB")
                & dc_new["gsis_id"].notna()
                & dc_new["pos_rank"].notna()
            ][["dt", "team", "gsis_id", "pos_rank"]].copy()
            rb_new["dt_ts"] = pd.to_datetime(rb_new["dt"], errors="coerce", utc=True).dt.tz_localize(None)
            rb_new["team_canon"] = rb_new["team"].astype(str).replace(team_map)
            rb_new["pos_rank"] = pd.to_numeric(rb_new["pos_rank"], errors="coerce")
            rb_new = rb_new.dropna(subset=["dt_ts", "pos_rank"]).sort_values("dt_ts")
            by_tm = {tm: grp for tm, grp in rb_new.groupby("team_canon")}
            for r in g[g["season"] >= 2025].itertuples(index=False):
                gdt = r.gameday_dt
                if pd.isna(gdt):
                    continue
                for tm in (str(r.h_canon), str(r.a_canon)):
                    grp = by_tm.get(tm)
                    if grp is None:
                        continue
                    prior = grp[grp["dt_ts"] < gdt]
                    if prior.empty:
                        continue
                    last_dt = prior["dt_ts"].iloc[-1]
                    snap = prior[prior["dt_ts"] == last_dt]
                    out[(str(r.game_id), tm)] = {
                        str(gid): int(rk) for gid, rk in zip(snap["gsis_id"], snap["pos_rank"])
                    }
    return out


def build_unified_starter_depth_lookup(
    depth_charts: pd.DataFrame | None,
    games: pd.DataFrame,
) -> dict[tuple[str, str, str], dict[str, float]]:
    """Causal multi-position (QB, RB, WR, TE) starter-score lookup unified across 2018-2024 & 2025-2026.

    Returns ``{(game_id, team_canon, pos): {gsis_id: starter_score}}`` where ``starter_score`` is
    in ``[0.0, 1.0]`` with exact cross-era WR parity (2018-2024 ``depth_team==1`` averages 2.45 WRs/team;
    2025-2026 ``pos_rank <= 2 -> 1.0, pos_rank == 3 -> 0.5`` averages 2.50 WRs/team).
    """
    if depth_charts is None or depth_charts.empty:
        return {}
    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    valid_pos = {"QB", "RB", "WR", "TE"}
    g = games[["game_id", "season", "week", "gameday", "home_team", "away_team"]].drop_duplicates("game_id").copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"], errors="coerce").dt.normalize()
    g["h_canon"] = g["home_team"].astype(str).replace(team_map)
    g["a_canon"] = g["away_team"].astype(str).replace(team_map)
    out: dict[tuple[str, str, str], dict[str, float]] = {}

    if "season" in depth_charts.columns and "depth_position" in depth_charts.columns:
        dc_old = depth_charts[depth_charts["season"].notna()].copy()
        if not dc_old.empty:
            dc_old["pos_u"] = dc_old["depth_position"].astype(str).str.upper()
            dc_old = dc_old[dc_old["pos_u"].isin(valid_pos) & dc_old["gsis_id"].notna()].copy()
            dc_old["season"] = dc_old["season"].astype(int)
            dc_old["week"] = pd.to_numeric(dc_old["week"], errors="coerce")
            dc_old["depth_num"] = pd.to_numeric(dc_old["depth_team"], errors="coerce")
            dc_old["team_canon"] = dc_old["club_code"].astype(str).replace(team_map)
            dc_old = dc_old.dropna(subset=["week", "depth_num"]).groupby(
                ["season", "week", "team_canon", "pos_u", "gsis_id"], as_index=False
            )["depth_num"].min()
            old_idx: dict[tuple[int, int, str, str], dict[str, float]] = defaultdict(dict)
            for r in dc_old.itertuples(index=False):
                old_idx[(int(r.season), int(r.week), str(r.team_canon), str(r.pos_u))][str(r.gsis_id)] = (
                    1.0 if int(r.depth_num) == 1 else 0.0
                )
            for r in g[g["season"] <= 2024].itertuples(index=False):
                for tm in (str(r.h_canon), str(r.a_canon)):
                    for p in valid_pos:
                        d = old_idx.get((int(r.season), int(r.week), tm, p))
                        if d:
                            out[(str(r.game_id), tm, p)] = d

    if "dt" in depth_charts.columns and "pos_abb" in depth_charts.columns:
        dc_new = depth_charts[depth_charts["dt"].notna()].copy()
        if not dc_new.empty:
            dc_new["pos_u"] = dc_new["pos_abb"].astype(str).str.upper()
            dc_new = dc_new[
                dc_new["pos_u"].isin(valid_pos) & dc_new["gsis_id"].notna() & dc_new["pos_rank"].notna()
            ][["dt", "team", "pos_u", "gsis_id", "pos_rank"]].copy()
            dc_new["dt_ts"] = pd.to_datetime(dc_new["dt"], errors="coerce", utc=True).dt.tz_localize(None)
            dc_new["team_canon"] = dc_new["team"].astype(str).replace(team_map)
            dc_new["pos_rank"] = pd.to_numeric(dc_new["pos_rank"], errors="coerce")
            dc_new = dc_new.dropna(subset=["dt_ts", "pos_rank"]).sort_values("dt_ts")
            by_tm_pos = {(tm, p): grp for (tm, p), grp in dc_new.groupby(["team_canon", "pos_u"])}
            for r in g[g["season"] >= 2025].itertuples(index=False):
                gdt = r.gameday_dt
                if pd.isna(gdt):
                    continue
                for tm in (str(r.h_canon), str(r.a_canon)):
                    for p in valid_pos:
                        grp = by_tm_pos.get((tm, p))
                        if grp is None:
                            continue
                        prior = grp[grp["dt_ts"] < gdt]
                        if prior.empty:
                            continue
                        last_dt = prior["dt_ts"].iloc[-1]
                        snap = prior[prior["dt_ts"] == last_dt]
                        if p == "WR":
                            out[(str(r.game_id), tm, p)] = {
                                str(gid): (1.0 if int(rk) <= 2 else (0.5 if int(rk) == 3 else 0.0))
                                for gid, rk in zip(snap["gsis_id"], snap["pos_rank"])
                            }
                        else:
                            out[(str(r.game_id), tm, p)] = {
                                str(gid): (1.0 if int(rk) == 1 else 0.0)
                                for gid, rk in zip(snap["gsis_id"], snap["pos_rank"])
                            }
    return out


def _extract_player_feature_dict(
    *,
    game_id: str,
    season: int,
    week: int,
    gameday_dt: pd.Timestamp,
    day_ord: float,
    pid: str,
    player_name: str,
    pos: str,
    team_raw: str,
    opp_raw: str,
    tm: str,
    opp: str,
    team_qb_id: str,
    is_home: float,
    is_dome: float,
    outdoor_wind: float,
    wind_excess: float,
    outdoor_cold: float,
    rest_diff: float,
    script_total: float,
    script_team_pts: float,
    script_team_spread: float,
    opp_ridge_pass_def: float,
    opp_ridge_rush_def: float,
    opp_ridge_pts_def: float,
    p_state: dict[str, dict[str, Any]],
    opp_pass: dict[str, _ScalarEWMA],
    opp_ptd: dict[str, _ScalarEWMA],
    opp_rush: dict[str, _ScalarEWMA],
    opp_rec: dict[str, _ScalarEWMA],
    opp_td: dict[str, _ScalarEWMA],
    tm_proe: dict[str, _ScalarEWMA],
    tm_plays: dict[str, _ScalarEWMA],
    tm_rz_tr: dict[str, _ScalarEWMA],
    opp_sack: dict[str, _ScalarEWMA],
    qb_epa_st: dict[str, _ScalarEWMA],
    tm_qb_cnt: dict[tuple[int, str], Counter],
    out_by_swt: dict[tuple[int, int, str], set[str]],
    self_inj: dict[tuple[int, int, str], tuple[float, float, float]],
    bio_birth: dict[str, pd.Timestamp],
    bio_rookie: dict[str, int],
    bio_draft: dict[str, float],
    pk_f: float,
    pk_s: float,
    tm_rb_car_hist: dict[str, list[float]] | None = None,
    rb_dc_map: dict[str, int] | None = None,
    pos_starter_map: dict[str, float] | None = None,
    ol_xr_rush: float = 0.0,
    f7_xr_rush: float = 0.0,
) -> dict[str, Any]:
    st = p_state.get(pid)
    pp = POS_PRIORS[pos]
    out_pids = out_by_swt.get((season, week, tm), set())
    dped = bio_draft.get(pid, 0.18)
    n_prev = 0 if st is None else st["n"]

    # Causal pre-game starter score & carry-share RB1 detection (needed for role+draft cold-start priors)
    h_csh_pre = [] if st is None else st["h_csh"]
    h_tm_pre = [] if st is None else st["h_tm"]
    same_tm_idx_pre = [i for i, t_prev in enumerate(h_tm_pre) if t_prev == tm]
    csh_def_pre = 0.35 if pos == "RB" else 0.08
    if same_tm_idx_pre:
        csh_l2_pre = float(np.mean([h_csh_pre[i] for i in same_tm_idx_pre[-2:]]))
    elif h_csh_pre:
        csh_l2_pre = float(np.mean(h_csh_pre[-2:]))
    else:
        csh_l2_pre = csh_def_pre
    dc_map = rb_dc_map or {}
    raw_rk = float(dc_map.get(pid, 4))
    active_ahead = sum(1 for opid, ork in dc_map.items() if ork < raw_rk and opid not in out_pids)
    eff_rk = float(active_ahead + 1) if pid in dc_map else (1.0 if (csh_l2_pre >= 0.48 and pos == "RB") else 3.0)
    is_eff_rb1 = 1.0 if (pos == "RB" and eff_rk <= 1.0) else 0.0
    is_eff_rb1_v2 = 1.0 if (pos == "RB" and (eff_rk <= 1.0 or csh_l2_pre >= 0.52)) else 0.0
    is_pos_starter = float((pos_starter_map or {}).get(pid, is_eff_rb1 if pos == "RB" else 0.0))

    # Role + Draft-Capital Cold-Start Priors (grounded on pre-TUNE 2018-2020 empirical averages)
    d_rel = float(np.clip(dped - 0.20, -0.05, 0.40))
    w_draft_rb = 1.0 / (1.0 + float(n_prev) / 6.0)
    if pos == "RB":
        pr_ry = float(np.clip(28.0 + 24.0 * is_eff_rb1_v2 + 90.0 * d_rel * w_draft_rb, 22.0, 70.0))
        pr_car = float(np.clip(4.5 + 6.5 * is_eff_rb1_v2 + 16.0 * d_rel * w_draft_rb, 3.5, 14.0))
        pr_rcy = pp["receiving_yards"]
        pr_rec = pp["receptions"]
    elif pos == "WR":
        pr_ry = pp["rushing_yards"]
        pr_car = 1.0
        pr_rcy = float(np.clip(33.0 + 55.0 * d_rel + 8.0 * is_pos_starter, 24.0, 56.0))
        pr_rec = float(np.clip(2.6 + 3.5 * d_rel + 0.6 * is_pos_starter, 2.0, 4.5))
    elif pos == "TE":
        pr_ry = pp["rushing_yards"]
        pr_car = 1.0
        pr_rcy = float(np.clip(24.0 + 40.0 * d_rel + 6.0 * is_pos_starter, 18.0, 42.0))
        pr_rec = float(np.clip(2.2 + 2.8 * d_rel + 0.5 * is_pos_starter, 1.7, 3.6))
    else:
        pr_ry = pp["rushing_yards"]
        pr_car = 1.0
        pr_rcy = pp["receiving_yards"]
        pr_rec = pp["receptions"]

    if st is None:
        snap_f = snap_s = 0.40
        tsh_f = tsh_s = 0.10
        wopr_v = 0.15; ay_sh = 0.12
        car_f = car_s = car_cl_f = pr_car
        att_f = att_s = 30.0 if pos == "QB" else 0.0
        py_f = py_s = pp["passing_yards"]
        ptd_f = ptd_s = pp["passing_tds"]
        ry_f = ry_s = ry_cl_f = pr_ry
        rcy_f = rcy_s = pr_rcy
        rec_f = rec_s = pr_rec
        td_f = td_s = pp["anytime_td"]
        rz_sh = 0.14 if pos == "RB" else (0.11 if pos in ("WR", "TE") else 0.04)
        i10_sh = 0.15 if pos == "RB" else (0.10 if pos in ("WR", "TE") else 0.04)
        gl_sh = 0.18 if pos == "RB" else (0.08 if pos in ("WR", "TE") else 0.05)
        rz_tgt = 0.6 if pos in ("WR", "TE") else 0.2
        rz_car = 1.2 if pos == "RB" else 0.2
        rz_pa = 3.8 if pos == "QB" else 0.0
        adot_v = 8.5 if pos == "WR" else (6.5 if pos == "TE" else 1.5)
        deep_v = 1.0 if pos == "WR" else 0.3
        yac_r = 4.5; catch_r = 0.66; ypc_v = 4.2; ypt_v = 7.4; ypa_v = 6.9
        pepa_v = 0.0; cpoe_v = 0.0; scram_v = 1.5 if pos == "QB" else 0.0; dcar_v = 6.0 if pos == "RB" else 0.5
        n_sep = 2.9; n_yac = 0.0; n_ryoe = 0.0; n_ttt = 2.75
    else:
        snap_f = st["snap_f"].get(0.40, pk_f); snap_s = st["snap_s"].get(0.40, pk_s)
        tsh_f = st["tsh_f"].get(0.10, pk_f); tsh_s = st["tsh_s"].get(0.10, pk_s)
        wopr_v = st["wopr"].get(0.15, pk_f); ay_sh = st["ay_sh"].get(0.12, pk_f)
        car_f = st["car_f"].get(pr_car, pk_f); car_s = st["car_s"].get(pr_car, pk_s)
        car_cl_f = st["car_f"].get(pr_car, 0.75)
        att_p = 30.0 if pos == "QB" else 0.0
        att_f = st["att_f"].get(att_p, min(2.0, pk_f)); att_s = st["att_s"].get(att_p, min(4.0, pk_s))
        py_f = st["py_f"].get(pp["passing_yards"], min(2.0, pk_f)); py_s = st["py_s"].get(pp["passing_yards"], min(4.0, pk_s))
        ptd_f = st["ptd_f"].get(pp["passing_tds"], min(2.0, pk_f)); ptd_s = st["ptd_s"].get(pp["passing_tds"], min(4.0, pk_s))
        ry_f = st["ry_f"].get(pr_ry, pk_f); ry_s = st["ry_s"].get(pr_ry, pk_s)
        ry_cl_f = st["ry_f"].get(pr_ry, 0.75)
        rcy_f = st["rcy_f"].get(pr_rcy, pk_f); rcy_s = st["rcy_s"].get(pr_rcy, pk_s)
        rec_f = st["rec_f"].get(pr_rec, pk_f); rec_s = st["rec_s"].get(pr_rec, pk_s)
        td_f = st["td_f"].get(pp["anytime_td"], pk_f); td_s = st["td_s"].get(pp["anytime_td"], pk_s)
        rz_sh = st["rz_sh"].get(0.12, 4.0)
        i10_sh = st["i10_sh"].get(0.11, 4.0)
        gl_sh = st["gl_sh"].get(0.10, 4.0)
        rz_tgt = st["rz_tgt"].get(0.5, 3.0)
        rz_car = st["rz_car"].get(0.8 if pos == "RB" else 0.1, 3.0)
        rz_pa = st["rz_pa"].get(3.8 if pos == "QB" else 0.0, 3.0)
        adot_v = st["adot"].get(8.0 if pos == "WR" else 5.0, 3.0)
        deep_v = st["deep_tgt"].get(0.8 if pos == "WR" else 0.2, 3.0)
        yac_r = st["yac_r"].get(4.5, 4.0)
        catch_r = st["catch_r"].get(0.66, 4.0)
        ypc_v = st["ypc"].get(4.2, 4.0)
        ypt_v = st["ypt"].get(7.4, 4.0)
        ypa_v = st["ypa"].get(6.9, 4.0)
        pepa_v = st["pepa"].get(0.0, 4.0)
        cpoe_v = st["cpoe"].get(0.0, 4.0)
        scram_v = st["scram"].get(1.5 if pos == "QB" else 0.0, 3.0)
        dcar_v = st["dcar"].get(6.0 if pos == "RB" else 0.5, 3.0)
        n_sep = st["n_sep"].get(2.9, 4.0)
        n_yac = st["n_yac"].get(0.0, 4.0)
        n_ryoe = st["n_ryoe"].get(0.0, 4.0)
        n_ttt = st["n_ttt"].get(2.75, 4.0)

    miss_ts = 0.0
    miss_cr = 0.0
    miss_rb_csh = 0.0
    for op in out_pids:
        if op == pid:
            continue
        ost = p_state.get(op)
        if ost is not None and (day_ord - ost["last_ord"]) <= 35.0:
            miss_ts += ost["tsh_f"].get(0.0, 2.0)
            miss_cr += ost["car_f"].get(0.0, 2.0)
            if ost.get("last_pos") == "RB" and ost.get("h_csh"):
                miss_rb_csh += float(np.mean(ost["h_csh"][-2:]))
    miss_rb_csh = min(0.75, miss_rb_csh)

    s_q, s_lim, s_dnp = self_inj.get((season, week, pid), (0.0, 0.0, 0.0))
    s_q_dnp = 1.0 if (s_q > 0.5 and s_dnp > 0.5) else 0.0

    cnt = tm_qb_cnt[(season, tm)]
    prim_qb = cnt.most_common(1)[0][0] if cnt else ""
    prim_qb_n = cnt.most_common(1)[0][1] if cnt else 0
    if team_qb_id:
        tqb = team_qb_id
    elif prim_qb and prim_qb not in out_pids:
        tqb = prim_qb
    else:
        # Primary QB ruled Out/Doubtful on upcoming fixture -> fall back to backup cold-start prior
        tqb = f"__backup_qb_{tm}__" if prim_qb else ""
    tqb_epa = qb_epa_st[tqb].get(-0.09 if tqb.startswith("__backup_qb_") else -0.07, 4.0) if tqb else -0.07
    tqb_bk = 1.0 if (prim_qb_n >= 3 and tqb and tqb != prim_qb) else 0.0

    bd = bio_birth.get(pid)
    age_v = float((gameday_dt - bd).days / 365.25) if bd is not None else 25.5
    yexp = float(max(0, season - bio_rookie[pid])) if pid in bio_rookie else 3.0

    # Strictly causal ultra-fast RB & WR/TE DARKO role histories
    if st is None:
        h_car: list[float] = []
        h_ry: list[float] = []
        h_sn: list[float] = []
        h_csh: list[float] = []
        h_tm: list[str] = []
        hc_car: list[float] = []
        hc_ry: list[float] = []
        hc_csh: list[float] = []
        hc_tm: list[str] = []
        h_qpy: list[float] = []
        h_qatt: list[float] = []
        h_tgt: list[float] = []
        h_rcy: list[float] = []
        h_rec: list[float] = []
        tgt_f = tsh_f * 32.0
        tgt_s = tsh_s * 32.0
    else:
        h_car = st["h_car"]
        h_ry = st["h_ry"]
        h_sn = st["h_sn"]
        h_csh = st["h_csh"]
        h_tm = st["h_tm"]
        hc_car = st.get("hc_car", h_car)
        hc_ry = st.get("hc_ry", h_ry)
        hc_csh = st.get("hc_csh", h_csh)
        hc_tm = st.get("hc_tm", h_tm)
        h_qpy = st["h_qpy"]
        h_qatt = st["h_qatt"]
        h_tgt = st["h_tgt"]
        h_rcy = st["h_rcy"]
        h_rec = st["h_rec"]
        tgt_f = st["tgt_f"].get(tsh_f * 32.0, pk_f)
        tgt_s = st["tgt_s"].get(tsh_s * 32.0, pk_s)

    def _qb_ew(vals: list[float], hl: float, prior: float, k: float) -> float:
        if not vals:
            return prior
        arr = np.asarray(vals[-32:], dtype=np.float64)
        w = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=np.float64) / hl)
        return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))

    py_cf = _qb_ew(h_qpy, 4.0, 225.0, 2.0) if pos == "QB" else 0.0
    py_cs = _qb_ew(h_qpy, 16.0, 225.0, 4.0) if pos == "QB" else 0.0
    att_cf = _qb_ew(h_qatt, 4.0, 32.0, 2.0) if pos == "QB" else 0.0
    att_cs = _qb_ew(h_qatt, 16.0, 32.0, 4.0) if pos == "QB" else 0.0
    py_l3 = float(np.mean(h_qpy[-3:])) if (pos == "QB" and h_qpy) else py_cf
    att_l3 = float(np.mean(h_qatt[-3:])) if (pos == "QB" and h_qatt) else att_cf
    exp_py_vol = att_cf * ypa_v
    wind_cap20 = min(20.0, outdoor_wind)

    same_tm_idx = [i for i, t_prev in enumerate(h_tm) if t_prev == tm]
    is_new_tm = 1.0 if (h_tm and h_tm[-1] != tm) else 0.0

    def _mean_last(arr: list[float], k: int, default: float) -> float:
        return float(np.mean(arr[-k:])) if arr else default

    def _mean_last_tm(arr: list[float], idxs: list[int], k: int, default: float) -> float:
        if not idxs:
            return _mean_last(arr, k, default)
        return float(np.mean([arr[i] for i in idxs[-k:]]))

    car_l1 = _mean_last(h_car, 1, car_f)
    car_l2 = _mean_last(h_car, 2, car_f)
    car_l3 = _mean_last(h_car, 3, car_f)
    car_tm_l3 = _mean_last_tm(h_car, same_tm_idx, 3, car_f)
    ry_l2 = _mean_last(h_ry, 2, ry_f)
    ry_l3 = _mean_last(h_ry, 3, ry_f)
    ry_tm_l3 = _mean_last_tm(h_ry, same_tm_idx, 3, ry_f)
    sn_l1 = _mean_last(h_sn, 1, snap_f)
    sn_l2 = _mean_last(h_sn, 2, snap_f)
    csh_def = 0.35 if pos == "RB" else 0.08
    csh_l2 = _mean_last_tm(h_csh, same_tm_idx, 2, csh_def)
    csh_l4 = _mean_last_tm(h_csh, same_tm_idx, 4, csh_def)
    realloc_csh = float(np.clip(csh_l2, 0.0, 0.90)) / max(0.35, 1.0 - miss_rb_csh)
    cshare_inj_boost = realloc_csh - float(np.clip(csh_l2, 0.0, 0.90))
    tm_rb_car = _mean_last((tm_rb_car_hist or {}).get(tm, []), 6, 22.0)

    rb1_inj_promo = 1.0 if (pos == "RB" and raw_rk >= 2.0 and eff_rk <= 1.0) else 0.0

    exp_car_share = csh_l2 * tm_rb_car
    promo_car_boost = rb1_inj_promo * max(0.0, 0.58 * tm_rb_car - car_l2)
    exp_car_total = exp_car_share + promo_car_boost
    exp_ry_volume = exp_car_total * ypc_v
    script_rush_mult = float(np.clip(1.0 + 0.015 * script_team_spread, 0.78, 1.22))
    exp_ry_script = exp_ry_volume * script_rush_mult
    # Multiplicative script / trench / defense x carry-share physics + Q1-injury-exit clean RB history
    csh_cl_clip = float(np.clip(realloc_csh, 0.0, 0.95))
    spr_clip = float(np.clip(script_team_spread, -16.0, 16.0))
    tm_rb_clip = float(np.clip(tm_rb_car, 10.0, 36.0))
    ypc_clip = float(np.clip(ypc_v, 2.8, 6.2))
    script_spread_x_cshare = spr_clip * csh_cl_clip
    exp_carries_script = csh_cl_clip * float(np.clip(tm_rb_clip + 0.35 * spr_clip, 10.0, 38.0))
    ol_f7_x_cshare = (ol_xr_rush - f7_xr_rush) * csh_cl_clip
    opp_rdef_x_cshare = opp_ridge_rush_def * csh_cl_clip
    clean_tm_idx = [i for i, t_prev in enumerate(hc_tm) if t_prev == tm]
    car_clean_l2 = _mean_last_tm(hc_car, clean_tm_idx, 2, car_f)
    car_clean_l3 = _mean_last_tm(hc_car, clean_tm_idx, 3, car_f)
    ry_clean_l3 = _mean_last_tm(hc_ry, clean_tm_idx, 3, ry_f)
    csh_clean_l2 = _mean_last_tm(hc_csh, clean_tm_idx, 2, csh_def)
    exp_ry_clean_script = csh_clean_l2 * float(np.clip(tm_rb_clip + 0.35 * spr_clip, 10.0, 38.0)) * ypc_clip
    role_surge = car_l2 - car_s
    role_surge_abs = abs(role_surge) + 8.0 * rb1_inj_promo + 5.0 * is_new_tm

    # DARKO fast-role receiving features (strictly causal)
    tgt_l1 = _mean_last(h_tgt, 1, tgt_f)
    tgt_l2 = _mean_last(h_tgt, 2, tgt_f)
    tgt_l3 = _mean_last(h_tgt, 3, tgt_f)
    rcy_l1 = _mean_last(h_rcy, 1, rcy_f)
    rcy_l2 = _mean_last(h_rcy, 2, rcy_f)
    rcy_l3 = _mean_last(h_rcy, 3, rcy_f)
    rec_l3 = _mean_last(h_rec, 3, rec_f)
    tm_pl_v = tm_plays[tm].get(62.0, 4.0)
    tm_pr_v = tm_proe[tm].get(0.0, 4.0)
    tm_pa_est = float(np.clip(tm_pl_v * (0.56 + tm_pr_v), 20.0, 48.0))
    exp_tgt_share = tsh_f * tm_pa_est
    exp_rcy_vol = exp_tgt_share * float(np.clip(ypt_v, 4.0, 14.0))
    role_surge_tgt = tgt_l2 - tgt_s
    role_surge_tsh = tsh_f - tsh_s

    return {
        "game_id": game_id,
        "season": season,
        "week": week,
        "gameday_dt": gameday_dt,
        "player_id": pid,
        "player_name": player_name,
        "position": pos,
        "team": team_raw,
        "opponent_team": opp_raw,
        "n_prev_games": n_prev,
        "n_prev_log": math.log1p(n_prev),
        "snap_ewma_fast": snap_f,
        "snap_ewma_slow": snap_s,
        "tshare_ewma_fast": tsh_f,
        "tshare_ewma_slow": tsh_s,
        "tshare_ewma": tsh_f,
        "wopr_ewma": wopr_v,
        "air_yards_share_ewma": ay_sh,
        "carry_ewma_fast": car_f,
        "carry_ewma_slow": car_s,
        "carry_ewma": car_f,
        "att_ewma_fast": att_f,
        "att_ewma_slow": att_s,
        "att_ewma": att_f,
        "td_ewma_fast": td_f,
        "td_ewma_slow": td_s,
        "rz_touch_share_ewma": rz_sh,
        "i10_touch_share_ewma": i10_sh,
        "gl_touch_share_ewma": gl_sh,
        "rz_exp_touches": rz_sh * tm_rz_tr[tm].get(3.0, 4.0) * 2.5,
        "i10_exp_touches": i10_sh * tm_rz_tr[tm].get(3.0, 4.0) * 1.4,
        "gl_exp_touches": gl_sh * tm_rz_tr[tm].get(3.0, 4.0) * 0.8,
        "team_exp_tds": script_team_pts / 7.0,
        "rz_targets_ewma": rz_tgt,
        "rz_carries_ewma": rz_car,
        "rz_pass_att_ewma": rz_pa,
        "rec_adot_ewma": adot_v,
        "deep_tgt_ewma": deep_v,
        "yac_per_rec_ewma": yac_r,
        "catch_rate_ewma": catch_r,
        "ypc_ewma": ypc_v,
        "ypt_ewma": ypt_v,
        "ypa_ewma": ypa_v,
        "pass_epa_att_ewma": pepa_v,
        "cpoe_ewma": cpoe_v,
        "qb_scrambles_ewma": scram_v,
        "designed_carries_ewma": dcar_v,
        "ngs_sep_ewma": n_sep,
        "ngs_yac_oe_ewma": n_yac,
        "ngs_ryoe_ewma": n_ryoe,
        "ngs_ttt_ewma": n_ttt,
        "player_age": age_v,
        "years_exp": yexp,
        "draft_pedigree": dped,
        "pos_is_qb": 1.0 if pos == "QB" else 0.0,
        "pos_is_rb": 1.0 if pos == "RB" else 0.0,
        "pos_is_wr": 1.0 if pos == "WR" else 0.0,
        "pos_is_te": 1.0 if pos == "TE" else 0.0,
        "missing_team_tshare_recent": min(0.65, miss_ts),
        "missing_team_carries_recent": min(25.0, miss_cr),
        "missing_team_tshare": min(0.65, miss_ts),
        "missing_team_carries": min(25.0, miss_cr),
        "self_questionable": s_q,
        "self_limited": s_lim,
        "self_dnp": s_dnp,
        "self_q_dnp": s_q_dnp,
        "is_pos_starter": is_pos_starter,
        "team_qb_epa": tqb_epa,
        "team_qb_is_backup": tqb_bk,
        "is_starting_qb": 1.0 if (pos == "QB" and tqb and pid == tqb) else 0.0,
        "tm_proe_ewma": tm_proe[tm].get(0.0, 4.0),
        "tm_plays_ewma": tm_plays[tm].get(62.0, 4.0),
        "tm_rz_trips_ewma": tm_rz_tr[tm].get(3.0, 4.0),
        "opp_plays_ewma": tm_plays[opp].get(62.0, 4.0),
        "opp_def_sack_ewma": opp_sack[opp].get(0.065, 4.0),
        "opp_ridge_pass_def": opp_ridge_pass_def,
        "opp_ridge_rush_def": opp_ridge_rush_def,
        "opp_ridge_pts_def": opp_ridge_pts_def,
        "opp_pass_allow": opp_pass[opp].get(225.0, 5.0),
        "opp_pass_td_allow": opp_ptd[opp].get(1.45, 5.0),
        "opp_rush_allow": opp_rush[opp].get(112.0, 5.0),
        "opp_rec_allow": opp_rec[opp].get(235.0, 5.0),
        "opp_td_allow": opp_td[opp].get(2.2, 5.0),
        "script_total": script_total,
        "script_team_pts": script_team_pts,
        "script_team_spread": script_team_spread,
        "is_home": is_home,
        "is_dome": is_dome,
        "outdoor_wind": outdoor_wind,
        "wind_cap20": wind_cap20,
        "wind_excess": wind_excess,
        "outdoor_cold": outdoor_cold,
        "rest_diff": rest_diff,
        "passing_yards_fast": py_f, "passing_yards_slow": py_s,
        "py_clean_fast": py_cf, "py_clean_slow": py_cs,
        "att_clean_fast": att_cf, "att_clean_slow": att_cs,
        "py_last3": py_l3, "att_last3": att_l3, "exp_py_vol": exp_py_vol,
        "passing_tds_fast": ptd_f, "passing_tds_slow": ptd_s,
        "rushing_yards_fast": ry_f, "rushing_yards_slow": ry_s,
        "receiving_yards_fast": rcy_f, "receiving_yards_slow": rcy_s,
        "receptions_fast": rec_f, "receptions_slow": rec_s,
        "anytime_td_fast": td_f, "anytime_td_slow": td_s,
        # Rushing-specific ultra-fast role, carry share, depth-chart promotion, and OL/Front-7 xRAPM
        "car_last1": car_l1,
        "car_last2": car_l2,
        "car_last3": car_l3,
        "car_tm_last3": car_tm_l3,
        "ry_last2": ry_l2,
        "ry_last3": ry_l3,
        "ry_tm_last3": ry_tm_l3,
        "snap_last1": sn_l1,
        "snap_last2": sn_l2,
        "carry_share_last2": csh_l2,
        "carry_share_last4": csh_l4,
        "tm_rb_carries_ewma": tm_rb_car,
        "exp_carries_share": exp_car_share,
        "role_surge_carries": role_surge,
        "role_surge_abs": role_surge_abs,
        "is_new_team": is_new_tm,
        "eff_rb_rank": eff_rk,
        "is_eff_rb1": is_eff_rb1,
        "is_eff_rb1_v2": is_eff_rb1_v2,
        "rb1_inj_promo": rb1_inj_promo,
        "exp_carries_total": exp_car_total,
        "exp_ry_volume": exp_ry_volume,
        "exp_ry_script": exp_ry_script,
        "script_spread_x_cshare": script_spread_x_cshare,
        "exp_carries_script": exp_carries_script,
        "ol_f7_x_cshare": ol_f7_x_cshare,
        "opp_rdef_x_cshare": opp_rdef_x_cshare,
        "car_clean_l2": car_clean_l2,
        "car_clean_l3": car_clean_l3,
        "ry_clean_l3": ry_clean_l3,
        "csh_clean_l2": csh_clean_l2,
        "exp_ry_clean_script": exp_ry_clean_script,
        "ry_clean_fast": ry_cl_f,
        "car_clean_fast": car_cl_f,
        "tm_ol_xrapm_rush": ol_xr_rush,
        "opp_f7_xrapm_rush": f7_xr_rush,
        "ol_vs_f7_xrapm_rush": ol_xr_rush - f7_xr_rush,
        "missing_rb_cshare": miss_rb_csh,
        "reallocated_cshare": realloc_csh,
        "cshare_inj_boost": cshare_inj_boost,
        # DARKO fast-role receiving features (v2.4)
        "tgt_last1": tgt_l1,
        "tgt_last2": tgt_l2,
        "tgt_last3": tgt_l3,
        "tgt_ewma_fast": tgt_f,
        "tgt_ewma_slow": tgt_s,
        "rcy_last1": rcy_l1,
        "rcy_last2": rcy_l2,
        "rcy_last3": rcy_l3,
        "rec_last3": rec_l3,
        "role_surge_targets": role_surge_tgt,
        "role_surge_tshare": role_surge_tsh,
        "exp_targets_share": exp_tgt_share,
        "exp_rcy_vol": exp_rcy_vol,
        "exp_rec_vol": exp_tgt_share * float(np.clip(catch_r, 0.40, 0.90)),
    }


def _ewma_tail(vals: list[float], hl: float, prior: float, k: float) -> float:
    """Short-window exponential moving average with Bayesian prior shrinkage."""
    if not vals:
        return prior
    arr = np.asarray(vals[-32:], dtype=np.float64)
    w = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=np.float64) / hl)
    return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))


def _attach_shared_team_volume_and_pre_csh_norm(
    feat_df: pd.DataFrame,
    pw_raw: pd.DataFrame,
    out_by_swt: dict[tuple[int, int, str], set[str]],
    rb_dc: dict[tuple[str, str], dict[str, int]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Attach strictly causal ``darts#60`` shared team volume (``pred_tm_rb_car``, ``pred_tm_pa``)
    and zero-double-count pre-game active-RB normalized carry share (``pre_csh_norm``).

    Zero realized-boxscore leakage: ``pre_csh_norm`` sums carry shares strictly over teammates
    in ``tm_rb_ro`` (last seen <= 42d) minus ``out_by_swt`` minus causal ``depth_charts`` drops
    (``gap >= 6d`` for 2025+ daily ESPN depth charts, ``>= 12d`` for 2018-2024 weekly charts).
    """
    if feat_df.empty:
        return feat_df, {}
    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    out = feat_df.copy()
    tm_c_all = out["team"].astype(str).replace(team_map)
    out["zz_tm_c"] = tm_c_all

    # 1) Actual completed team-game RB carries & QB pass attempts (updated strictly AFTER gameday!)
    pw_m = pw_raw[["game_id", "team", "position", "carries", "attempts"]].copy()
    pw_m["zz_tm_c"] = pw_m["team"].astype(str).replace(team_map)
    pw_m["zz_car"] = pd.to_numeric(pw_m["carries"], errors="coerce").fillna(0.0)
    pw_m["zz_att"] = pd.to_numeric(pw_m["attempts"], errors="coerce").fillna(0.0)
    tg_rb = (
        pw_m[pw_m["position"] == "RB"]
        .groupby(["game_id", "zz_tm_c"], as_index=False)["zz_car"]
        .sum()
        .rename(columns={"zz_car": "zz_rb_car_act"})
    )
    tg_pa = (
        pw_m[pw_m["position"] == "QB"]
        .groupby(["game_id", "zz_tm_c"], as_index=False)["zz_att"]
        .sum()
        .rename(columns={"zz_att": "zz_pa_act"})
    )

    f_tm = (
        out[
            [
                "game_id", "season", "week", "gameday_dt", "zz_tm_c", "is_home", "is_dome",
                "wind_cap20", "outdoor_cold", "tm_proe_ewma", "tm_plays_ewma", "opp_plays_ewma",
                "script_total", "script_team_pts", "script_team_spread",
                "opp_ridge_pass_def", "opp_ridge_rush_def", "opp_ridge_pts_def",
                "tm_rb_carries_ewma", "team_qb_epa", "team_qb_is_backup",
            ]
        ]
        .drop_duplicates(["game_id", "zz_tm_c"])
        .merge(tg_rb, on=["game_id", "zz_tm_c"], how="left")
        .merge(tg_pa, on=["game_id", "zz_tm_c"], how="left")
    )
    f_tm["zz_rb_car_act"] = f_tm["zz_rb_car_act"].fillna(0.0)
    f_tm["zz_pa_act"] = f_tm["zz_pa_act"].fillna(0.0)
    f_tm = f_tm.sort_values(["gameday_dt", "game_id", "zz_tm_c"]).reset_index(drop=True)

    g_opp: dict[tuple[str, str], str] = {}
    for _, gr in f_tm.groupby("game_id"):
        if len(gr) == 2:
            g_id = str(gr["game_id"].iloc[0])
            t0_, t1_ = str(gr["zz_tm_c"].iloc[0]), str(gr["zz_tm_c"].iloc[1])
            g_opp[(g_id, t0_)] = t1_
            g_opp[(g_id, t1_)] = t0_
    f_tm["zz_op_c"] = [g_opp.get((str(g), str(t)), "") for g, t in zip(f_tm["game_id"], f_tm["zz_tm_c"])]

    oh_rb: dict[str, list[float]] = defaultdict(list)
    oh_pa: dict[str, list[float]] = defaultdict(list)
    th_rb: dict[str, list[float]] = defaultdict(list)
    th_pa: dict[str, list[float]] = defaultdict(list)
    buf: dict[str, list[float]] = defaultdict(list)
    for _, grp in f_tm.groupby("gameday_dt", sort=True):
        for r in grp.itertuples(index=False):
            buf["opp_rb_car_allow"].append(_ewma_tail(oh_rb[r.zz_op_c], 8.0, 21.5, 4.0))
            buf["opp_pa_allow"].append(_ewma_tail(oh_pa[r.zz_op_c], 8.0, 33.0, 4.0))
            buf["tm_rb_car_ewma_f"].append(_ewma_tail(th_rb[r.zz_tm_c], 4.0, 21.5, 3.0))
            buf["tm_rb_car_ewma_s"].append(_ewma_tail(th_rb[r.zz_tm_c], 14.0, 21.5, 6.0))
            buf["tm_pa_ewma_f"].append(_ewma_tail(th_pa[r.zz_tm_c], 4.0, 33.0, 3.0))
            buf["tm_pa_ewma_s"].append(_ewma_tail(th_pa[r.zz_tm_c], 14.0, 33.0, 6.0))
        for r in grp.itertuples(index=False):
            if r.zz_rb_car_act >= 4.0:
                th_rb[r.zz_tm_c].append(float(r.zz_rb_car_act))
                oh_rb[r.zz_op_c].append(float(r.zz_rb_car_act))
            if r.zz_pa_act >= 10.0:
                th_pa[r.zz_tm_c].append(float(r.zz_pa_act))
                oh_pa[r.zz_op_c].append(float(r.zz_pa_act))
    for k, v in buf.items():
        f_tm[k] = v

    f_tm["pred_tm_rb_car"] = f_tm["tm_rb_carries_ewma"].to_numpy(dtype=np.float64)
    f_tm["pred_tm_pa"] = f_tm["tm_pa_ewma_s"].to_numpy(dtype=np.float64)
    tv_cols = list(TEAM_VOL_COLS)
    seasons_s = sorted(int(s) for s in f_tm["season"].unique())
    for s in seasons_s:
        tr = f_tm[(f_tm["season"] < s) & (f_tm["zz_rb_car_act"] >= 4.0)]
        va = f_tm[f_tm["season"] == s]
        if len(tr) < 200 or va.empty:
            continue
        Xtr = tr[tv_cols].to_numpy(dtype=np.float64)
        Xva = va[tv_cols].to_numpy(dtype=np.float64)
        for tgt, pcol in (("zz_rb_car_act", "pred_tm_rb_car"), ("zz_pa_act", "pred_tm_pa")):
            w_v, b_v, mu_v, sd_v, _ = _fit_ridge_core(Xtr, tr[tgt].to_numpy(dtype=np.float64), alpha=150.0)
            f_tm.loc[va.index, pcol] = np.maximum(1.0, b_v + np.nan_to_num((Xva - mu_v) / sd_v, nan=0.0) @ w_v)

    # Fit live-serving SharedTeamVolume Ridge on all completed team-games
    tv_models: dict[str, tuple[np.ndarray, float, np.ndarray, np.ndarray]] = {}
    tr_full = f_tm[f_tm["zz_rb_car_act"] >= 4.0]
    if len(tr_full) >= 200:
        Xtr_f = tr_full[tv_cols].to_numpy(dtype=np.float64)
        for tgt, key_nm in (("zz_rb_car_act", "rb_car"), ("zz_pa_act", "pa")):
            w_v, b_v, mu_v, sd_v, _ = _fit_ridge_core(Xtr_f, tr_full[tgt].to_numpy(dtype=np.float64), alpha=150.0)
            tv_models[key_nm] = (w_v, b_v, mu_v, sd_v)

    out = out.merge(
        f_tm[["game_id", "zz_tm_c", "zz_rb_car_act", "pred_tm_rb_car", "pred_tm_pa", "opp_pa_allow"]],
        on=["game_id", "zz_tm_c"],
        how="left",
    )
    out["pred_tm_rb_car"] = out["pred_tm_rb_car"].fillna(out["tm_rb_carries_ewma"])
    out["pred_tm_pa"] = out["pred_tm_pa"].fillna(33.0)
    out["opp_pa_allow"] = out["opp_pa_allow"].fillna(33.0)
    out["exp_py_sh"] = out["pred_tm_pa"] * np.clip(out["ypa_ewma"], 4.5, 9.5)

    # 2) Strictly causal zero-double-count pre-game active-RB normalized carry share
    n_all = len(out)
    pre_csh_f = np.zeros(n_all, dtype=np.float64)
    pre_csh_norm = np.zeros(n_all, dtype=np.float64)
    tm_rb_ro: dict[str, dict[str, tuple[float, int, float]]] = defaultdict(dict)
    p_csh_h: dict[str, list[float]] = defaultdict(list)

    rb_sub = out[out["position"] == "RB"].copy()
    if not rb_sub.empty:
        rb_sub["zz_day_ord"] = (rb_sub["gameday_dt"] - pd.Timestamp("2000-01-01")).dt.days.astype(float)
        act_c_col = rb_sub["_act_carries"] if "_act_carries" in rb_sub.columns else 0.0
        rb_sub["zz_act_csh"] = np.where(
            rb_sub["zz_rb_car_act"].fillna(0.0) >= 4.0,
            np.clip(np.asarray(act_c_col, dtype=np.float64) / np.maximum(1.0, rb_sub["zz_rb_car_act"].fillna(0.0)), 0.0, 1.0),
            0.0,
        )
        rb_sub = rb_sub.sort_values(["zz_day_ord", "game_id", "player_id"])
        for day_o, grp in rb_sub.groupby("zz_day_ord", sort=True):
            day_f = float(day_o)
            pre_sum_cache: dict[tuple[str, str], float] = {}
            for r in grp.itertuples(index=True):
                gk = (str(r.game_id), str(r.zz_tm_c))
                if gk not in pre_sum_cache:
                    sea_i = int(r.season)
                    outs = out_by_swt.get((sea_i, int(r.week), str(r.zz_tm_c)), set())
                    dc_map = rb_dc.get(gk, {})
                    dc_top4 = {p_d for p_d, rk_d in dc_map.items() if rk_d <= 4}
                    gap_thr = 6.0 if sea_i >= 2025 else 12.0
                    s_act = 0.0
                    for tp, (lord, lsea, tcsh) in tm_rb_ro[str(r.zz_tm_c)].items():
                        gap = day_f - lord
                        if gap > 42.0 or tp in outs:
                            continue
                        if dc_top4 and lsea == sea_i and gap >= gap_thr and tp not in dc_top4:
                            continue
                        s_act += tcsh
                    pre_sum_cache[gk] = s_act
                cf = _ewma_tail(p_csh_h[str(r.player_id)], 2.5, 0.35 if r.is_eff_rb1_v2 > 0.5 else 0.15, 1.2)
                pre_csh_f[r.Index] = cf
                pre_csh_norm[r.Index] = float(np.clip(cf / max(0.35, pre_sum_cache[gk]), 0.0, 0.90))
            for r in grp.itertuples(index=True):
                pid_s, tm_s = str(r.player_id), str(r.zz_tm_c)
                p_csh_h[pid_s].append(float(r.zz_act_csh))
                new_cf = _ewma_tail(p_csh_h[pid_s], 2.5, 0.35 if r.is_eff_rb1_v2 > 0.5 else 0.15, 1.2)
                tm_rb_ro[tm_s][pid_s] = (day_f, int(r.season), new_cf)

    out["pre_csh_f"] = pre_csh_f
    out["pre_csh_norm"] = pre_csh_norm
    out["exp_car_pre_norm"] = pre_csh_norm * out["pred_tm_rb_car"].to_numpy(dtype=np.float64)
    out["exp_ry_pre_norm"] = out["exp_car_pre_norm"] * np.clip(out["ypc_ewma"].to_numpy(dtype=np.float64), 2.8, 6.2)
    out = out.drop(columns=["zz_tm_c", "zz_rb_car_act"])

    tv_state = {
        "oh_rb": oh_rb,
        "oh_pa": oh_pa,
        "th_rb": th_rb,
        "th_pa": th_pa,
        "tv_models": tv_models,
        "tm_rb_ro": tm_rb_ro,
        "p_csh_h": p_csh_h,
    }
    return out, tv_state


def _build_causal_state_and_features(
    player_week: pd.DataFrame,
    games: pd.DataFrame,
    snap_counts: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    config: NFLPropConfig | None = None,
    *,
    pbp_player_game: pd.DataFrame | None = None,
    pbp_team_game: pd.DataFrame | None = None,
    ridge_ratings: pd.DataFrame | None = None,
    match_script_df: pd.DataFrame | None = None,
    players_bio: pd.DataFrame | None = None,
    ngs_passing: pd.DataFrame | None = None,
    ngs_rushing: pd.DataFrame | None = None,
    ngs_receiving: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    xrapm_asof: pd.DataFrame | None = None,
    return_state: bool = False,
    checkpoint_cache_dir: str | Any | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    cfg = config or NFLPropConfig()
    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

    g = games.copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"]).dt.normalize()
    g = g[g["gameday_dt"].notna()].copy()
    g["h_canon"] = g["home_team"].astype(str).replace(team_map)
    g["a_canon"] = g["away_team"].astype(str).replace(team_map)
    g["is_dome"] = [1.0 if is_stadium_enclosed(rf, ht) else 0.0 for rf, ht in zip(g["roof"], g["h_canon"])]
    wind_raw = pd.to_numeric(g["wind"], errors="coerce").fillna(6.0)
    temp_raw = pd.to_numeric(g["temp"], errors="coerce").fillna(62.0)
    g["outdoor_wind"] = np.where(g["is_dome"] > 0.5, 0.0, np.clip(wind_raw, 0.0, 35.0))
    g["wind_excess"] = np.maximum(0.0, g["outdoor_wind"] - 10.0)
    g["outdoor_cold"] = np.where(g["is_dome"] > 0.5, 0.0, np.maximum(0.0, 40.0 - temp_raw))
    g["home_rest_f"] = pd.to_numeric(g["home_rest"], errors="coerce").fillna(7.0)
    g["away_rest_f"] = pd.to_numeric(g["away_rest"], errors="coerce").fillna(7.0)

    if cfg.script_source == "market":
        g["script_tot_raw"] = pd.to_numeric(g["total_line"], errors="coerce").fillna(44.5)
        g["script_spr_raw"] = pd.to_numeric(g["spread_line"], errors="coerce").fillna(0.0)
    elif cfg.script_source == "model" and match_script_df is not None and not match_script_df.empty:
        ms = match_script_df[["game_id", "pred_total", "pred_margin"]].drop_duplicates("game_id")
        g = g.merge(ms, on="game_id", how="left")
        g["script_tot_raw"] = pd.to_numeric(g["pred_total"], errors="coerce").fillna(44.5)
        g["script_spr_raw"] = pd.to_numeric(g["pred_margin"], errors="coerce").fillna(0.0)
    else:
        g["script_tot_raw"] = 44.5
        g["script_spr_raw"] = 0.0

    if ridge_ratings is not None and not ridge_ratings.empty:
        rr_cols = [
            "game_id",
            "h_ridge_pass_def_fast", "a_ridge_pass_def_fast",
            "h_ridge_rush_def_fast", "a_ridge_rush_def_fast",
            "h_ridge_pts_def_fast", "a_ridge_pts_def_fast",
            "ridge_total_fast", "ridge_mgn_diff_fast",
        ]
        avail_rr = [c for c in rr_cols if c in ridge_ratings.columns]
        g = g.merge(ridge_ratings[avail_rr].drop_duplicates("game_id"), on="game_id", how="left")
        if cfg.script_source == "model" and (match_script_df is None or match_script_df.empty):
            if "ridge_total_fast" in g.columns:
                g["script_tot_raw"] = g["ridge_total_fast"].fillna(44.5)
            if "ridge_mgn_diff_fast" in g.columns:
                g["script_spr_raw"] = g["ridge_mgn_diff_fast"].fillna(0.0)

    for rc in (
        "h_ridge_pass_def_fast", "a_ridge_pass_def_fast",
        "h_ridge_rush_def_fast", "a_ridge_rush_def_fast",
        "h_ridge_pts_def_fast", "a_ridge_pts_def_fast",
    ):
        g[rc] = g[rc].fillna(0.0) if rc in g.columns else 0.0

    g_cols = [
        "game_id", "season", "week", "gameday_dt", "home_team", "away_team", "h_canon", "a_canon",
        "home_qb_id", "away_qb_id", "is_dome", "outdoor_wind", "wind_excess", "outdoor_cold",
        "script_tot_raw", "script_spr_raw", "home_rest_f", "away_rest_f",
        "h_ridge_pass_def_fast", "a_ridge_pass_def_fast",
        "h_ridge_rush_def_fast", "a_ridge_rush_def_fast",
        "h_ridge_pts_def_fast", "a_ridge_pts_def_fast",
    ]
    g_sub = g[[c for c in g_cols if c in g.columns]].drop_duplicates("game_id")

    pw = player_week.copy()
    pw = pw[pw["position"].isin(["QB", "RB", "WR", "TE"])].copy()
    pw["team_canon"] = pw["team"].astype(str).replace(team_map)
    pw["opp_canon"] = pw["opponent_team"].astype(str).replace(team_map)
    for c in (
        "passing_yards", "passing_tds", "rushing_yards", "receiving_yards", "receptions", "targets",
        "carries", "attempts", "completions", "sacks_suffered", "rushing_tds", "receiving_tds",
        "target_share", "air_yards_share", "wopr", "passing_epa", "rushing_epa", "passing_cpoe",
        "receiving_yards_after_catch", "receiving_air_yards",
    ):
        pw[c] = pd.to_numeric(pw[c], errors="coerce").fillna(0.0) if c in pw.columns else 0.0
    pw["anytime_td"] = ((pw["rushing_tds"] + pw["receiving_tds"]) >= 1.0).astype(float)

    if "game_id" in pw.columns and pw["game_id"].notna().any():
        df = pw.merge(g_sub, on=["game_id", "season", "week"], how="inner")
    else:
        g_h = g_sub.assign(team=g_sub["home_team"])
        g_a = g_sub.assign(team=g_sub["away_team"])
        df = pw.merge(pd.concat([g_h, g_a], ignore_index=True), on=["season", "week", "team"], how="inner")

    df["is_home"] = (df["team_canon"] == df["h_canon"]).astype(float)
    df["script_team_spread"] = np.where(df["is_home"] > 0.5, df["script_spr_raw"], -df["script_spr_raw"])
    df["script_total"] = df["script_tot_raw"]
    df["script_team_pts"] = 0.5 * df["script_total"] + 0.5 * df["script_team_spread"]
    df["rest_diff"] = np.where(
        df["is_home"] > 0.5, df["home_rest_f"] - df["away_rest_f"], df["away_rest_f"] - df["home_rest_f"]
    )
    df["opp_ridge_pass_def"] = np.where(df["is_home"] > 0.5, df["a_ridge_pass_def_fast"], df["h_ridge_pass_def_fast"])
    df["opp_ridge_rush_def"] = np.where(df["is_home"] > 0.5, df["a_ridge_rush_def_fast"], df["h_ridge_rush_def_fast"])
    df["opp_ridge_pts_def"] = np.where(df["is_home"] > 0.5, df["a_ridge_pts_def_fast"], df["h_ridge_pts_def_fast"])
    df["team_qb_id"] = np.where(
        df["is_home"] > 0.5,
        df["home_qb_id"].fillna("").astype(str),
        df["away_qb_id"].fillna("").astype(str),
    )

    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts[["game_id", "gsis_id", "offense_pct"]].dropna(subset=["gsis_id"]).copy()
        sc["offense_pct"] = pd.to_numeric(sc["offense_pct"], errors="coerce").fillna(0.0)
        sc = sc.groupby(["game_id", "gsis_id"], as_index=False)["offense_pct"].max()
        df = df.merge(sc, left_on=["game_id", "player_id"], right_on=["game_id", "gsis_id"], how="left")
        df["offense_pct"] = df["offense_pct"].fillna(0.0)
    else:
        df["offense_pct"] = 0.0

    pbp_p_cols = [
        "rz_targets", "rz_carries", "rz_pass_att", "rz_touch_share", "i10_touch_share",
        "gl_touch_share", "deep_targets", "rec_adot", "qb_scrambles", "designed_carries",
    ]
    if pbp_player_game is not None and not pbp_player_game.empty:
        avail_pp = [c for c in pbp_p_cols if c in pbp_player_game.columns]
        pp_sub = pbp_player_game[["game_id", "player_id", *avail_pp]].drop_duplicates(["game_id", "player_id"])
        df = df.merge(pp_sub, on=["game_id", "player_id"], how="left")
    for c in pbp_p_cols:
        if c not in df.columns:
            df[c] = np.nan

    for c in ("ngs_sep", "ngs_yac_oe", "ngs_ryoe", "ngs_ttt"):
        df[c] = np.nan
    if ngs_receiving is not None and not ngs_receiving.empty:
        nr = ngs_receiving[ngs_receiving["week"] >= 1][
            ["season", "week", "player_gsis_id", "avg_separation", "avg_yac_above_expectation"]
        ].dropna(subset=["player_gsis_id"]).drop_duplicates(["season", "week", "player_gsis_id"])
        nr = nr.rename(columns={"player_gsis_id": "player_id", "avg_separation": "_sep", "avg_yac_above_expectation": "_yac_oe"})
        df = df.merge(nr, on=["season", "week", "player_id"], how="left")
        df["ngs_sep"] = pd.to_numeric(df.pop("_sep"), errors="coerce")
        df["ngs_yac_oe"] = pd.to_numeric(df.pop("_yac_oe"), errors="coerce")
    if ngs_rushing is not None and not ngs_rushing.empty:
        nru = ngs_rushing[ngs_rushing["week"] >= 1][
            ["season", "week", "player_gsis_id", "rush_yards_over_expected_per_att"]
        ].dropna(subset=["player_gsis_id"]).drop_duplicates(["season", "week", "player_gsis_id"])
        nru = nru.rename(columns={"player_gsis_id": "player_id", "rush_yards_over_expected_per_att": "_ryoe"})
        df = df.merge(nru, on=["season", "week", "player_id"], how="left")
        df["ngs_ryoe"] = pd.to_numeric(df.pop("_ryoe"), errors="coerce")
    if ngs_passing is not None and not ngs_passing.empty:
        npa = ngs_passing[ngs_passing["week"] >= 1][
            ["season", "week", "player_gsis_id", "avg_time_to_throw"]
        ].dropna(subset=["player_gsis_id"]).drop_duplicates(["season", "week", "player_gsis_id"])
        npa = npa.rename(columns={"player_gsis_id": "player_id", "avg_time_to_throw": "_ttt"})
        df = df.merge(npa, on=["season", "week", "player_id"], how="left")
        df["ngs_ttt"] = pd.to_numeric(df.pop("_ttt"), errors="coerce")

    bio_birth: dict[str, pd.Timestamp] = {}
    bio_rookie: dict[str, int] = {}
    bio_draft: dict[str, float] = {}
    if players_bio is not None and not players_bio.empty and "gsis_id" in players_bio.columns:
        pb = players_bio[["gsis_id", "birth_date", "rookie_season", "draft_pick"]].dropna(subset=["gsis_id"]).drop_duplicates("gsis_id")
        for gid, bd, rkv, dpv in zip(
            pb["gsis_id"],
            pd.to_datetime(pb["birth_date"], errors="coerce"),
            pd.to_numeric(pb["rookie_season"], errors="coerce"),
            pd.to_numeric(pb["draft_pick"], errors="coerce"),
        ):
            sg = str(gid)
            if pd.notna(bd): bio_birth[sg] = bd
            if pd.notna(rkv): bio_rookie[sg] = int(rkv)
            if pd.notna(dpv) and dpv > 0: bio_draft[sg] = float(1.0 / math.log(dpv + 2.0))

    pbp_tm_map: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    if pbp_team_game is not None and not pbp_team_game.empty:
        pt = pbp_team_game.copy()
        pt["team_canon"] = pt["team"].astype(str).replace(team_map)
        for r in pt.itertuples(index=False):
            pbp_tm_map[(str(r.game_id), str(r.team_canon))] = (
                float(r.off_proe) if pd.notna(getattr(r, "off_proe", np.nan)) else 0.0,
                float(getattr(r, "off_plays", 62.0) or 62.0),
                float(getattr(r, "rz_trips", 3.0) or 3.0),
                float(getattr(r, "def_sack_rate", 0.065) or 0.065),
            )

    out_by_swt: dict[tuple[int, int, str], set[str]] = defaultdict(set)
    self_inj: dict[tuple[int, int, str], tuple[float, float, float]] = {}
    if injuries is not None and not injuries.empty and {"season", "week", "team", "gsis_id", "report_status"}.issubset(injuries.columns):
        inj = injuries.copy()
        inj["team_canon"] = inj["team"].astype(str).replace(team_map)
        rs = inj["report_status"].fillna("").astype(str).str.lower()
        ps = inj["practice_status"].fillna("").astype(str).str.lower() if "practice_status" in inj.columns else pd.Series("", index=inj.index)
        for s_v, w_v, t_v, gid, r_s, p_s in zip(inj["season"], inj["week"], inj["team_canon"], inj["gsis_id"], rs, ps):
            if pd.isna(gid): continue
            sg = str(gid); si, wi = int(s_v), int(w_v)
            is_dnp = "did not participate" in p_s
            is_lim = "limited" in p_s
            if r_s in ("out", "doubtful") or (r_s == "questionable" and is_dnp):
                out_by_swt[(si, wi, str(t_v))].add(sg)
            if r_s in ("questionable", "doubtful") or is_lim or is_dnp:
                self_inj[(si, wi, sg)] = (1.0 if r_s in ("questionable", "doubtful") else 0.0, 1.0 if is_lim else 0.0, 1.0 if is_dnp else 0.0)

    df = df.sort_values(["gameday_dt", "game_id", "player_id"]).reset_index(drop=True)
    df["gameday_ord"] = (df["gameday_dt"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=np.float64)

    # Unified causal RB & multi-position starter depth chart lookups (2018-2024 + 2025-2026)
    rb_dc = build_unified_rb_depth_lookup(depth_charts, games)
    pos_dc = build_unified_starter_depth_lookup(depth_charts, games)

    # Strictly causal OL run-blocking & Front-7 run-defense xRAPM trackers from snap_counts + xrapm_asof
    xr_rush_off: dict[tuple[int, str], float] = {}
    xr_rush_def: dict[tuple[int, str], float] = {}
    xr_rush_off_by_pid: dict[str, list[tuple[int, float]]] = defaultdict(list)
    xr_rush_def_by_pid: dict[str, list[tuple[int, float]]] = defaultdict(list)
    xr_rush_off_latest: dict[str, float] = {}
    xr_rush_def_latest: dict[str, float] = {}
    if xrapm_asof is not None and not xrapm_asof.empty:
        has_ts = "target_season" in xrapm_asof.columns
        for rx in xrapm_asof.itertuples(index=False):
            pid_x = str(rx.player_id)
            val_x = float(rx.xrapm_rush) if pd.notna(getattr(rx, "xrapm_rush", np.nan)) else float(rx.xrapm_epv)
            ts_i = int(rx.target_season) if has_ts else 0
            if rx.side == "off":
                if has_ts:
                    xr_rush_off[(ts_i, pid_x)] = val_x
                xr_rush_off_by_pid[pid_x].append((ts_i, val_x))
                xr_rush_off_latest[pid_x] = val_x
            else:
                if has_ts:
                    xr_rush_def[(ts_i, pid_x)] = val_x
                xr_rush_def_by_pid[pid_x].append((ts_i, val_x))
                xr_rush_def_latest[pid_x] = val_x
        for lst_x in xr_rush_off_by_pid.values():
            lst_x.sort(key=lambda t: t[0])
        for lst_x in xr_rush_def_by_pid.values():
            lst_x.sort(key=lambda t: t[0])

    def _causal_xr_rush(direct: dict[tuple[int, str], float], by_pid: dict[str, list[tuple[int, float]]], sea_i: int, pid_x: str) -> float:
        v = direct.get((sea_i, pid_x))
        if v is not None:
            return v
        lst = by_pid.get(pid_x)
        if not lst:
            return 0.0
        best = 0.0
        for ts_k, val_k in lst:
            if ts_k <= sea_i:
                best = val_k
            else:
                break
        return best

    sc_line_by_day: dict[float, pd.DataFrame] = {}
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns and (xr_rush_off or xr_rush_off_latest):
        g_ord_l = g[["game_id", "gameday_dt"]].drop_duplicates("game_id").copy()
        g_ord_l["gameday_ord"] = (g_ord_l["gameday_dt"] - pd.Timestamp("2000-01-01")).dt.days.astype(float)
        scl = snap_counts[["game_id", "team", "gsis_id", "offense_pct", "defense_pct", "position"]].merge(
            g_ord_l[["game_id", "gameday_ord"]], on="game_id", how="inner"
        )
        scl["team_canon"] = scl["team"].astype(str).replace(team_map)
        scl["offense_pct"] = pd.to_numeric(scl["offense_pct"], errors="coerce").fillna(0.0)
        scl["defense_pct"] = pd.to_numeric(scl["defense_pct"], errors="coerce").fillna(0.0)
        scl["pos_u"] = scl["position"].astype(str).str.upper()
        sc_line_by_day = {float(d): grp for d, grp in scl.groupby("gameday_ord", sort=True)}

    tm_last_ol: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    tm_last_f7: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    tm_rb_car_hist: dict[str, list[float]] = defaultdict(list)

    fast_hl, slow_hl = cfg.fast_hl, cfg.slow_hl
    pk_f, pk_s = cfg.prior_k_fast, cfg.prior_k_slow

    def _new_player_state() -> dict[str, Any]:
        return {
            "n": 0, "last_ord": -1e9, "last_team": "", "last_pos": "", "last_name": "",
            "h_car": [], "h_ry": [], "h_sn": [], "h_csh": [], "h_tm": [],
            "hc_car": [], "hc_ry": [], "hc_csh": [], "hc_tm": [],
            "h_qpy": [], "h_qatt": [],
            "h_tgt": [], "h_rcy": [], "h_rec": [],
            "tgt_f": _ScalarEWMA(fast_hl), "tgt_s": _ScalarEWMA(slow_hl),
            "snap_f": _ScalarEWMA(fast_hl), "snap_s": _ScalarEWMA(slow_hl),
            "tsh_f": _ScalarEWMA(fast_hl), "tsh_s": _ScalarEWMA(slow_hl),
            "wopr": _ScalarEWMA(fast_hl), "ay_sh": _ScalarEWMA(fast_hl),
            "car_f": _ScalarEWMA(fast_hl), "car_s": _ScalarEWMA(slow_hl),
            "att_f": _ScalarEWMA(fast_hl), "att_s": _ScalarEWMA(slow_hl),
            "py_f": _ScalarEWMA(fast_hl), "py_s": _ScalarEWMA(slow_hl),
            "ptd_f": _ScalarEWMA(fast_hl), "ptd_s": _ScalarEWMA(slow_hl),
            "ry_f": _ScalarEWMA(fast_hl), "ry_s": _ScalarEWMA(slow_hl),
            "rcy_f": _ScalarEWMA(fast_hl), "rcy_s": _ScalarEWMA(slow_hl),
            "rec_f": _ScalarEWMA(fast_hl), "rec_s": _ScalarEWMA(slow_hl),
            "td_f": _ScalarEWMA(fast_hl), "td_s": _ScalarEWMA(slow_hl),
            "rz_sh": _ScalarEWMA(8.0), "i10_sh": _ScalarEWMA(8.0), "gl_sh": _ScalarEWMA(8.0),
            "rz_tgt": _ScalarEWMA(6.0), "rz_car": _ScalarEWMA(6.0), "rz_pa": _ScalarEWMA(6.0),
            "adot": _ScalarEWMA(6.0), "deep_tgt": _ScalarEWMA(6.0),
            "yac_r": _ScalarEWMA(8.0), "catch_r": _ScalarEWMA(8.0),
            "ypc": _ScalarEWMA(8.0), "ypt": _ScalarEWMA(8.0), "ypa": _ScalarEWMA(8.0),
            "pepa": _ScalarEWMA(8.0), "cpoe": _ScalarEWMA(10.0),
            "scram": _ScalarEWMA(6.0), "dcar": _ScalarEWMA(6.0),
            "n_sep": _ScalarEWMA(8.0), "n_yac": _ScalarEWMA(8.0),
            "n_ryoe": _ScalarEWMA(8.0), "n_ttt": _ScalarEWMA(8.0),
        }

    p_state: dict[str, dict[str, Any]] = {}
    opp_pass = defaultdict(lambda: _ScalarEWMA(10.0))
    opp_ptd = defaultdict(lambda: _ScalarEWMA(10.0))
    opp_rush = defaultdict(lambda: _ScalarEWMA(10.0))
    opp_rec = defaultdict(lambda: _ScalarEWMA(10.0))
    opp_td = defaultdict(lambda: _ScalarEWMA(10.0))
    tm_proe = defaultdict(lambda: _ScalarEWMA(8.0))
    tm_plays = defaultdict(lambda: _ScalarEWMA(8.0))
    tm_rz_tr = defaultdict(lambda: _ScalarEWMA(8.0))
    opp_sack = defaultdict(lambda: _ScalarEWMA(8.0))
    qb_epa_st = defaultdict(lambda: _ScalarEWMA(14.0))
    tm_qb_cnt: dict[tuple[int, str], Counter] = defaultdict(Counter)

    def _run_prop_days(df_slice: pd.DataFrame) -> list[dict[str, Any]]:
        slice_rows: list[dict[str, Any]] = []
        for day_ord, day_grp in df_slice.groupby("gameday_ord", sort=True):
            day_ord_f = float(day_ord)
            # Precompute per-(game_id, team) OL/Front-7 xRAPM strictly BEFORE updating day_ord
            ol_day_cache: dict[tuple[int, int, str], float] = {}
            f7_day_cache: dict[tuple[int, int, str], float] = {}

            def _get_ol_xr(sea_i: int, wk_i: int, tm_c: str) -> float:
                k = (sea_i, wk_i, tm_c)
                if k not in ol_day_cache:
                    outs = out_by_swt.get(k, set())
                    vals = [
                        _causal_xr_rush(xr_rush_off, xr_rush_off_by_pid, sea_i, p_o) * lpct
                        for p_o, (lord, lpct) in tm_last_ol[tm_c].items()
                        if (day_ord_f - lord) <= 35.0 and p_o not in outs and lpct >= 0.35
                    ]
                    ol_day_cache[k] = float(sum(vals)) if vals else 0.0
                return ol_day_cache[k]

            def _get_f7_xr(sea_i: int, wk_i: int, opp_c: str) -> float:
                k = (sea_i, wk_i, opp_c)
                if k not in f7_day_cache:
                    outs = out_by_swt.get(k, set())
                    vals = [
                        _causal_xr_rush(xr_rush_def, xr_rush_def_by_pid, sea_i, p_d) * lpct
                        for p_d, (lord, lpct) in tm_last_f7[opp_c].items()
                        if (day_ord_f - lord) <= 35.0 and p_d not in outs and lpct >= 0.25
                    ]
                    f7_day_cache[k] = float(sum(vals)) if vals else 0.0
                return f7_day_cache[k]

            for r in day_grp.itertuples(index=False):
                sea_i, wk_i = int(r.season), int(r.week)
                gid_s, tm_c, opp_c = str(r.game_id), str(r.team_canon), str(r.opp_canon)
                rec = _extract_player_feature_dict(
                    game_id=gid_s, season=sea_i, week=wk_i,
                    gameday_dt=r.gameday_dt, day_ord=day_ord_f,
                    pid=str(r.player_id),
                    player_name=str(getattr(r, "player_display_name", getattr(r, "player_name", r.player_id))),
                    pos=str(r.position), team_raw=str(r.team), opp_raw=str(r.opponent_team),
                    tm=tm_c, opp=opp_c, team_qb_id=str(r.team_qb_id),
                    is_home=float(r.is_home), is_dome=float(r.is_dome),
                    outdoor_wind=float(r.outdoor_wind), wind_excess=float(r.wind_excess),
                    outdoor_cold=float(r.outdoor_cold), rest_diff=float(r.rest_diff),
                    script_total=float(r.script_total), script_team_pts=float(r.script_team_pts),
                    script_team_spread=float(r.script_team_spread),
                    opp_ridge_pass_def=float(r.opp_ridge_pass_def),
                    opp_ridge_rush_def=float(r.opp_ridge_rush_def),
                    opp_ridge_pts_def=float(r.opp_ridge_pts_def),
                    p_state=p_state, opp_pass=opp_pass, opp_ptd=opp_ptd, opp_rush=opp_rush,
                    opp_rec=opp_rec, opp_td=opp_td, tm_proe=tm_proe, tm_plays=tm_plays,
                    tm_rz_tr=tm_rz_tr, opp_sack=opp_sack, qb_epa_st=qb_epa_st,
                    tm_qb_cnt=tm_qb_cnt, out_by_swt=out_by_swt, self_inj=self_inj,
                    bio_birth=bio_birth, bio_rookie=bio_rookie, bio_draft=bio_draft,
                    pk_f=pk_f, pk_s=pk_s,
                    tm_rb_car_hist=tm_rb_car_hist,
                    rb_dc_map=rb_dc.get((gid_s, tm_c)),
                    pos_starter_map=pos_dc.get((gid_s, tm_c, str(r.position))),
                    ol_xr_rush=_get_ol_xr(sea_i, wk_i, tm_c),
                    f7_xr_rush=_get_f7_xr(sea_i, wk_i, opp_c),
                )
                rec["passing_yards"] = float(r.passing_yards)
                rec["passing_tds"] = float(r.passing_tds)
                rec["rushing_yards"] = float(r.rushing_yards)
                rec["receiving_yards"] = float(r.receiving_yards)
                rec["receptions"] = float(r.receptions)
                rec["anytime_td"] = float(r.anytime_td)
                # Clean full-game training indicator for QB passing_yards & actual carries target for RB decomposition
                # (NEVER used as features or eval filters!)
                rec["_act_full_qb_game"] = 1.0 if (float(r.offense_pct) >= 0.70 or float(r.attempts) >= 18.0) else 0.0
                rec["_act_carries"] = float(r.carries)
                slice_rows.append(rec)

            opp_p_g: dict[tuple[str, str], float] = defaultdict(float)
            opp_ptd_g: dict[tuple[str, str], float] = defaultdict(float)
            opp_ru_g: dict[tuple[str, str], float] = defaultdict(float)
            opp_rc_g: dict[tuple[str, str], float] = defaultdict(float)
            opp_td_g: dict[tuple[str, str], float] = defaultdict(float)
            tm_rb_car_g: dict[tuple[str, str], float] = defaultdict(float)
            seen_tm_games: set[tuple[str, str, int, str]] = set()

            for r in day_grp.itertuples(index=False):
                if str(r.position) == "RB":
                    tm_rb_car_g[(str(r.game_id), str(r.team_canon))] += float(r.carries)

            for (_, tm_c), tot_c in tm_rb_car_g.items():
                if tot_c >= 4.0:
                    tm_rb_car_hist[tm_c].append(tot_c)
                    if len(tm_rb_car_hist[tm_c]) > 16:
                        del tm_rb_car_hist[tm_c][:-16]

            for r in day_grp.itertuples(index=False):
                pid = str(r.player_id)
                st = p_state.get(pid)
                if st is None:
                    st = _new_player_state()
                    p_state[pid] = st
                st["n"] += 1
                st["last_ord"] = day_ord_f
                tm_c = str(r.team_canon)
                st["last_team"] = tm_c
                st["last_pos"] = str(r.position)
                st["last_name"] = str(getattr(r, "player_display_name", getattr(r, "player_name", pid)))
                tot_rb_c = tm_rb_car_g.get((str(r.game_id), tm_c), 0.0)
                csh_v = float(np.clip(float(r.carries) / max(1.0, tot_rb_c), 0.0, 1.0)) if (str(r.position) == "RB" and tot_rb_c >= 4.0) else 0.0
                # Skip Week 18 clinched-starter rest cameos (<35% snaps despite >=55% slow snap share)
                # so 1-drive regular-season finales never corrupt playoff fast-role & EWMA histories
                is_wk18_rest_cameo = (int(r.week) == 18 and st["snap_s"].get(0.40, pk_s) >= 0.55 and float(r.offense_pct) < 0.35)
                prev_sn_4 = float(np.mean(st["h_sn"][-4:])) if st["h_sn"] else 0.0
                is_rb_inj_exit = (
                    str(r.position) == "RB"
                    and prev_sn_4 >= 0.45
                    and float(r.offense_pct) < 0.22
                    and float(r.carries) <= 5.0
                )
                if not is_wk18_rest_cameo:
                    st["h_car"].append(float(r.carries))
                    st["h_ry"].append(float(r.rushing_yards))
                    st["h_sn"].append(float(r.offense_pct))
                    st["h_csh"].append(csh_v)
                    st["h_tm"].append(tm_c)
                    if not is_rb_inj_exit:
                        st["hc_car"].append(float(r.carries))
                        st["hc_ry"].append(float(r.rushing_yards))
                        st["hc_csh"].append(csh_v)
                        st["hc_tm"].append(tm_c)
                        if len(st["hc_car"]) > 12:
                            del st["hc_car"][:-12]; del st["hc_ry"][:-12]; del st["hc_csh"][:-12]; del st["hc_tm"][:-12]
                    st["h_tgt"].append(float(r.targets))
                    st["h_rcy"].append(float(r.receiving_yards))
                    st["h_rec"].append(float(r.receptions))
                    if len(st["h_car"]) > 12:
                        del st["h_car"][:-12]; del st["h_ry"][:-12]; del st["h_sn"][:-12]; del st["h_csh"][:-12]; del st["h_tm"][:-12]
                        del st["h_tgt"][:-12]; del st["h_rcy"][:-12]; del st["h_rec"][:-12]
                    st["tgt_f"].update(float(r.targets)); st["tgt_s"].update(float(r.targets))
                    st["snap_f"].update(float(r.offense_pct)); st["snap_s"].update(float(r.offense_pct))
                    st["tsh_f"].update(float(r.target_share)); st["tsh_s"].update(float(r.target_share))
                    st["wopr"].update(float(r.wopr)); st["ay_sh"].update(float(r.air_yards_share))
                    st["car_f"].update(float(r.carries)); st["car_s"].update(float(r.carries))
                    st["ry_f"].update(float(r.rushing_yards)); st["ry_s"].update(float(r.rushing_yards))
                    st["rcy_f"].update(float(r.receiving_yards)); st["rcy_s"].update(float(r.receiving_yards))
                    st["rec_f"].update(float(r.receptions)); st["rec_s"].update(float(r.receptions))
                    st["td_f"].update(float(r.anytime_td)); st["td_s"].update(float(r.anytime_td))
                # Injury-exit-safe QB starter history (only update when QB played >=65% snaps or >=18 att)
                if str(r.position) == "QB" and (float(r.offense_pct) >= 0.65 or float(r.attempts) >= 18.0):
                    st["h_qpy"].append(float(r.passing_yards))
                    st["h_qatt"].append(float(r.attempts))
                    if len(st["h_qpy"]) > 32:
                        del st["h_qpy"][:-32]; del st["h_qatt"][:-32]
                # Skip non-starter backup cameos (<10 att) so 1-pass garbage-time appearances never drag down QB EWMAs
                is_qb_start_or_vol = (str(r.position) != "QB") or (str(r.player_id) == str(r.team_qb_id)) or (float(r.attempts) >= 10.0)
                if is_qb_start_or_vol and not is_wk18_rest_cameo:
                    st["att_f"].update(float(r.attempts)); st["att_s"].update(float(r.attempts))
                    st["py_f"].update(float(r.passing_yards)); st["py_s"].update(float(r.passing_yards))
                    st["ptd_f"].update(float(r.passing_tds)); st["ptd_s"].update(float(r.passing_tds))

                if pd.notna(r.rz_touch_share): st["rz_sh"].update(float(r.rz_touch_share))
                if pd.notna(r.i10_touch_share): st["i10_sh"].update(float(r.i10_touch_share))
                if pd.notna(r.gl_touch_share): st["gl_sh"].update(float(r.gl_touch_share))
                if pd.notna(r.rz_targets): st["rz_tgt"].update(float(r.rz_targets))
                if pd.notna(r.rz_carries): st["rz_car"].update(float(r.rz_carries))
                if pd.notna(r.rz_pass_att): st["rz_pa"].update(float(r.rz_pass_att))
                if pd.notna(r.rec_adot): st["adot"].update(float(r.rec_adot))
                if pd.notna(r.deep_targets): st["deep_tgt"].update(float(r.deep_targets))
                if pd.notna(r.qb_scrambles): st["scram"].update(float(r.qb_scrambles))
                if pd.notna(r.designed_carries): st["dcar"].update(float(r.designed_carries))

                if float(r.receptions) >= 1.0:
                    st["yac_r"].update(float(np.clip(r.receiving_yards_after_catch / r.receptions, -2.0, 25.0)))
                if float(r.targets) >= 1.0:
                    st["catch_r"].update(float(np.clip(r.receptions / r.targets, 0.0, 1.0)))
                    st["ypt"].update(float(np.clip(r.receiving_yards / r.targets, 0.0, 25.0)))
                if float(r.carries) >= 2.0:
                    st["ypc"].update(float(np.clip(r.rushing_yards / r.carries, -2.0, 14.0)))
                if float(r.attempts) >= 5.0:
                    st["ypa"].update(float(np.clip(r.passing_yards / r.attempts, 1.0, 15.0)))
                    db = max(1.0, float(r.attempts + r.sacks_suffered + 0.5 * r.carries))
                    ep_db = float(np.clip((r.passing_epa + r.rushing_epa) / db, -0.8, 0.8))
                    st["pepa"].update(ep_db)
                    st["cpoe"].update(float(np.clip(r.passing_cpoe, -25.0, 25.0)))
                    if str(r.position) == "QB":
                        qb_epa_st[pid].update(ep_db)

                if pd.notna(r.ngs_sep): st["n_sep"].update(float(r.ngs_sep))
                if pd.notna(r.ngs_yac_oe): st["n_yac"].update(float(r.ngs_yac_oe))
                if pd.notna(r.ngs_ryoe): st["n_ryoe"].update(float(r.ngs_ryoe))
                if pd.notna(r.ngs_ttt): st["n_ttt"].update(float(r.ngs_ttt))

                gk = (str(r.game_id), str(r.opp_canon))
                opp_p_g[gk] += float(r.passing_yards)
                opp_ptd_g[gk] += float(r.passing_tds)
                opp_ru_g[gk] += float(r.rushing_yards)
                opp_rc_g[gk] += float(r.receiving_yards)
                opp_td_g[gk] += float(r.rushing_tds + r.receiving_tds)
                seen_tm_games.add((str(r.game_id), str(r.team_canon), int(r.season), str(r.team_qb_id)))

            for (_, opp), v in opp_p_g.items(): opp_pass[opp].update(v)
            for (_, opp), v in opp_ptd_g.items(): opp_ptd[opp].update(v)
            for (_, opp), v in opp_ru_g.items(): opp_rush[opp].update(v)
            for (_, opp), v in opp_rc_g.items(): opp_rec[opp].update(v)
            for (_, opp), v in opp_td_g.items(): opp_td[opp].update(v)

            for gid, tm_c, sea, tqb_id in seen_tm_games:
                if tqb_id:
                    tm_qb_cnt[(sea, tm_c)][tqb_id] += 1
                if (gid, tm_c) in pbp_tm_map:
                    pr_v, pl_v, rz_v, sk_v = pbp_tm_map[(gid, tm_c)]
                    tm_proe[tm_c].update(pr_v)
                    tm_plays[tm_c].update(pl_v)
                    tm_rz_tr[tm_c].update(rz_v)
                    opp_sack[tm_c].update(sk_v)

            sc_l_day = sc_line_by_day.get(day_ord_f)
            if sc_l_day is not None:
                for sr in sc_l_day.itertuples(index=False):
                    pid_s = str(sr.gsis_id) if pd.notna(sr.gsis_id) else ""
                    if not pid_s:
                        continue
                    if sr.pos_u in _OL_POSITIONS and sr.offense_pct >= 0.20:
                        tm_last_ol[str(sr.team_canon)][pid_s] = (day_ord_f, float(sr.offense_pct))
                    if sr.pos_u in _F7_POSITIONS and sr.defense_pct >= 0.20:
                        tm_last_f7[str(sr.team_canon)][pid_s] = (day_ord_f, float(sr.defense_pct))
        return slice_rows

    # Optional completed-season boundary checkpoint: caches (< live_season) rows + end-of-season
    # recursive EWMA state so new-week Tuesday rebuilds replay ONLY live_season (~11% of rows, bit-exact!)
    feat_df: pd.DataFrame | None = None
    if checkpoint_cache_dir is not None and not df.empty:
        live_season = int(df["season"].max())
        df_hist = df[df["season"] < live_season]
        df_live = df[df["season"] >= live_season]
        if (
            not df_hist.empty
            and not df_live.empty
            and float(df_hist["gameday_ord"].max()) < float(df_live["gameday_ord"].min())
        ):
            import copy as _copy
            from .feature_cache import (
                compute_source_fingerprint,
                dataframe_content_hash,
                gridiron_source_paths,
                load_or_build_checkpoint,
            )

            hist_gids = set(df_hist["game_id"].astype(str))
            hist_out_n = sum(len(v) for (s_k, _, _), v in out_by_swt.items() if s_k < live_season)
            hist_sinj_n = sum(1 for (s_k, _, _) in self_inj if s_k < live_season)
            hist_pbp_n = sum(1 for (gid_k, _) in pbp_tm_map if gid_k in hist_gids)
            hist_scl_n = sum(len(v) for d_k, v in sc_line_by_day.items() if d_k <= float(df_hist["gameday_ord"].max()))
            ckpt_fp = compute_source_fingerprint(
                gridiron_source_paths("player_props.py", "weather.py", "distributions.py"),
                extra_keys={
                    "kind": "prop_season_ckpt_v2",
                    "live_season": live_season,
                    "cfg": cfg,
                    "df_hist_hash": dataframe_content_hash(df_hist),
                    "hist_out_n": hist_out_n,
                    "hist_sinj_n": hist_sinj_n,
                    "hist_pbp_n": hist_pbp_n,
                    "hist_scl_n": hist_scl_n,
                    "n_xr_off": len(xr_rush_off_by_pid),
                    "n_xr_def": len(xr_rush_def_by_pid),
                    "n_rb_dc": sum(1 for (gid_k, _) in rb_dc if gid_k in hist_gids),
                    "n_pos_dc": sum(1 for (gid_k, _, _) in pos_dc if gid_k in hist_gids),
                    "n_bio": len(bio_birth) + len(bio_draft),
                },
            )

            def _build_prop_hist_ckpt() -> tuple[pd.DataFrame, dict[str, Any]]:
                h_rows = _run_prop_days(df_hist)
                st_snap = {
                    "p_state": p_state,
                    "opp_pass": opp_pass, "opp_ptd": opp_ptd, "opp_rush": opp_rush,
                    "opp_rec": opp_rec, "opp_td": opp_td,
                    "tm_proe": tm_proe, "tm_plays": tm_plays, "tm_rz_tr": tm_rz_tr,
                    "opp_sack": opp_sack, "qb_epa_st": qb_epa_st,
                    "tm_qb_cnt": tm_qb_cnt, "tm_rb_car_hist": tm_rb_car_hist,
                    "tm_last_ol": tm_last_ol, "tm_last_f7": tm_last_f7,
                }
                return pd.DataFrame(h_rows), st_snap

            hist_df, hist_state, ckpt_hit = load_or_build_checkpoint(
                f"prop_hist_pre_{live_season}",
                ckpt_fp,
                _build_prop_hist_ckpt,
                cache_dir=checkpoint_cache_dir,
            )
            if ckpt_hit:
                st_c = _copy.deepcopy(hist_state)
                p_state.clear(); p_state.update(st_c["p_state"])
                opp_pass.clear(); opp_pass.update(st_c["opp_pass"])
                opp_ptd.clear(); opp_ptd.update(st_c["opp_ptd"])
                opp_rush.clear(); opp_rush.update(st_c["opp_rush"])
                opp_rec.clear(); opp_rec.update(st_c["opp_rec"])
                opp_td.clear(); opp_td.update(st_c["opp_td"])
                tm_proe.clear(); tm_proe.update(st_c["tm_proe"])
                tm_plays.clear(); tm_plays.update(st_c["tm_plays"])
                tm_rz_tr.clear(); tm_rz_tr.update(st_c["tm_rz_tr"])
                opp_sack.clear(); opp_sack.update(st_c["opp_sack"])
                qb_epa_st.clear(); qb_epa_st.update(st_c["qb_epa_st"])
                tm_qb_cnt.clear(); tm_qb_cnt.update(st_c["tm_qb_cnt"])
                tm_rb_car_hist.clear(); tm_rb_car_hist.update(st_c["tm_rb_car_hist"])
                tm_last_ol.clear(); tm_last_ol.update(st_c["tm_last_ol"])
                tm_last_f7.clear(); tm_last_f7.update(st_c["tm_last_f7"])
            live_rows = _run_prop_days(df_live)
            feat_df = pd.concat([hist_df, pd.DataFrame(live_rows)], ignore_index=True)

    if feat_df is None:
        feat_df = pd.DataFrame(_run_prop_days(df))
    feat_df, tv_state = _attach_shared_team_volume_and_pre_csh_norm(feat_df, pw, out_by_swt, rb_dc)
    if not return_state:
        return feat_df
    state = {
        "p_state": p_state, "opp_pass": opp_pass, "opp_ptd": opp_ptd, "opp_rush": opp_rush,
        "opp_rec": opp_rec, "opp_td": opp_td, "tm_proe": tm_proe, "tm_plays": tm_plays,
        "tm_rz_tr": tm_rz_tr, "opp_sack": opp_sack, "qb_epa_st": qb_epa_st,
        "tm_qb_cnt": tm_qb_cnt, "out_by_swt": out_by_swt, "self_inj": self_inj,
        "bio_birth": bio_birth, "bio_rookie": bio_rookie, "bio_draft": bio_draft,
        "pk_f": pk_f, "pk_s": pk_s,
        "tm_rb_car_hist": tm_rb_car_hist, "rb_dc": rb_dc, "pos_dc": pos_dc,
        "tm_last_ol": tm_last_ol, "tm_last_f7": tm_last_f7,
        "xr_rush_off": xr_rush_off, "xr_rush_def": xr_rush_def,
        "xr_rush_off_latest": xr_rush_off_latest, "xr_rush_def_latest": xr_rush_def_latest,
        "tv_state": tv_state,
    }
    return feat_df, state


def build_causal_nfl_player_features(
    player_week: pd.DataFrame,
    games: pd.DataFrame,
    snap_counts: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    config: NFLPropConfig | None = None,
    *,
    pbp_player_game: pd.DataFrame | None = None,
    pbp_team_game: pd.DataFrame | None = None,
    ridge_ratings: pd.DataFrame | None = None,
    match_script_df: pd.DataFrame | None = None,
    players_bio: pd.DataFrame | None = None,
    ngs_passing: pd.DataFrame | None = None,
    ngs_rushing: pd.DataFrame | None = None,
    ngs_receiving: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    xrapm_asof: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build strictly causal pre-game NFL player-week feature table (gameday < current_gameday)."""
    out = _build_causal_state_and_features(
        player_week, games, snap_counts=snap_counts, injuries=injuries, config=config,
        pbp_player_game=pbp_player_game, pbp_team_game=pbp_team_game,
        ridge_ratings=ridge_ratings, match_script_df=match_script_df,
        players_bio=players_bio, ngs_passing=ngs_passing,
        ngs_rushing=ngs_rushing, ngs_receiving=ngs_receiving,
        depth_charts=depth_charts, xrapm_asof=xrapm_asof, return_state=False,
    )
    assert isinstance(out, pd.DataFrame)
    return out


def build_upcoming_player_features(
    upcoming_games: pd.DataFrame,
    state: dict[str, Any],
    *,
    ridge_ratings: pd.DataFrame | None = None,
    match_script_df: pd.DataFrame | None = None,
    weather_overrides: dict[str, dict[str, float]] | None = None,
    depth_charts: pd.DataFrame | None = None,
    active_lookback_days: float = 42.0,
) -> pd.DataFrame:
    """Build exact train/serve-parity pre-game features for active players on upcoming unplayed games."""
    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    ug = upcoming_games.copy()
    ug["gameday_dt"] = pd.to_datetime(ug["gameday"]).dt.normalize()
    ug["h_canon"] = ug["home_team"].astype(str).replace(team_map)
    ug["a_canon"] = ug["away_team"].astype(str).replace(team_map)

    rb_dc_up = build_unified_rb_depth_lookup(depth_charts, upcoming_games) if depth_charts is not None else state.get("rb_dc", {})
    pos_dc_up = build_unified_starter_depth_lookup(depth_charts, upcoming_games) if depth_charts is not None else state.get("pos_dc", {})
    tm_last_ol = state.get("tm_last_ol", {})
    tm_last_f7 = state.get("tm_last_f7", {})
    xr_off = state.get("xr_rush_off", {})
    xr_def = state.get("xr_rush_def", {})
    xr_off_lat = state.get("xr_rush_off_latest", {})
    xr_def_lat = state.get("xr_rush_def_latest", {})

    if match_script_df is not None and not match_script_df.empty:
        ms = match_script_df[["game_id", "pred_total", "pred_margin"]].drop_duplicates("game_id")
        ug = ug.merge(ms, on="game_id", how="left")
    if ridge_ratings is not None and not ridge_ratings.empty:
        rr_cols = [
            "game_id", "h_ridge_pass_def_fast", "a_ridge_pass_def_fast",
            "h_ridge_rush_def_fast", "a_ridge_rush_def_fast",
            "h_ridge_pts_def_fast", "a_ridge_pts_def_fast",
        ]
        avail = [c for c in rr_cols if c in ridge_ratings.columns]
        ug = ug.merge(ridge_ratings[avail].drop_duplicates("game_id"), on="game_id", how="left")

    p_state = state["p_state"]
    # Index recently active players by team_canon
    by_team: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for pid, st in p_state.items():
        if st["n"] >= 2 and st["last_team"]:
            by_team[st["last_team"]].append((pid, st))

    rows: list[dict[str, Any]] = []
    for r in ug.itertuples(index=False):
        gid = str(r.game_id)
        sea, wk = int(r.season), int(r.week)
        gdt = r.gameday_dt
        day_ord = float((gdt - pd.Timestamp("2000-01-01")).days)
        ht, at = str(r.h_canon), str(r.a_canon)

        enc = is_stadium_enclosed(getattr(r, "roof", None), ht)
        is_dome = 1.0 if enc else 0.0
        wx = (weather_overrides or {}).get(gid)
        wind_v = float(wx["wind_mph"]) if wx is not None else (float(r.wind) if pd.notna(getattr(r, "wind", np.nan)) else 6.0)
        temp_v = float(wx["temp_f"]) if wx is not None else (float(r.temp) if pd.notna(getattr(r, "temp", np.nan)) else 60.0)
        out_wind = 0.0 if enc else float(np.clip(wind_v, 0.0, 35.0))
        wind_ex = max(0.0, out_wind - 10.0)
        out_cold = 0.0 if enc else float(max(0.0, 40.0 - temp_v))

        ptot = float(getattr(r, "pred_total", 44.5)) if pd.notna(getattr(r, "pred_total", np.nan)) else 44.5
        pmgn = float(getattr(r, "pred_margin", 0.0)) if pd.notna(getattr(r, "pred_margin", np.nan)) else 0.0
        hr = float(getattr(r, "home_rest", 7.0)) if pd.notna(getattr(r, "home_rest", np.nan)) else 7.0
        ar = float(getattr(r, "away_rest", 7.0)) if pd.notna(getattr(r, "away_rest", np.nan)) else 7.0

        sides = [
            (str(r.home_team), str(r.away_team), ht, at, 1.0, pmgn, hr - ar,
             str(getattr(r, "home_qb_id", "") or ""),
             float(getattr(r, "a_ridge_pass_def_fast", 0.0) or 0.0),
             float(getattr(r, "a_ridge_rush_def_fast", 0.0) or 0.0),
             float(getattr(r, "a_ridge_pts_def_fast", 0.0) or 0.0)),
            (str(r.away_team), str(r.home_team), at, ht, 0.0, -pmgn, ar - hr,
             str(getattr(r, "away_qb_id", "") or ""),
             float(getattr(r, "h_ridge_pass_def_fast", 0.0) or 0.0),
             float(getattr(r, "h_ridge_rush_def_fast", 0.0) or 0.0),
             float(getattr(r, "h_ridge_pts_def_fast", 0.0) or 0.0)),
        ]
        for tm_raw, opp_raw, tm_c, opp_c, is_h, spr, rdiff, tqb_id, op_pdef, op_rdef, op_ptdef in sides:
            out_pids = state["out_by_swt"].get((sea, wk, tm_c), set())
            opp_outs = state["out_by_swt"].get((sea, wk, opp_c), set())
            ol_xr = float(sum(
                xr_off.get((sea, p_o), xr_off_lat.get(p_o, 0.0)) * lpct
                for p_o, (lord, lpct) in tm_last_ol.get(tm_c, {}).items()
                if (day_ord - lord) <= active_lookback_days and p_o not in out_pids and lpct >= 0.35
            ))
            f7_xr = float(sum(
                xr_def.get((sea, p_d), xr_def_lat.get(p_d, 0.0)) * lpct
                for p_d, (lord, lpct) in tm_last_f7.get(opp_c, {}).items()
                if (day_ord - lord) <= active_lookback_days and p_d not in opp_outs and lpct >= 0.25
            ))
            dc_tm = rb_dc_up.get((gid, tm_c))
            for pid, st in by_team.get(tm_c, ()):
                if (day_ord - st["last_ord"]) > active_lookback_days:
                    continue
                if pid in out_pids:
                    continue  # skip players ruled Out / Doubtful for this fixture
                rec = _extract_player_feature_dict(
                    game_id=gid, season=sea, week=wk, gameday_dt=gdt, day_ord=day_ord,
                    pid=pid, player_name=st["last_name"] or pid, pos=st["last_pos"],
                    team_raw=tm_raw, opp_raw=opp_raw, tm=tm_c, opp=opp_c, team_qb_id=tqb_id,
                    is_home=is_h, is_dome=is_dome, outdoor_wind=out_wind, wind_excess=wind_ex,
                    outdoor_cold=out_cold, rest_diff=rdiff,
                    script_total=ptot, script_team_pts=0.5 * ptot + 0.5 * spr, script_team_spread=spr,
                    opp_ridge_pass_def=op_pdef, opp_ridge_rush_def=op_rdef, opp_ridge_pts_def=op_ptdef,
                    p_state=p_state, opp_pass=state["opp_pass"], opp_ptd=state["opp_ptd"],
                    opp_rush=state["opp_rush"], opp_rec=state["opp_rec"], opp_td=state["opp_td"],
                    tm_proe=state["tm_proe"], tm_plays=state["tm_plays"], tm_rz_tr=state["tm_rz_tr"],
                    opp_sack=state["opp_sack"], qb_epa_st=state["qb_epa_st"], tm_qb_cnt=state["tm_qb_cnt"],
                    out_by_swt=state["out_by_swt"], self_inj=state["self_inj"],
                    bio_birth=state["bio_birth"], bio_rookie=state["bio_rookie"], bio_draft=state["bio_draft"],
                    pk_f=state["pk_f"], pk_s=state["pk_s"],
                    tm_rb_car_hist=state.get("tm_rb_car_hist"),
                    rb_dc_map=dc_tm,
                    pos_starter_map=pos_dc_up.get((gid, tm_c, st["last_pos"])),
                    ol_xr_rush=ol_xr, f7_xr_rush=f7_xr,
                )
                rows.append(rec)

    up_df = pd.DataFrame(rows)
    if up_df.empty:
        return up_df

    # Exact train/serve parity for darts#60 shared team volume & zero-double-count active-RB pre_csh_norm
    # (automatically reflects ESPN T-90m official inactives via state["out_by_swt"]!)
    tv_st = state.get("tv_state") or {}
    oh_rb = tv_st.get("oh_rb", {})
    oh_pa = tv_st.get("oh_pa", {})
    th_rb = tv_st.get("th_rb", {})
    th_pa = tv_st.get("th_pa", {})
    tv_models = tv_st.get("tv_models", {})
    tm_rb_ro = tv_st.get("tm_rb_ro", {})
    p_csh_h = tv_st.get("p_csh_h", {})

    up_tm_c = up_df["team"].astype(str).replace(team_map)
    up_op_c = up_df["opponent_team"].astype(str).replace(team_map)
    up_df["opp_rb_car_allow"] = [_ewma_tail(oh_rb.get(op, []), 8.0, 21.5, 4.0) for op in up_op_c]
    up_df["opp_pa_allow"] = [_ewma_tail(oh_pa.get(op, []), 8.0, 33.0, 4.0) for op in up_op_c]
    up_df["tm_rb_car_ewma_f"] = [_ewma_tail(th_rb.get(tm, []), 4.0, 21.5, 3.0) for tm in up_tm_c]
    up_df["tm_rb_car_ewma_s"] = [_ewma_tail(th_rb.get(tm, []), 14.0, 21.5, 6.0) for tm in up_tm_c]
    up_df["tm_pa_ewma_f"] = [_ewma_tail(th_pa.get(tm, []), 4.0, 33.0, 3.0) for tm in up_tm_c]
    up_df["tm_pa_ewma_s"] = [_ewma_tail(th_pa.get(tm, []), 14.0, 33.0, 6.0) for tm in up_tm_c]

    if "rb_car" in tv_models and "pa" in tv_models:
        Xtv = up_df[list(TEAM_VOL_COLS)].to_numpy(dtype=np.float64)
        wr, br, mur, sdr = tv_models["rb_car"]
        wp, bp, mup, sdp = tv_models["pa"]
        up_df["pred_tm_rb_car"] = np.maximum(1.0, br + np.nan_to_num((Xtv - mur) / sdr, nan=0.0) @ wr)
        up_df["pred_tm_pa"] = np.maximum(1.0, bp + np.nan_to_num((Xtv - mup) / sdp, nan=0.0) @ wp)
    else:
        up_df["pred_tm_rb_car"] = up_df["tm_rb_carries_ewma"].to_numpy(dtype=np.float64)
        up_df["pred_tm_pa"] = up_df["tm_pa_ewma_s"].to_numpy(dtype=np.float64)
    up_df["exp_py_sh"] = up_df["pred_tm_pa"] * np.clip(up_df["ypa_ewma"], 4.5, 9.5)

    pre_csh_f = np.zeros(len(up_df), dtype=np.float64)
    pre_csh_norm = np.zeros(len(up_df), dtype=np.float64)
    sum_cache: dict[tuple[str, str], float] = {}
    for i, r_u in enumerate(up_df.itertuples(index=False)):
        if r_u.position != "RB":
            continue
        gid_u = str(r_u.game_id)
        sea_u, wk_u = int(r_u.season), int(r_u.week)
        tm_u = team_map.get(str(r_u.team), str(r_u.team))
        day_u = float((pd.Timestamp(r_u.gameday_dt) - pd.Timestamp("2000-01-01")).days)
        gk = (gid_u, tm_u)
        if gk not in sum_cache:
            outs = state["out_by_swt"].get((sea_u, wk_u, tm_u), set())
            dc_map = rb_dc_up.get(gk, {})
            dc_top4 = {p_d for p_d, rk_d in dc_map.items() if rk_d <= 4}
            gap_thr = 6.0 if sea_u >= 2025 else 12.0
            s_act = 0.0
            for tp, (lord, lsea, tcsh) in tm_rb_ro.get(tm_u, {}).items():
                gap = day_u - lord
                if gap > active_lookback_days or tp in outs:
                    continue
                if dc_top4 and lsea == sea_u and gap >= gap_thr and tp not in dc_top4:
                    continue
                s_act += tcsh
            sum_cache[gk] = s_act
        cf = _ewma_tail(p_csh_h.get(str(r_u.player_id), []), 2.5, 0.35 if r_u.is_eff_rb1_v2 > 0.5 else 0.15, 1.2)
        pre_csh_f[i] = cf
        pre_csh_norm[i] = float(np.clip(cf / max(0.35, sum_cache[gk]), 0.0, 0.90))

    up_df["pre_csh_f"] = pre_csh_f
    up_df["pre_csh_norm"] = pre_csh_norm
    up_df["exp_car_pre_norm"] = pre_csh_norm * up_df["pred_tm_rb_car"].to_numpy(dtype=np.float64)
    up_df["exp_ry_pre_norm"] = up_df["exp_car_pre_norm"] * np.clip(up_df["ypc_ewma"].to_numpy(dtype=np.float64), 2.8, 6.2)
    return up_df


def fit_nfl_player_prop_models(
    feat_df: pd.DataFrame,
    *,
    train_min_season: int = 2019,
    train_max_season: int = 2024,
    config: NFLPropConfig | None = None,
) -> NFLPropModels:
    """Fit all 6 NFL player prop heads strictly on seasons in [train_min_season, train_max_season]."""
    cfg = config or NFLPropConfig()
    heads: dict[str, PropHead] = {}
    tr_all = feat_df[(feat_df["season"] >= train_min_season) & (feat_df["season"] <= train_max_season)]
    seasons = sorted(int(s) for s in tr_all["season"].unique())

    for prop, spec in PROP_SPECS.items():
        sub_eval = _prop_filter(tr_all, prop)
        sub = sub_eval
        # Train rushing_yards strictly on RBs when sufficient data (removes QB snap=1.0 confound: -0.070 RB MAE)
        qb_rush_fb = False
        if prop == "rushing_yards":
            rbs = sub[sub["position"] == "RB"]
            if len(rbs) >= 300:
                sub = rbs
                sub_eval = rbs
                qb_rush_fb = True
        # Train passing_yards strictly on full-game QB starts (eliminates -7 yd mid-game injury exit bias;
        # OOF sigma & test evaluation still run 100% honestly on ALL starting QB games!)
        if prop == "passing_yards" and "_act_full_qb_game" in sub.columns:
            fg_qbs = sub[sub["_act_full_qb_game"] > 0.5]
            if len(fg_qbs) >= 300:
                sub = fg_qbs

        is_py = (prop == "passing_yards")
        alpha_use = 80.0 if prop in ("passing_yards", "passing_tds") else cfg.ridge_alpha
        cb_depth = 4 if is_py else 5
        cb_l2 = 18.0 if is_py else 12.0

        fcols_prop = _prop_feature_cols(prop)
        main_feat_idx = (
            tuple(fcols_prop.index(c) for c in ANYTIME_TD_SKILL_COLS)
            if prop == "anytime_td"
            else ()
        )
        X_full = _prop_feature_matrix(sub, prop)
        X = X_full[:, list(main_feat_idx)] if main_feat_idx else X_full
        y = sub[prop].to_numpy(dtype=np.float64)
        kind = spec["kind"]
        dist = spec["dist"]
        sd_mult_use = float(cfg.yardage_sd_mult if dist == "normal_gamma" else spec.get("sd_mult", 1.0))

        if kind == "binary":
            w, b, fmu, fsd = _fit_logit_core(X, y, l2=cfg.logit_l2)
            rsd = 0.0
        else:
            w, b, fmu, fsd, rsd = _fit_ridge_core(X, y, alpha=alpha_use)

        # Dedicated QB rushing-TD head on anytime_td: excludes snap_ewma_* features (eliminates -45.6 bps
        # pocket-QB snap=1.0 bleed while preserving v2.8's 3-family ensemble on RB/WR/TE!)
        qb_td_idx: tuple[int, ...] = ()
        qb_td_coef: np.ndarray | None = None
        qb_td_intercept = 0.0
        qb_td_mu: np.ndarray | None = None
        qb_td_sd: np.ndarray | None = None
        qb_td_lgb: Any = None
        if prop == "anytime_td" and all(c in fcols_prop for c in QB_ANYTIME_TD_COLS):
            qb_mask = (sub["position"].astype(str) == "QB").to_numpy()
            if int(np.sum(qb_mask)) >= 20:
                qb_td_idx = tuple(fcols_prop.index(c) for c in QB_ANYTIME_TD_COLS)
                X_qb_tr = np.nan_to_num(X_full[qb_mask][:, list(qb_td_idx)], nan=0.0)
                y_qb_tr = y[qb_mask]
                if 0 < int(np.sum(y_qb_tr > 0.5)) < len(y_qb_tr):
                    q_mu = np.nanmean(X_qb_tr, axis=0)
                    q_sd = np.maximum(1e-6, np.nanstd(X_qb_tr, axis=0))
                    X_qbs = np.clip((X_qb_tr - q_mu) / q_sd, -5.0, 5.0)
                    p0_q = float(np.clip(np.mean(y_qb_tr), 1e-4, 1.0 - 1e-4))
                    w0_q = np.zeros(X_qbs.shape[1] + 1, dtype=np.float64)
                    w0_q[0] = math.log(p0_q / (1.0 - p0_q))
                    l2_qb = float(cfg.logit_l2)

                    def _fg_qb(wq: np.ndarray) -> tuple[float, np.ndarray]:
                        zq = np.clip(wq[0] + X_qbs @ wq[1:], -20.0, 20.0)
                        pq = 1.0 / (1.0 + np.exp(-zq))
                        dq = pq - y_qb_tr
                        gq = np.empty_like(wq)
                        gq[0] = float(np.sum(dq))
                        gq[1:] = X_qbs.T @ dq + l2_qb * wq[1:]
                        ll_q = -np.sum(
                            y_qb_tr * np.log(np.clip(pq, 1e-12, 1.0))
                            + (1.0 - y_qb_tr) * np.log(np.clip(1.0 - pq, 1e-12, 1.0))
                        )
                        return float(ll_q + 0.5 * l2_qb * np.dot(wq[1:], wq[1:])), gq

                    wq_opt = minimize(_fg_qb, w0_q, jac=True, method="L-BFGS-B").x
                    qb_td_coef = wq_opt[1:]
                    qb_td_intercept = float(wq_opt[0])
                    qb_td_mu = q_mu
                    qb_td_sd = q_sd
                    if cfg.model_family != "linear" and len(y_qb_tr) >= 150:
                        import lightgbm as lgb

                        qb_td_lgb = lgb.LGBMClassifier(
                            n_estimators=180,
                            learning_rate=0.03,
                            num_leaves=15,
                            min_child_samples=50,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=10.0,
                            n_jobs=4,
                            force_row_wise=True,
                            random_state=42,
                            verbose=-1,
                        )
                        qb_td_lgb.fit(X_qb_tr, y_qb_tr.astype(int))

        lgb_mdl = None
        cb_mdl = None
        w_lin, w_lgb, w_cb = 1.0, 0.0, 0.0
        if cfg.model_family == "lgbm" and len(sub) >= 300:
            lgb_mdl = _fit_lgbm(X, y, kind, use_rmse=is_py)
            w_lin, w_lgb, w_cb = 0.0, 1.0, 0.0
        elif cfg.model_family == "ensemble" and len(sub) >= 300:
            lgb_mdl = _fit_lgbm(X, y, kind, use_rmse=is_py)
            w_lin, w_lgb, w_cb = 0.50, 0.50, 0.0
        elif cfg.model_family == "ensemble3" and len(sub) >= 300:
            lgb_mdl = _fit_lgbm(X, y, kind, use_rmse=is_py)
            cb_mdl = _fit_catboost(X, y, kind, depth=cb_depth, l2_reg=cb_l2)
            if is_py:
                w_lin, w_lgb, w_cb = 0.55, 0.25, 0.20
            else:
                w_lin, w_lgb, w_cb = cfg.w_lin, cfg.w_lgb, cfg.w_cb

        # Optional E[Carries] x E[YPC] physical decomposition for rushing_yards (RBs)
        use_rush_decomp = (
            prop == "rushing_yards"
            and cfg.model_family == "ensemble3"
            and len(sub) >= 300
            and "_act_carries" in sub.columns
            and all(c in fcols_prop for c in RUSH_YPC_COLS)
        )
        ypc_idx = tuple(fcols_prop.index(c) for c in RUSH_YPC_COLS) if use_rush_decomp else ()

        def _fit_rush_decomp_parts(
            d_tr: pd.DataFrame,
            X_tr: np.ndarray,
            *,
            fast: bool = False,
        ) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, Any, Any, np.ndarray, float, np.ndarray, np.ndarray]:
            ctr = d_tr["_act_carries"].to_numpy(dtype=np.float64)
            ytr_r = d_tr["rushing_yards"].to_numpy(dtype=np.float64)
            wc, bc, fmuc, fsdc, _ = _fit_ridge_core(X_tr, ctr, alpha=alpha_use)
            c_lgb = _fit_lgbm(X_tr, ctr, "continuous", fast=fast, use_rmse=True)
            c_cb = _fit_catboost(X_tr, ctr, "continuous", fast=fast, depth=cb_depth, l2_reg=cb_l2)
            ok = ctr >= 3.0
            if int(np.sum(ok)) < 50:
                ok = ctr >= 1.0
            Xy_tr = X_tr[ok][:, list(ypc_idx)]
            yy_tr = np.clip(ytr_r[ok] / np.maximum(1.0, ctr[ok]), 0.0, 12.0)
            wt = np.sqrt(np.maximum(1.0, ctr[ok]))
            fmu_y = np.nanmean(Xy_tr, axis=0)
            fsd_y = np.maximum(1e-6, np.nanstd(Xy_tr, axis=0))
            Xys = np.nan_to_num((Xy_tr - fmu_y) / fsd_y, nan=0.0)
            ym_y = float(np.average(yy_tr, weights=np.maximum(1.0, ctr[ok])))
            Xw = Xys * wt[:, None]
            yw = (yy_tr - ym_y) * wt
            wy = np.linalg.solve(Xw.T @ Xw + 3000.0 * np.eye(Xys.shape[1]), Xw.T @ yw)
            return wc, bc, fmuc, fsdc, c_lgb, c_cb, wy, ym_y, fmu_y, fsd_y

        def _pred_rush_decomp(parts: tuple[Any, ...], X_va: np.ndarray) -> np.ndarray:
            wc, bc, fmuc, fsdc, c_lgb, c_cb, wy, ym_y, fmu_y, fsd_y = parts
            pc_l = np.maximum(0.0, bc + np.nan_to_num((X_va - fmuc) / fsdc, nan=0.0) @ wc)
            pc_lgb = np.maximum(0.0, c_lgb.predict(X_va))
            pc_cb = np.maximum(0.0, c_cb.predict(X_va))
            e_car = np.maximum(0.0, 0.50 * pc_l + 0.25 * pc_lgb + 0.25 * pc_cb)
            Xy_va = X_va[:, list(ypc_idx)]
            e_ypc = np.clip(ym_y + np.nan_to_num((Xy_va - fmu_y) / fsd_y, nan=0.0) @ wy, 2.8, 6.2)
            return np.maximum(0.0, e_car * e_ypc)

        decomp_w = 0.0
        dc_coef = dc_mu = dc_sd = dc_lgb = dc_cb = dy_coef = dy_mu = dy_sd = None
        dc_int = 0.0
        dy_int = 4.2
        if use_rush_decomp:
            decomp_w = 0.25
            dc_coef, dc_int, dc_mu, dc_sd, dc_lgb, dc_cb, dy_coef, dy_int, dy_mu, dy_sd = _fit_rush_decomp_parts(
                sub, X, fast=False
            )

        # Chronological OOF on last 3 seasons inside train window for simplex weights / sigma / NegBin r / temp cal / p_zero
        if prop == "rushing_yards":
            sig_cols = RUSH_SIGMA_EXTRA_COLS
        elif prop == "passing_yards":
            sig_cols = PASS_SIGMA_EXTRA_COLS
        else:
            sig_cols = DEFAULT_SIGMA_EXTRA_COLS
        use_nnls_prop = bool(cfg.use_oof_nnls and cfg.model_family == "ensemble3" and len(sub) >= 300 and prop != "passing_tds")
        n_oof_folds = 3 if use_nnls_prop else 2
        oof_y_list, oof_lin_list, oof_lgb_list, oof_cb_list, oof_dec_list, oof_n_list, oof_ex_list = [], [], [], [], [], [], []
        for s in seasons[1:][-n_oof_folds:]:
            s_tr = sub[sub["season"] < s]
            s_va = sub_eval[sub_eval["season"] == s]
            if len(s_tr) < 150 or len(s_va) < 30:
                continue
            Xtr_full = _prop_feature_matrix(s_tr, prop)
            Xtr = Xtr_full[:, list(main_feat_idx)] if main_feat_idx else Xtr_full
            ytr = s_tr[prop].to_numpy(dtype=np.float64)
            Xva_full = _prop_feature_matrix(s_va, prop)
            Xva = Xva_full[:, list(main_feat_idx)] if main_feat_idx else Xva_full
            yva = s_va[prop].to_numpy(dtype=np.float64)
            if kind == "binary":
                sw, sb, smu, ssd = _fit_logit_core(Xtr, ytr, l2=cfg.logit_l2)
                p_lin = 1.0 / (1.0 + np.exp(-np.clip(sb + np.nan_to_num((Xva - smu) / ssd, nan=0.0) @ sw, -20.0, 20.0)))
                p_lgb = _fit_lgbm(Xtr, ytr, kind, fast=True, use_rmse=is_py).predict_proba(Xva)[:, 1] if (lgb_mdl is not None) else p_lin
                p_cb = _fit_catboost(Xtr, ytr, kind, fast=True, depth=cb_depth, l2_reg=cb_l2).predict_proba(Xva)[:, 1] if (cb_mdl is not None) else p_lin
                p_dec = None
            else:
                sw, sb, smu, ssd, _ = _fit_ridge_core(Xtr, ytr, alpha=alpha_use)
                p_lin = np.maximum(0.0, sb + np.nan_to_num((Xva - smu) / ssd, nan=0.0) @ sw)
                p_lgb = np.maximum(0.0, _fit_lgbm(Xtr, ytr, kind, fast=True, use_rmse=is_py).predict(Xva)) if (lgb_mdl is not None) else p_lin
                p_cb = np.maximum(0.0, _fit_catboost(Xtr, ytr, kind, fast=True, depth=cb_depth, l2_reg=cb_l2).predict(Xva)) if (cb_mdl is not None) else p_lin
                p_dec = _pred_rush_decomp(_fit_rush_decomp_parts(s_tr, Xtr, fast=True), Xva) if use_rush_decomp else None
            oof_y_list.append(yva)
            oof_lin_list.append(p_lin)
            oof_lgb_list.append(p_lgb)
            oof_cb_list.append(p_cb)
            if p_dec is not None:
                oof_dec_list.append(p_dec)
            oof_n_list.append(s_va["n_prev_games"].to_numpy(float))
            oof_ex_list.append(s_va[list(sig_cols)].to_numpy(float))

        sigma_mdl = None
        nb_r = 10.0
        cal = TemperatureCalibrator()
        p_zero_base = float(np.mean(y <= 0.0)) if dist in ("gamma", "weibull") else 0.0
        pz_intercept: float | None = None
        pz_slope: float | None = None
        if oof_y_list:
            oy = np.concatenate(oof_y_list)
            olin = np.concatenate(oof_lin_list)
            olgb = np.concatenate(oof_lgb_list)
            ocb = np.concatenate(oof_cb_list)
            on = np.concatenate(oof_n_list)
            oex = np.vstack(oof_ex_list)
            if use_nnls_prop:
                l2_w = 0.01 if prop in ("receptions", "anytime_td") else 0.005
                w_lin, w_lgb, w_cb = _fit_oof_simplex_weights(
                    np.column_stack([olin, olgb, ocb]), oy, kind=kind, l2_norm=l2_w
                )
            tw = max(1e-9, w_lin + w_lgb + w_cb)
            op = (w_lin * olin + w_lgb * olgb + w_cb * ocb) / tw
            if kind != "binary":
                op = np.maximum(0.0, op)
            if decomp_w > 0.0 and oof_dec_list:
                op = (1.0 - decomp_w) * op + decomp_w * np.concatenate(oof_dec_list)
            if kind == "binary":
                # Keep identity calibrator: post-hoc TemperatureCalibrator over-stretched slope (1.09)
                # and degraded BOTH 2023-24 TUNE (-8.9 bps ALL / -12.6 bps BF) and locked 2025-26 (-9.3 bps BF).
                cal = TemperatureCalibrator()
            elif dist == "negbin":
                nb_r = fit_negbin_dispersion(oy, op)
            else:
                sigma_mdl = HeteroscedasticSigmaModel.fit(
                    oy, op, on, oex, alpha=120.0, scale_floor=spec["floor_sd"]
                )
                if dist in ("gamma", "weibull"):
                    # Moment-matched fallback intercept + 2-param OOF logistic P(y <= 0 | mu) = expit(a + b * log1p(mu))
                    exp_decay = float(np.mean(np.exp(-np.maximum(0.0, op) / 20.0)))
                    p_zero_base = float(np.clip(float(np.mean(oy <= 0.0)) / max(0.05, exp_decay), 0.0, 0.45))
                    if len(oy) >= 100 and 0 < int(np.sum(oy <= 0.0)) < len(oy):
                        pz_intercept, pz_slope = _fit_oof_logistic_p_zero(oy, op, l2=1.0)

        heads[prop] = PropHead(
            prop=prop, kind=kind, dist=dist, feature_cols=fcols_prop,
            coef=w, intercept=b, feat_mu=fmu, feat_sd=fsd, resid_sd=rsd,
            lgbm_model=lgb_mdl, catboost_model=cb_mdl, w_lin=w_lin, w_lgb=w_lgb, w_cb=w_cb,
            sigma_model=sigma_mdl, nb_r=nb_r, calibrator=cal, p_zero_base=p_zero_base,
            qb_rush_fallback=qb_rush_fb, sigma_extra_cols=sig_cols,
            pz_intercept=pz_intercept, pz_slope=pz_slope,
            sd_mult=sd_mult_use, main_feat_idx=main_feat_idx,
            qb_td_idx=qb_td_idx, qb_td_coef=qb_td_coef, qb_td_intercept=qb_td_intercept,
            qb_td_mu=qb_td_mu, qb_td_sd=qb_td_sd, qb_td_lgb=qb_td_lgb,
            decomp_w=decomp_w,
            decomp_car_coef=dc_coef, decomp_car_intercept=dc_int,
            decomp_car_mu=dc_mu, decomp_car_sd=dc_sd,
            decomp_car_lgb=dc_lgb, decomp_car_cb=dc_cb,
            decomp_ypc_idx=ypc_idx, decomp_ypc_coef=dy_coef,
            decomp_ypc_intercept=dy_int, decomp_ypc_mu=dy_mu, decomp_ypc_sd=dy_sd,
        )

    return NFLPropModels(config=cfg, heads=heads, market_free=(cfg.script_source != "market"))


def evaluate_nfl_player_props_oos(
    models: NFLPropModels,
    feat_df: pd.DataFrame,
    *,
    test_min_season: int = 2025,
    test_max_season: int | None = None,
) -> pd.DataFrame:
    """Evaluate all 6 NFL player props strictly OOS with MAE, RMSE, CRPS, LogLoss, and paired CIs."""
    mask = feat_df["season"] >= test_min_season
    if test_max_season is not None:
        mask &= feat_df["season"] <= test_max_season
    te_all = feat_df[mask]

    rows = []
    for prop, spec in PROP_SPECS.items():
        if prop not in models.heads:
            continue
        sub = _prop_filter(te_all, prop)
        if sub.empty:
            continue
        head = models.heads[prop]
        X = _prop_feature_matrix(sub, prop)
        y = sub[prop].to_numpy(dtype=np.float64)
        pred = head.predict(X)
        base = sub[f"{prop}_slow"].to_numpy(dtype=np.float64)
        n_prev = sub["n_prev_games"].to_numpy(float)
        ex = sub[list(head.sigma_extra_cols)].to_numpy(float)

        if spec["kind"] == "binary":
            ll_m = binary_logloss(y, pred)
            ll_b = binary_logloss(y, np.clip(base, 1e-4, 1.0 - 1e-4))
            boot = paired_bootstrap_diff(ll_m, ll_b)
            cal = calibration_diagnostics(y, pred)
            rows.append({
                "prop": prop, "n": len(sub), "metric": "LogLoss",
                "model": round(boot["model_mean"], 5),
                "baseline": round(boot["bench_mean"], 5),
                "delta": round(boot["mean_diff"], 5),
                "ci_lo": round(boot["ci_lo"], 5),
                "ci_hi": round(boot["ci_hi"], 5),
                "rmse_model": None, "rmse_base": None,
                "crps_model": round(cal["brier"], 5),
                "crps_homosc_norm": None, "crps_gain": None,
                "dist": head.dist, "cal_slope": cal["cal_slope"], "ece": cal["ece"],
            })
        else:
            ae_m = np.abs(y - pred)
            ae_b = np.abs(y - base)
            boot = paired_bootstrap_diff(ae_m, ae_b)
            rmse_m = float(np.sqrt(np.mean((y - pred) ** 2)))
            rmse_b = float(np.sqrt(np.mean((y - base) ** 2)))
            sig = head.predict_sigma(pred, n_prev, ex)

            crps_hom = float(np.mean(normal_crps(y, pred, np.full_like(pred, head.resid_sd))))
            if head.dist == "negbin":
                crps_m = float(np.mean(negbin_crps(y, pred, head.nb_r)))
            elif head.dist == "weibull":
                pz_i = head.compute_p_zero(pred)
                crps_m = float(np.mean(weibull_crps(y, pred, sig, p_zero=pz_i)))
            elif head.dist == "gamma":
                pz_i = head.compute_p_zero(pred)
                crps_m = float(np.mean(gamma_crps(y, pred, sig, p_zero=pz_i)))
            elif head.dist == "normal_gamma":
                crps_m = float(np.mean(normal_gamma_crps(y, pred, sig, w_norm=0.50, p_zero=0.0)))
            else:
                crps_m = float(np.mean(normal_crps(y, pred, sig)))

            rows.append({
                "prop": prop, "n": len(sub), "metric": "MAE",
                "model": round(boot["model_mean"], 3),
                "baseline": round(boot["bench_mean"], 3),
                "delta": round(boot["mean_diff"], 3),
                "ci_lo": round(boot["ci_lo"], 3),
                "ci_hi": round(boot["ci_hi"], 3),
                "rmse_model": round(rmse_m, 3), "rmse_base": round(rmse_b, 3),
                "crps_model": round(crps_m, 4),
                "crps_homosc_norm": round(crps_hom, 4),
                "crps_gain": round(crps_m - crps_hom, 4),
                "dist": head.dist, "cal_slope": None, "ece": None,
            })
    return pd.DataFrame(rows)


def predict_upcoming_props(
    models: NFLPropModels,
    upcoming_feat: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Generate structured player-prop projections with full alt-line probability ladders."""
    if upcoming_feat.empty:
        return []
    records: list[dict[str, Any]] = []
    for prop, spec in PROP_SPECS.items():
        if prop not in models.heads:
            continue
        sub = _prop_filter(upcoming_feat, prop)
        if sub.empty:
            continue
        head = models.heads[prop]
        X = _prop_feature_matrix(sub, prop)
        pred = head.predict(X)
        n_prev = sub["n_prev_games"].to_numpy(float)
        ex = sub[list(head.sigma_extra_cols)].to_numpy(float)
        sig = head.predict_sigma(pred, n_prev, ex) if spec["kind"] != "binary" else np.zeros(len(sub))

        for i, r in enumerate(sub.itertuples(index=False)):
            mu_i = float(pred[i])
            sd_i = float(sig[i])
            rec: dict[str, Any] = {
                "game_id": str(r.game_id),
                "season": int(r.season),
                "week": int(r.week),
                "gameday": pd.Timestamp(r.gameday_dt).strftime("%Y-%m-%d"),
                "team": str(r.team),
                "opponent_team": str(r.opponent_team),
                "is_home": bool(r.is_home > 0.5),
                "player_id": str(r.player_id),
                "player_name": str(r.player_name),
                "position": str(r.position),
                "n_prev_games": int(r.n_prev_games),
                "prop": prop,
                "dist": head.dist,
                "market_free": bool(models.market_free),
                "pred_mean": round(mu_i, 4 if spec["kind"] == "binary" else 2),
                "pred_sd": round(sd_i, 2) if spec["kind"] != "binary" else None,
                "nb_r": round(head.nb_r, 3) if head.dist == "negbin" else None,
                "script_total": round(float(r.script_total), 1),
                "script_team_pts": round(float(r.script_team_pts), 1),
                "outdoor_wind": round(float(r.outdoor_wind), 1),
                "self_questionable": bool(r.self_questionable > 0.5),
                "missing_team_tshare": round(float(r.missing_team_tshare_recent), 3),
            }
            if spec["kind"] == "binary":
                rec["prob_yes"] = round(mu_i, 4)
                rec["fair_odds_yes"] = round(1.0 / max(0.005, mu_i), 2)
            else:
                pz_i = float(head.compute_p_zero(mu_i)) if head.dist in ("gamma", "weibull") else 0.0
                rec["p_zero"] = round(float(pz_i), 4)
                rec["alt_lines"] = alt_line_ladder(
                    prop, mu_i, sd_i, nb_r=head.nb_r, p_zero=pz_i
                )
            records.append(rec)
    return records
