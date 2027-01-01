"""Strictly causal NFL Match Model v5 (Margin, Total, Moneyline, Spread Cover, Over/Under).

Champion market-free physics architecture verified on 2021-2024 expanding walk-forward
(cutting Moneyline LogLoss by -0.0118 vs v1 to 0.6245, calibration slope 1.014, Margin MAE 10.039):
- Two-horizon opponent-adjusted Ridge Margin, Points, and Non-Garbage EPA/play (``ratings.py``).
- Two-horizon Quarterback EPA/dropback with backup/rookie cold-start prior (``-0.09``),
  season-primary-QB tracking, ``qb_drop_diff`` replacement shock, and ``wk18_rest_diff``
  clinched-seed starter-rest physics.
- Strictly causal 22-Man Bayesian ``xRAPM`` non-QB starter injury-replacement differential
  (``xrapm_nonqb_missing_diff`` — strictly orthogonal to ``qb_epa_diff`` / ``qb_drop_diff``).
- Orientation symmetry by construction: 12 strictly anti-symmetric Margin features (zero intercept,
  RMS-scaled) and 11 strictly symmetric Total features.
- Huber-robust Total Points regression (resistant to shootout outliers), anti-symmetric Ridge
  Margin regression, and a 65/35 logit blend of Direct Anti-Symmetric Logistic + 7-point
  Gauss-Hermite Student-t (``df=18``) integrating epistemic rating + QB + Week 18 uncertainty.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student_t
from sklearn.linear_model import HuberRegressor

from .distributions import (
    HeteroscedasticSigmaModel,
    gh_integrated_win_prob,
    student_t_over_prob,
)
from .evaluation import american_to_decimal, binary_logloss, devig_power_pair, paired_bootstrap_diff
from .ratings import RidgeRatingConfig, build_causal_ridge_team_ratings
from .simulator import compute_causal_playoff_leverage
from .weather import is_stadium_enclosed, simulate_forecast_parity_weather

# 12 strictly anti-symmetric Margin features (swapping H<->A negates every feature!)
MARGIN_FEATS: tuple[str, ...] = (
    "is_home_adv",
    "ridge_mgn_pure_slow",
    "epa_net_fast",
    "epa_net_slow",
    "qb_epa_diff",
    "qb_drop_diff",
    "backup_qb_diff",
    "wk18_rest_diff",
    "stakes_diff",
    "rest_diff",
    "post_bye_diff",
    "xrapm_nonqb_missing_diff",
)

# Strictly odd (anti-symmetric) Bottom-Up 22-Man Active Roster features blended smoothly in Weeks 1-6
BU_MARGIN_FEATS: tuple[str, ...] = (
    "is_home_adv",
    "bu_qb_diff",
    "bu_nonqb_diff",
    "qb_epa_diff",
    "qb_drop_diff",
    "backup_qb_diff",
    "rest_diff",
    "post_bye_diff",
    "wk18_rest_diff",
)

_BU_OFF_POS: frozenset[str] = frozenset({"QB", "RB", "FB", "WR", "TE", "T", "OT", "LT", "RT", "G", "OG", "LG", "RG", "C", "OL"})
_BU_DEF_POS: frozenset[str] = frozenset({
    "DE", "LDE", "RDE", "EDGE", "DT", "LDT", "RDT", "NT", "DL",
    "LB", "ILB", "LILB", "RILB", "MLB", "OLB", "LOLB", "ROLB", "WLB", "SLB",
    "CB", "LCB", "RCB", "NB", "DB", "S", "SAF", "FS", "SS",
})

# 16 strictly symmetric Total features (swapping H<->A leaves every feature invariant!)
TOTAL_FEATS: tuple[str, ...] = (
    "ridge_total_slow",
    "ridge_total_fast",
    "ridge_rush_tot_slow",
    "ridge_pass_tot_slow",
    "ridge_exp_tot_fast",
    "epa_total_slow",
    "epa_total_fast",
    "qb_epa_sum",
    "qb_drop_sum",
    "is_dome",
    "outdoor_wind",
    "wind_excess",
    "outdoor_cold",
    "outdoor_precip",
    "wind_cold_int",
    "div_game",
)

TOTAL_WEATHER_FEATS: frozenset[str] = frozenset({
    "is_dome",
    "outdoor_wind",
    "wind_excess",
    "outdoor_cold",
    "outdoor_precip",
    "wind_cold_int",
})

SIGMA_MGN_EXTRA: tuple[str, ...] = ("ridge_epistemic_sd", "qb_unc_sum", "outdoor_wind", "div_game", "is_wk18")
SIGMA_TOT_EXTRA: tuple[str, ...] = ("ridge_epistemic_sd", "qb_unc_sum", "outdoor_wind", "is_dome", "is_wk18")
MLE_EP_FEATS: tuple[str, ...] = ("ridge_epistemic_sd", "qb_unc_sum")


@dataclass
class EpistemicVarianceMLE:
    """OOF Student-t MLE variance model decomposing total variance = al_var + ep_var(ep_feats).

    Strictly non-negative epistemic variance weights guarantee monotonic predictive SD growth
    with rating & QB epistemic uncertainty (fixing log-abs-residual Ridge inversion).
    """

    base_al_var: float
    ep_weights: np.ndarray
    ep_scales: np.ndarray
    df_t: float
    al_floor_sd: float = 8.0
    ep_cap_var: float = 49.0

    @classmethod
    def fit(
        cls,
        residuals: np.ndarray,
        ep_matrix: np.ndarray,
        *,
        df_t: float = 18.0,
        al_floor_sd: float = 8.0,
        l2_prior: float = 2.0,
    ) -> "EpistemicVarianceMLE":
        res = np.asarray(residuals, dtype=np.float64)
        Z = np.maximum(0.0, np.nan_to_num(np.asarray(ep_matrix, dtype=np.float64), nan=0.0))
        z_sc = np.maximum(1e-3, np.nanstd(Z, axis=0))
        Zn = Z / z_sc
        t_fac = math.sqrt(max(1.0, df_t - 2.0) / df_t)
        init_var = float(np.clip(np.var(res) * 0.85, al_floor_sd ** 2, 400.0))

        def _nll(th: np.ndarray) -> float:
            base_v = math.exp(float(np.clip(th[0], math.log(al_floor_sd ** 2), 6.2)))
            w_pos = np.log1p(np.exp(np.clip(th[1:], -10.0, 10.0)))
            tot_v = base_v + (Zn ** 2) @ w_pos
            sc = np.sqrt(tot_v) * t_fac
            nll = -float(np.sum(student_t.logpdf(res / sc, df=df_t) - np.log(sc)))
            pen = l2_prior * float(np.sum((th[1:] + 1.0) ** 2))
            return nll + pen

        x0 = np.array([math.log(init_var)] + [-1.0] * Z.shape[1], dtype=np.float64)
        opt = minimize(_nll, x0, method="BFGS")
        th_hat = opt.x if np.all(np.isfinite(opt.x)) else x0
        base_v = math.exp(float(np.clip(th_hat[0], math.log(al_floor_sd ** 2), 6.2)))
        w_pos = np.log1p(np.exp(np.clip(th_hat[1:], -10.0, 10.0)))
        return cls(
            base_al_var=base_v,
            ep_weights=w_pos,
            ep_scales=z_sc,
            df_t=df_t,
            al_floor_sd=al_floor_sd,
        )

    def predict_parts(self, ep_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z = np.maximum(0.0, np.nan_to_num(np.asarray(ep_matrix, dtype=np.float64), nan=0.0))
        Zn = Z / self.ep_scales
        ep_v = np.clip((Zn ** 2) @ self.ep_weights, 0.25, self.ep_cap_var)
        al_sd = np.full(len(Z), math.sqrt(max(self.al_floor_sd ** 2, self.base_al_var)), dtype=np.float64)
        ep_sd = np.sqrt(ep_v)
        tot_sd = np.sqrt(al_sd ** 2 + ep_sd ** 2)
        return al_sd, ep_sd, tot_sd


@dataclass
class WeightedHuberTotalModel:
    """Recency-weighted + feature-specific L2 Huber Total regressor (v10).

    Exposes ``.coef_``, ``.intercept_``, and ``.predict(Xts)`` for drop-in compatibility with
    ``sklearn.linear_model.HuberRegressor`` while supporting causal ``lg_tot_90d`` offset prediction.
    """

    coef_: np.ndarray
    intercept_: float
    use_lg_offset: bool = True

    def predict(self, Xts: np.ndarray, lg_tot_90d: np.ndarray | None = None) -> np.ndarray:
        pred = self.intercept_ + np.asarray(Xts, dtype=np.float64) @ self.coef_
        if lg_tot_90d is not None:
            return np.asarray(lg_tot_90d, dtype=np.float64) + pred
        return pred


@dataclass(frozen=True)
class NFLMatchConfig:
    ridge_alpha_mgn: float = 180.0
    logit_l2_ml: float = 40.0
    ml_logit_weight: float = 0.65      # 65% Direct Anti-Symmetric Logistic + 35% GH Student-t
    huber_alpha_tot: float = 15.0      # Legacy fallback param (v10 uses tot_l2_base / tot_l2_wx)
    huber_epsilon: float = 1.35
    tot_season_hl: float = 2.0         # v10 Totals recency decay half-life (seasons)
    tot_l2_base: float = 180.0         # v10 Totals L2 penalty on non-weather features
    tot_l2_wx: float = 20.0            # v10 Totals lighter L2 penalty on weather features (cuts High-Wind bias -0.39 -> -0.05)
    tot_huber_delta: float = 14.0      # v10 Huber loss threshold in points
    tot_use_lg_offset: bool = True     # v10 Causal 90-day league scoring offset (lg_tot_90d)
    tot_line_sd_mult: float = 2.0      # v10 OOS line-calibration SD multiplier for Over/Under (-125.7 bps dLL)
    ats_line_sd_mult: float = 2.2      # v10 OOS line-calibration SD multiplier for Spread Cover (-108.3 bps dLL)
    t_df_mgn: float = 18.0
    t_df_tot: float = 100.0            # Gaussian Totals (CLT over ~12-16 drives/game; -36 bps locked 25-26 vs df=14!)
    qb_cold_prior_epa: float = -0.09
    bu_w_max: float = 0.40             # W1-6 Sigmoid Bottom-Up 22-Man Roster blend (verified 6/6 seasons 2021-2026!)
    bu_w_mid: float = 5.0
    rating_config: RidgeRatingConfig = field(
        default_factory=lambda: RidgeRatingConfig(
            fast_hl_days=49.0,
            slow_hl_days=300.0,
            offseason_decay_fast=0.35,
            offseason_decay_slow=0.75,
            l2_margin_fast=6.0,
            l2_margin_slow=10.0,
            l2_od_fast=8.0,
            l2_od_slow=12.0,
        )
    )


@dataclass
class NFLMatchModel:
    config: NFLMatchConfig
    mgn_coef: np.ndarray
    mgn_sd: np.ndarray
    mgn_resid_sd: float
    ml_logit_coef: np.ndarray
    tot_huber: WeightedHuberTotalModel | HuberRegressor
    tot_mu: np.ndarray
    tot_sd: np.ndarray
    tot_resid_sd: float
    sigma_mgn_model: HeteroscedasticSigmaModel | None = None
    sigma_tot_model: HeteroscedasticSigmaModel | None = None
    bu_mgn_coef: np.ndarray | None = None
    bu_mgn_sd: np.ndarray | None = None
    bu_logit_coef: np.ndarray | None = None
    mgn_var_mle: EpistemicVarianceMLE | None = None
    tot_var_mle: EpistemicVarianceMLE | None = None

    def predict_components(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return pred_margin, pred_total, sigmas, and exact orientation-symmetric home_win_prob."""
        Xm = df[list(MARGIN_FEATS)].to_numpy(dtype=np.float64)
        Xms = np.nan_to_num(Xm / self.mgn_sd, nan=0.0)
        pmgn = Xms @ self.mgn_coef

        Xt = df[list(TOTAL_FEATS)].to_numpy(dtype=np.float64)
        Xts = np.nan_to_num((Xt - self.tot_mu) / self.tot_sd, nan=0.0)
        if isinstance(self.tot_huber, WeightedHuberTotalModel):
            if self.tot_huber.use_lg_offset and "lg_tot_90d" in df.columns:
                lg_off = np.nan_to_num(df["lg_tot_90d"].to_numpy(dtype=np.float64), nan=44.5)
            else:
                lg_off = np.full(len(df), 44.5, dtype=np.float64)
            ptot = self.tot_huber.predict(Xts, lg_tot_90d=lg_off)
        else:
            ptot = self.tot_huber.predict(Xts)

        n_eff_min = np.minimum(
            df["h_n_eff"].to_numpy(dtype=np.float64),
            df["a_n_eff"].to_numpy(dtype=np.float64),
        )
        if self.mgn_var_mle is not None:
            ep_mat = df[list(MLE_EP_FEATS)].to_numpy(dtype=np.float64)
            al_mgn_sd, ep_sd, tot_mgn_sd = self.mgn_var_mle.predict_parts(ep_mat)
        else:
            ep_sd = np.clip(
                0.35 * df["ridge_epistemic_sd"].to_numpy(dtype=np.float64)
                + 0.90 * df["qb_unc_sum"].to_numpy(dtype=np.float64),
                0.8,
                6.5,
            )
            if self.sigma_mgn_model is not None:
                ex_m = df[list(SIGMA_MGN_EXTRA)].to_numpy(dtype=np.float64)
                tot_mgn_sd = self.sigma_mgn_model.predict(np.abs(pmgn), n_eff_min, ex_m)
            else:
                tot_mgn_sd = np.full(len(df), self.mgn_resid_sd, dtype=np.float64)
            al_mgn_sd = np.sqrt(np.maximum(64.0, tot_mgn_sd ** 2 - ep_sd ** 2))

        p_gh = gh_integrated_win_prob(pmgn, al_mgn_sd, ep_sd, df=self.config.t_df_mgn, line=0.0)
        p_log = np.clip(expit(np.clip(Xms @ self.ml_logit_coef, -20.0, 20.0)), 0.005, 0.995)
        wl = self.config.ml_logit_weight
        p_wp = np.clip(expit(wl * logit(p_log) + (1.0 - wl) * logit(p_gh)), 0.005, 0.995)

        # Match Model v6+: Smooth W1-6 Sigmoid Bottom-Up 22-Man Active Roster Blend (strictly anti-symmetric!)
        pmgn_bu = None
        wb = np.zeros(len(df), dtype=np.float64)
        if (
            self.bu_mgn_coef is not None
            and self.bu_mgn_sd is not None
            and self.bu_logit_coef is not None
            and self.config.bu_w_max > 0.0
            and set(BU_MARGIN_FEATS).issubset(df.columns)
            and "week" in df.columns
        ):
            Xbu = df[list(BU_MARGIN_FEATS)].to_numpy(dtype=np.float64)
            has_bu = (np.abs(df["bu_nonqb_diff"].to_numpy(dtype=np.float64)) > 1e-9) | (np.abs(df["bu_qb_diff"].to_numpy(dtype=np.float64)) > 1e-9)
            if np.any(has_bu):
                Xbu_s = np.nan_to_num(Xbu / self.bu_mgn_sd, nan=0.0)
                pmgn_bu = Xbu_s @ self.bu_mgn_coef
                p_gh_bu = gh_integrated_win_prob(pmgn_bu, al_mgn_sd, ep_sd, df=self.config.t_df_mgn, line=0.0)
                p_log_bu = np.clip(expit(np.clip(Xbu_s @ self.bu_logit_coef, -20.0, 20.0)), 0.005, 0.995)
                p_wp_bu = np.clip(expit(wl * logit(p_log_bu) + (1.0 - wl) * logit(p_gh_bu)), 0.005, 0.995)
                wk_arr = np.clip(pd.to_numeric(df["week"], errors="coerce").fillna(10.0).to_numpy(dtype=np.float64), 1.0, 18.0)
                wb = np.where(has_bu, self.config.bu_w_max / (1.0 + np.exp((wk_arr - self.config.bu_w_mid) / 1.0)), 0.0)
                pmgn = (1.0 - wb) * pmgn + wb * pmgn_bu
                p_wp = np.clip((1.0 - wb) * p_wp + wb * p_wp_bu, 0.005, 0.995)

        if self.tot_var_mle is not None:
            ep_mat = df[list(MLE_EP_FEATS)].to_numpy(dtype=np.float64)
            _, _, tot_sd = self.tot_var_mle.predict_parts(ep_mat)
        elif self.sigma_tot_model is not None:
            ex_t = df[list(SIGMA_TOT_EXTRA)].to_numpy(dtype=np.float64)
            tot_sd = self.sigma_tot_model.predict(ptot, n_eff_min, ex_t)
        else:
            tot_sd = np.full(len(df), self.tot_resid_sd, dtype=np.float64)

        return {
            "pred_total": ptot,
            "pred_margin": pmgn,
            "margin_sigma": tot_mgn_sd,
            "margin_aleat_sigma": al_mgn_sd,
            "margin_epist_sigma": ep_sd,
            "total_sigma": tot_sd,
            "home_win_prob_gh": p_gh,
            "home_win_prob_logit": p_log,
            "home_win_prob": p_wp,
        }

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        comp = self.predict_components(df)
        return comp["pred_total"], comp["pred_margin"]

    def predict_cover_prob(
        self,
        df: pd.DataFrame,
        spread_line: np.ndarray | float,
        *,
        sd_mult: float | None = None,
    ) -> np.ndarray:
        """P(home_score - away_score > spread_line) under GH-integrated Student-t with OOS line-calibration SD."""
        comp = self.predict_components(df)
        mult = max(0.1, float(self.config.ats_line_sd_mult if sd_mult is None else sd_mult))
        sl = np.broadcast_to(np.asarray(spread_line, dtype=np.float64), len(df))
        out = np.empty(len(df), dtype=np.float64)
        for i in range(len(df)):
            out[i] = float(
                gh_integrated_win_prob(
                    comp["pred_margin"][i : i + 1],
                    comp["margin_aleat_sigma"][i : i + 1] * mult,
                    comp["margin_epist_sigma"][i : i + 1] * mult,
                    df=self.config.t_df_mgn,
                    line=float(sl[i]),
                )[0]
            )
        return out

    def predict_over_prob(
        self,
        df: pd.DataFrame,
        total_line: np.ndarray | float,
        *,
        sd_mult: float | None = None,
    ) -> np.ndarray:
        """P(home_score + away_score > total_line) under heteroscedastic Student-t with OOS line-calibration SD."""
        comp = self.predict_components(df)
        mult = max(0.1, float(self.config.tot_line_sd_mult if sd_mult is None else sd_mult))
        tl = np.broadcast_to(np.asarray(total_line, dtype=np.float64), len(df))
        out = np.empty(len(df), dtype=np.float64)
        for i in range(len(df)):
            out[i] = float(
                student_t_over_prob(
                    comp["pred_total"][i],
                    comp["total_sigma"][i] * mult,
                    float(tl[i]),
                    df=self.config.t_df_tot,
                )
            )
        return out


def _ewma_fast(
    vals: list[float] | list[tuple[float, float]],
    hl: float,
    prior: float,
    k: float,
    *,
    cur_day: float | None = None,
    hl_days: float = 0.0,
) -> float:
    if not vals:
        return prior
    n = min(len(vals), 48)
    tail = vals[-n:]
    if isinstance(tail[0], tuple):
        days = np.asarray([t[0] for t in tail], dtype=np.float64)
        arr = np.asarray([t[1] for t in tail], dtype=np.float64)
    else:
        days = None
        arr = np.asarray(tail, dtype=np.float64)
    w = np.power(0.5, np.arange(n - 1, -1, -1, dtype=np.float64) / hl)
    if days is not None and cur_day is not None and hl_days > 0.0:
        w = w * np.power(0.5, np.maximum(0.0, float(cur_day) - days) / hl_days)
    return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))


def build_nfl_match_features(
    games: pd.DataFrame,
    player_week: pd.DataFrame | None = None,
    pbp_team_game: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    *,
    snap_counts: pd.DataFrame | None = None,
    xrapm_asof: pd.DataFrame | None = None,
    depth_charts: pd.DataFrame | None = None,
    forecast_weather: pd.DataFrame | None = None,
    players_bio: pd.DataFrame | None = None,
    ridge_ratings: pd.DataFrame | None = None,
    min_season: int = 2018,
    include_upcoming: bool = False,
    config: NFLMatchConfig | None = None,
    checkpoint_cache_dir: str | Any | None = None,
) -> pd.DataFrame:
    """Build strictly causal pre-game NFL match features (gameday < current_gameday).

    Zero market inputs enter any model feature column. Vegas closing lines/odds are retained
    strictly as offline benchmark columns. When ``forecast_weather`` (Open-Meteo
    ``historical_forecast`` cache) is supplied, 2021+ games use honest pre-game forecast
    wind/temp (eliminating 45-83% nflverse missingness) and pre-2021 games apply
    ``sportweather`` forecast-parity decay.
    """
    cfg = config or NFLMatchConfig()
    g = games.copy()
    g["season"] = pd.to_numeric(g["season"], errors="coerce")
    g = g[g["season"] >= min_season].copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"]).dt.normalize()
    g = g[g["gameday_dt"].notna()].copy()
    if not include_upcoming:
        g = g[g["home_score"].notna() & g["away_score"].notna()].copy()
    g = g.sort_values(["gameday_dt", "game_id"]).reset_index(drop=True)

    if forecast_weather is not None and not forecast_weather.empty:
        fc_cols = ["game_id", "fc_temp_f", "fc_wind_mph"] + (["fc_precip_mm"] if "fc_precip_mm" in forecast_weather.columns else [])
        fc_sub = forecast_weather[fc_cols].drop_duplicates("game_id")
        g = g.merge(fc_sub, on="game_id", how="left")
        pre21 = g["season"] < 2021
        if pre21.any():
            t_col = pd.to_numeric(g.loc[pre21, "temp"], errors="coerce").to_numpy(dtype=np.float64) if "temp" in g.columns else np.full(int(pre21.sum()), np.nan)
            w_col = pd.to_numeric(g.loc[pre21, "wind"], errors="coerce").to_numpy(dtype=np.float64) if "wind" in g.columns else np.full(int(pre21.sum()), np.nan)
            t_sim, w_sim = simulate_forecast_parity_weather(t_col, w_col, lead_days=1.5, seed=42, add_noise=False)
            g.loc[pre21, "fc_temp_f"] = t_sim
            g.loc[pre21, "fc_wind_mph"] = w_sim
        if "temp" in g.columns:
            g["temp"] = g["fc_temp_f"].fillna(pd.to_numeric(g["temp"], errors="coerce"))
        else:
            g["temp"] = g["fc_temp_f"]
        if "wind" in g.columns:
            g["wind"] = g["fc_wind_mph"].fillna(pd.to_numeric(g["wind"], errors="coerce"))
        else:
            g["wind"] = g["fc_wind_mph"]
    if "fc_precip_mm" not in g.columns:
        g["fc_precip_mm"] = pd.to_numeric(g["precip_mm"], errors="coerce").fillna(0.0) if "precip_mm" in g.columns else 0.0
    else:
        g["fc_precip_mm"] = pd.to_numeric(g["fc_precip_mm"], errors="coerce").fillna(0.0)

    team_map = {"OAK": "LV", "SD": "LAC", "STL": "LA"}
    g["h_canon"] = g["home_team"].astype(str).replace(team_map)
    g["a_canon"] = g["away_team"].astype(str).replace(team_map)

    if ridge_ratings is not None and not ridge_ratings.empty:
        rr = ridge_ratings
    else:
        rr = build_causal_ridge_team_ratings(
            games, pbp_team_game=pbp_team_game, min_season=min_season, config=cfg.rating_config
        )
    g = g.merge(rr, on="game_id", how="left")

    reg_max_wk: dict[int, int] = {}
    if "game_type" in g.columns:
        reg_sub = g[g["game_type"].astype(str).str.upper() == "REG"]
        if not reg_sub.empty:
            reg_max_wk = {int(k): int(v) for k, v in reg_sub.groupby("season")["week"].max().items()}

    # Pre-index QB per-game EPA/dropback (updated strictly AFTER gameday completes!)
    qb_stats: dict[tuple[str, str], float] = {}
    if player_week is not None and not player_week.empty and "game_id" in player_week.columns:
        pw = player_week.copy()
        for col in ("passing_epa", "rushing_epa", "attempts", "sacks_suffered", "carries"):
            pw[col] = pd.to_numeric(pw[col], errors="coerce").fillna(0.0) if col in pw.columns else 0.0
        qbs = pw[(pw["position"] == "QB") & (pw["attempts"] + pw["sacks_suffered"] >= 5)]
        for r in qbs[["game_id", "player_id", "passing_epa", "rushing_epa", "attempts", "sacks_suffered", "carries"]].itertuples(index=False):
            db = max(1.0, float(r.attempts + r.sacks_suffered + 0.5 * r.carries))
            qb_stats[(str(r.game_id), str(r.player_id))] = float(np.clip((r.passing_epa + r.rushing_epa) / db, -0.8, 0.8))

    # Devig Vegas closing moneyline for offline benchmark only
    h_dec = american_to_decimal(g["home_moneyline"].to_numpy(dtype=np.float64)) if "home_moneyline" in g.columns else np.full(len(g), np.nan)
    a_dec = american_to_decimal(g["away_moneyline"].to_numpy(dtype=np.float64)) if "away_moneyline" in g.columns else np.full(len(g), np.nan)
    g["vegas_home_wp"] = devig_power_pair(h_dec, a_dec)
    g["home_ml_dec"] = h_dec
    g["away_ml_dec"] = a_dec
    g["home_spread_dec"] = american_to_decimal(g["home_spread_odds"].to_numpy(dtype=np.float64)) if "home_spread_odds" in g.columns else np.full(len(g), np.nan)
    g["away_spread_dec"] = american_to_decimal(g["away_spread_odds"].to_numpy(dtype=np.float64)) if "away_spread_odds" in g.columns else np.full(len(g), np.nan)
    g["over_dec"] = american_to_decimal(g["over_odds"].to_numpy(dtype=np.float64)) if "over_odds" in g.columns else np.full(len(g), np.nan)
    g["under_dec"] = american_to_decimal(g["under_odds"].to_numpy(dtype=np.float64)) if "under_odds" in g.columns else np.full(len(g), np.nan)
    g["gameday_ord"] = (g["gameday_dt"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy(dtype=np.float64)

    qb_epa_hist: dict[str, list[tuple[float, float]]] = defaultdict(list)
    tm_qb_counts: dict[tuple[int, str], Counter] = defaultdict(Counter)
    tm_qb_recent: dict[tuple[int, str], list[str]] = defaultdict(list)
    tm_wk1_qb: dict[tuple[int, str], str] = {}
    tm_wins: dict[tuple[int, str], float] = defaultdict(float)
    tm_games: dict[tuple[int, str], int] = defaultdict(int)

    # Strictly causal 22-man xRAPM non-QB starter injury & prior-season QB strength trackers
    # (NEVER fall back to future target_season > sea!)
    has_xrapm = xrapm_asof is not None and not xrapm_asof.empty
    xr_off_by_pid: dict[str, list[tuple[int, float]]] = defaultdict(list)
    xr_def_by_pid: dict[str, list[tuple[int, float]]] = defaultdict(list)
    xr_epv_off: dict[tuple[int, str], tuple[float, str]] = {}
    xr_epv_def: dict[tuple[int, str], float] = {}
    if has_xrapm:
        assert xrapm_asof is not None
        has_ts = "target_season" in xrapm_asof.columns
        has_epv = "xrapm_epv" in xrapm_asof.columns
        for r_xr in xrapm_asof.itertuples(index=False):
            pid_x = str(r_xr.player_id)
            pts_x = float(r_xr.xrapm_pts_per_game)
            epv_x = float(r_xr.xrapm_epv) if has_epv else (pts_x / 63.0)
            pos_x = str(getattr(r_xr, "position", "UNK"))
            ts_x = int(r_xr.target_season) if has_ts else 0
            if r_xr.side == "off":
                xr_off_by_pid[pid_x].append((ts_x, pts_x))
                if has_ts:
                    xr_epv_off[(ts_x, pid_x)] = (epv_x, pos_x)
            else:
                xr_def_by_pid[pid_x].append((ts_x, pts_x))
                if has_ts:
                    xr_epv_def[(ts_x, pid_x)] = epv_x
        for dct in (xr_off_by_pid, xr_def_by_pid):
            for k_pid in dct:
                dct[k_pid].sort()

    def _xr_lookup_causal(dct: dict[str, list[tuple[int, float]]], sea_v: int, pid_v: str, default: float = 0.0) -> float:
        lst = dct.get(pid_v)
        if not lst:
            return default
        val = default
        for s_k, v_k in lst:
            if s_k <= sea_v:
                val = v_k
            else:
                break
        return val

    # Unified strictly causal depth-chart starters (built lazily for seasons present in g_iter!)
    dc_old_map: dict[tuple[int, int, str], list[tuple[str, float, str]]] = {}
    dc_new_by_tm: dict[str, list[tuple[pd.Timestamp, list[tuple[str, float, str]]]]] = {}

    def _populate_depth_charts(min_iter_sea: int, max_iter_sea: int) -> None:
        if not (has_xrapm and depth_charts is not None and not depth_charts.empty and "gsis_id" in depth_charts.columns):
            return
        if min_iter_sea <= 2024 and "season" in depth_charts.columns and "depth_position" in depth_charts.columns:
            dc_o = depth_charts[depth_charts["season"].notna() & depth_charts["gsis_id"].notna()].copy()
            if not dc_o.empty:
                dc_o["tm_c"] = dc_o["club_code"].astype(str).replace(team_map)
                dc_o["rk"] = pd.to_numeric(dc_o["depth_team"], errors="coerce").fillna(9)
                dc_o["pu"] = dc_o["depth_position"].fillna(dc_o.get("position", "")).astype(str).str.upper()
                dc_o = dc_o[dc_o["rk"] <= 2]
                for (s_k, w_k, t_k), grp_dc in dc_o.groupby(["season", "week", "tm_c"]):
                    dc_old_map[(int(s_k), int(w_k), str(t_k))] = list(zip(grp_dc["gsis_id"].astype(str), grp_dc["rk"].astype(float), grp_dc["pu"].astype(str)))
        if max_iter_sea >= 2025 and "pos_abb" in depth_charts.columns and "dt" in depth_charts.columns:
            dc_n = depth_charts[depth_charts["pos_abb"].notna() & depth_charts["gsis_id"].notna() & depth_charts["dt"].notna()].copy()
            if not dc_n.empty:
                dc_n["tm_c"] = dc_n["team"].astype(str).replace(team_map)
                dc_n["rk"] = pd.to_numeric(dc_n["pos_rank"], errors="coerce").fillna(9)
                dc_n["pu"] = dc_n["pos_abb"].astype(str).str.upper()
                dc_n["snap_dt"] = pd.to_datetime(dc_n["dt"], errors="coerce", utc=True).dt.tz_localize(None).dt.normalize()
                dc_n = dc_n[dc_n["rk"] <= 2].dropna(subset=["snap_dt"])
                for t_k, grp_t in dc_n.groupby("tm_c"):
                    dc_new_by_tm[str(t_k)] = [
                        (dt_k, list(zip(g_d["gsis_id"].astype(str), g_d["rk"].astype(float), g_d["pu"].astype(str))))
                        for dt_k, g_d in grp_t.groupby("snap_dt", sort=True)
                    ]

    def _get_dc_starters(s_v: int, w_v: int, t_v: str, gdt_v: pd.Timestamp) -> list[tuple[str, float, str]]:
        if s_v <= 2024:
            return dc_old_map.get((s_v, w_v, t_v), dc_old_map.get((s_v, max(1, w_v - 1), t_v), []))
        best: list[tuple[str, float, str]] = []
        for dt_k, lst in dc_new_by_tm.get(t_v, ()):
            if dt_k < gdt_v:
                best = lst
            else:
                break
        return best

    bu_roll_off: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    bu_roll_def: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    bu_roll_n: dict[tuple[int, str], int] = defaultdict(int)

    out_by_swt: dict[tuple[int, int, str], set[str]] = defaultdict(set)
    if injuries is not None and not injuries.empty and {"season", "week", "team", "gsis_id", "report_status"}.issubset(injuries.columns):
        injs = injuries.copy()
        injs["team_canon"] = injs["team"].astype(str).replace(team_map)
        rs_s = injs["report_status"].fillna("").astype(str).str.lower()
        ps_s = injs["practice_status"].fillna("").astype(str).str.lower() if "practice_status" in injs.columns else pd.Series("", index=injs.index)
        for s_v, w_v, t_v, gid_i, r_s, p_s in zip(injs["season"], injs["week"], injs["team_canon"], injs["gsis_id"], rs_s, ps_s):
            if pd.isna(gid_i):
                continue
            if r_s in ("out", "doubtful") or (r_s == "questionable" and "did not participate" in p_s):
                out_by_swt[(int(s_v), int(w_v), str(t_v))].add(str(gid_i))

    sc_by_day: dict[float, pd.DataFrame] = {}

    def _populate_sc_by_day(g_target: pd.DataFrame) -> None:
        if has_xrapm and snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
            g_ord_map = g_target[["game_id", "gameday_ord"]].drop_duplicates("game_id")
            scs = snap_counts[["game_id", "team", "gsis_id", "offense_pct", "defense_pct", "position"]].merge(
                g_ord_map, on="game_id", how="inner"
            )
            scs["team_canon"] = scs["team"].astype(str).replace(team_map)
            scs["offense_pct"] = pd.to_numeric(scs["offense_pct"], errors="coerce").fillna(0.0)
            scs["defense_pct"] = pd.to_numeric(scs["defense_pct"], errors="coerce").fillna(0.0)
            scs["pos_u"] = scs["position"].astype(str).str.upper()
            sc_by_day.clear()
            for d, grp_s in scs.groupby("gameday_ord", sort=True):
                sc_by_day[float(d)] = grp_s

    qb_draft_pick: dict[str, float] = {}
    qb_rookie_season: dict[str, int] = {}
    if players_bio is not None and not players_bio.empty:
        id_c = "gsis_id" if "gsis_id" in players_bio.columns else ("player_id" if "player_id" in players_bio.columns else None)
        dp_c = "draft_pick" if "draft_pick" in players_bio.columns else ("draft_number" if "draft_number" in players_bio.columns else None)
        if id_c and dp_c:
            for r_pb in players_bio[[id_c, dp_c]].dropna().itertuples(index=False):
                qb_draft_pick[str(getattr(r_pb, id_c))] = float(getattr(r_pb, dp_c))
        if id_c and "rookie_season" in players_bio.columns:
            for r_pb in players_bio[[id_c, "rookie_season"]].dropna().itertuples(index=False):
                qb_rookie_season[str(getattr(r_pb, id_c))] = int(getattr(r_pb, "rookie_season"))

    # Per-team active roster tracker: pid -> [last_ord, last_sea, ewma_opct, ewma_dpct, pos_u, n_cur_sea]
    tm_roster: dict[str, dict[str, list[Any]]] = defaultdict(dict)
    # Causal daily scoring totals tracker for 90-day league scoring offset (lg_tot_90d)
    daily_tot_hist: list[tuple[float, float, int]] = []

    # Optional completed-season boundary checkpoint: caches (< live_season) rows + end-of-season
    # causal state so new-week / live-ESPN rebuilds replay ONLY live_season (~11% of games, bit-exact!)
    ckpt_hist_df: pd.DataFrame | None = None
    ckpt_save_spec: tuple[str, str, float] | None = None
    g_iter = g
    if checkpoint_cache_dir is not None and not g.empty:
        live_season = int(g["season"].max())
        g_hist = g[g["season"] < live_season]
        g_live = g[g["season"] >= live_season]
        if (
            not g_hist.empty
            and not g_live.empty
            and float(g_hist["gameday_ord"].max()) < float(g_live["gameday_ord"].min())
        ):
            import copy as _copy
            from .feature_cache import (
                compute_source_fingerprint,
                dataframe_content_hash,
                gridiron_source_paths,
                load_or_build_checkpoint,
            )

            hist_max_ord = float(g_hist["gameday_ord"].max())
            hist_gids = set(g_hist["game_id"].astype(str))
            hist_sc_n = int(snap_counts["game_id"].isin(hist_gids).sum()) if (has_xrapm and snap_counts is not None and not snap_counts.empty and "game_id" in snap_counts.columns) else 0
            dc_hist_sig = (
                int(len(depth_charts[depth_charts["season"] < live_season]))
                if (has_xrapm and depth_charts is not None and not depth_charts.empty and "season" in depth_charts.columns)
                else 0
            )
            dc_new_sig = (
                int(depth_charts["pos_abb"].notna().sum())
                if (has_xrapm and depth_charts is not None and not depth_charts.empty and "pos_abb" in depth_charts.columns and live_season > 2025)
                else 0
            )
            ckpt_fp = compute_source_fingerprint(
                gridiron_source_paths("match_model.py", "ratings.py", "weather.py", "simulator.py", "distributions.py"),
                extra_keys={
                    "kind": "match_season_ckpt_v3",
                    "min_season": int(min_season),
                    "live_season": live_season,
                    "cfg": cfg,
                    "g_hist_hash": dataframe_content_hash(g_hist),
                    "hist_qb_n": sum(1 for (gid_k, _) in qb_stats if gid_k in hist_gids),
                    "hist_out_n": sum(len(v) for (s_k, _, _), v in out_by_swt.items() if s_k < live_season),
                    "hist_sc_n": hist_sc_n,
                    "has_xrapm": has_xrapm,
                    "n_xr_off": len(xr_off_by_pid),
                    "n_xr_def": len(xr_def_by_pid),
                    "dc_hist_sig": dc_hist_sig,
                    "dc_new_sig": dc_new_sig,
                    "n_qb_dp": len(qb_draft_pick),
                },
            )
            ckpt_name = f"match_hist_pre_{live_season}"
            # Try fast load first (returns hit=True without rebuilding)
            _sentinel_called = {"called": False}

            def _noop_miss() -> tuple[pd.DataFrame, dict[str, Any]]:
                _sentinel_called["called"] = True
                raise RuntimeError("cache_miss")

            try:
                loaded_df, loaded_st, _ = load_or_build_checkpoint(
                    ckpt_name, ckpt_fp, _noop_miss, cache_dir=checkpoint_cache_dir
                )
                ckpt_hist_df = loaded_df
                st_c = _copy.deepcopy(loaded_st)
                qb_epa_hist.clear(); qb_epa_hist.update(st_c["qb_epa_hist"])
                tm_qb_counts.clear(); tm_qb_counts.update(st_c["tm_qb_counts"])
                tm_qb_recent.clear(); tm_qb_recent.update(st_c["tm_qb_recent"])
                tm_wk1_qb.clear(); tm_wk1_qb.update(st_c["tm_wk1_qb"])
                tm_wins.clear(); tm_wins.update(st_c["tm_wins"])
                tm_games.clear(); tm_games.update(st_c["tm_games"])
                tm_roster.clear(); tm_roster.update(st_c["tm_roster"])
                bu_roll_off.clear(); bu_roll_off.update(st_c["bu_roll_off"])
                bu_roll_def.clear(); bu_roll_def.update(st_c["bu_roll_def"])
                bu_roll_n.clear(); bu_roll_n.update(st_c["bu_roll_n"])
                daily_tot_hist.clear(); daily_tot_hist.extend(st_c.get("daily_tot_hist", []))
                g_iter = g_live
            except RuntimeError:
                ckpt_save_spec = (ckpt_name, ckpt_fp, hist_max_ord)

    if not g_iter.empty:
        _populate_depth_charts(int(g_iter["season"].min()), int(g_iter["season"].max()))
        _populate_sc_by_day(g_iter)

    # Strictly causal pre-game playoff/division/bye leverage for late regular-season weeks (>= 14)
    lev_map = compute_causal_playoff_leverage(g_iter, rr, min_week=14, n_sims=500)

    rows: list[dict[str, Any]] = []
    for day_ord, grp in g_iter.groupby("gameday_ord", sort=True):
        day_ord_f = float(day_ord)
        # Strictly causal trailing 90-day league scoring mean (games with day_ord - 90 <= prev < day_ord)
        s_90 = 0.0
        c_90 = 0
        for d_prev, tot_sum_p, tot_cnt_p in daily_tot_hist:
            if (day_ord_f - 90.0) <= d_prev < day_ord_f:
                s_90 += tot_sum_p
                c_90 += tot_cnt_p
        lg_tot_90d_cur = (s_90 + 40.0 * 44.5) / (float(c_90) + 40.0)
        for r in grp.itertuples(index=False):
            ht, at = str(r.h_canon), str(r.a_canon)
            sea, wk = int(r.season), int(r.week)
            hqb = str(r.home_qb_id) if pd.notna(r.home_qb_id) and str(r.home_qb_id) else ""
            aqb = str(r.away_qb_id) if pd.notna(r.away_qb_id) and str(r.away_qb_id) else ""

            def _qb_info(tm_c: str, qid: str) -> tuple[float, float, float, int, str, float]:
                cnt = tm_qb_counts[(sea, tm_c)]
                outs = out_by_swt.get((sea, wk, tm_c), set())
                # If upcoming game lacks explicit qb_id, use season primary QB UNLESS ruled Out/Doubtful
                if not qid and cnt:
                    prim_cand = cnt.most_common(1)[0][0]
                    if prim_cand not in outs:
                        qid = prim_cand
                    else:
                        # Primary QB is OUT/Doubtful -> check active depth chart QB2, else cold-start backup
                        dc_qbs = [
                            (rk_d, pid_d)
                            for pid_d, rk_d, pu_d in _get_dc_starters(sea, wk, tm_c, r.gameday_dt)
                            if pu_d == "QB" and pid_d not in outs and pid_d != prim_cand
                        ]
                        dc_qbs.sort(key=lambda x: x[0])
                        qid = dc_qbs[0][1] if dc_qbs else f"__backup_qb_{tm_c}__"
                elif not qid:
                    # Preseason / Week 1 upcoming game before any starts: fall back to active depth-chart QB1
                    dc_qbs = sorted(
                        (rk_d, pid_d)
                        for pid_d, rk_d, pu_d in _get_dc_starters(sea, wk, tm_c, r.gameday_dt)
                        if pu_d == "QB" and pid_d not in outs
                    )
                    if dc_qbs:
                        qid = dc_qbs[0][1]
                n_q = len(qb_epa_hist[qid]) if qid else 0
                # Rookie-only cold-start draft-capital prior (never penalize established veterans!)
                rk_sea = qb_rookie_season.get(qid)
                is_rook_or_unk = (rk_sea is None) or (sea <= rk_sea + 1)
                if qid and (qid in qb_draft_pick) and n_q <= 1 and is_rook_or_unk:
                    dn = qb_draft_pick[qid]
                    w_p = 1.0 if n_q == 0 else 0.4
                    ped_adj = float(w_p * 0.055 * (math.exp(-(dn - 1.0) / 35.0) - 0.30))
                else:
                    ped_adj = 0.0
                q_prior = cfg.qb_cold_prior_epa + ped_adj
                ef = _ewma_fast(qb_epa_hist[qid], 10.0, q_prior, 4.0, cur_day=day_ord_f, hl_days=540.0) if qid else cfg.qb_cold_prior_epa
                es = _ewma_fast(qb_epa_hist[qid], 36.0, q_prior, 6.0, cur_day=day_ord_f, hl_days=540.0) if qid else cfg.qb_cold_prior_epa
                eb = 0.45 * ef + 0.55 * es
                is_bk = 0.0
                q_drop = 0.0
                not_prim = 0.0
                if cnt:
                    prim_id, prim_n = cnt.most_common(1)[0]
                    if prim_n >= 3 and qid and qid != prim_id:
                        not_prim = 1.0
                        pe = (
                            0.45 * _ewma_fast(qb_epa_hist[prim_id], 10.0, 0.0, 4.0, cur_day=day_ord_f, hl_days=540.0)
                            + 0.55 * _ewma_fast(qb_epa_hist[prim_id], 36.0, 0.0, 6.0, cur_day=day_ord_f, hl_days=540.0)
                        )
                        q_drop = eb - pe
                        rec3 = tm_qb_recent[(sea, tm_c)][-3:]
                        recent_starts = sum(1 for qx in rec3 if qx == qid)
                        # Exempt the team's original Week-1 starter returning mid-season from backup shock!
                        is_orig_starter = tm_wk1_qb.get((sea, tm_c)) == qid
                        no_hist = (not qb_epa_hist[prim_id]) and (not qb_epa_hist[qid])
                        if (not is_orig_starter) and recent_starts < 2 and (q_drop < -0.01 or no_hist):
                            # Tiered backup shock: proven vet (>=12 starts -> 0.5) vs standard/unproven (1.0)
                            is_bk = 0.5 if n_q >= 12 else 1.0
                return eb, is_bk, q_drop, n_q, qid, not_prim

            h_qepa, h_bk, h_qdrop, h_qn, hqb_eff, h_np = _qb_info(ht, hqb)
            a_qepa, a_bk, a_qdrop, a_qn, aqb_eff, a_np = _qb_info(at, aqb)

            def _team_xrapm_inj_qb(tm_c: str, qid_eff: str) -> tuple[float, float]:
                if not has_xrapm:
                    return 0.0, 0.0
                outs = out_by_swt.get((sea, wk, tm_c), set())
                dc_top2_ids = {pid_d for pid_d, _, _ in _get_dc_starters(sea, wk, tm_c, r.gameday_dt)}
                miss_nq = 0.0
                for pid_r, st in tm_roster[tm_c].items():
                    lord, lsea, opct, dpct, pos_u, n_cur = st
                    gap = day_ord_f - lord
                    if gap > 365.0 or pos_u == "QB" or pid_r == qid_eff:
                        continue
                    # Capture BOTH explicitly listed Out/Doubtful past 42 days AND in-season starters
                    # who dropped off the active top-2 depth chart (IR/PUP parity across 2018-2026 schemas!)
                    is_missing = (pid_r in outs) or (
                        bool(dc_top2_ids)
                        and lsea == sea
                        and n_cur >= 2
                        and max(opct, dpct) >= 0.50
                        and gap >= (6.0 if sea >= 2025 else 14.0)
                        and pid_r not in dc_top2_ids
                    )
                    if not is_missing:
                        continue
                    v_o = _xr_lookup_causal(xr_off_by_pid, sea, pid_r, 0.0) if opct >= 0.15 else 0.0
                    v_d = _xr_lookup_causal(xr_def_by_pid, sea, pid_r, 0.0) if dpct >= 0.15 else 0.0
                    loss_o = max(0.0, v_o * opct + (0.20 * opct if opct >= 0.35 else 0.0))
                    loss_d = max(0.0, v_d * dpct + (0.20 * dpct if dpct >= 0.35 else 0.0))
                    miss_nq += loss_o + loss_d
                q_xr = _xr_lookup_causal(xr_off_by_pid, sea, qid_eff, -0.5) if qid_eff else -0.5
                return miss_nq, q_xr

            hm_nq, h_qxr = _team_xrapm_inj_qb(ht, hqb_eff)
            am_nq, a_qxr = _team_xrapm_inj_qb(at, aqb_eff)

            def _team_bu_roster(tm_c: str) -> tuple[float, float]:
                if not has_xrapm or not xr_epv_off:
                    return 0.0, 0.0
                outs = out_by_swt.get((sea, wk, tm_c), set())
                dc_list = _get_dc_starters(sea, wk, tm_c, r.gameday_dt)
                dc_o: dict[str, float] = {}
                dc_d: dict[str, float] = {}
                for pid_d, rk_d, pu_d in dc_list:
                    if pid_d in outs:
                        continue
                    if pu_d == "QB" and rk_d == 1:
                        dc_o[pid_d] = 1.0
                    elif pu_d in _BU_OFF_POS and pu_d != "QB":
                        dc_o[pid_d] = max(dc_o.get(pid_d, 0.0), 0.85 if rk_d == 1 else (0.30 if pu_d in ("WR", "RB", "TE") else 0.05))
                    elif pu_d in _BU_DEF_POS:
                        dc_d[pid_d] = max(dc_d.get(pid_d, 0.0), 0.80 if rk_d == 1 else 0.20)
                n_prev = bu_roll_n[(sea, tm_c)]
                al = min(1.0, n_prev / 4.0) if dc_o or dc_d else (1.0 if n_prev > 0 else 0.0)
                tro = bu_roll_off[(sea, tm_c)]
                trd = bu_roll_def[(sea, tm_c)]
                o_qb, o_nq, d_s = 0.0, 0.0, 0.0
                for p_id in (set(dc_o) | set(tro)):
                    if p_id in outs or (sea, p_id) not in xr_epv_off:
                        continue
                    wt = al * (tro.get(p_id, 0.0) / max(1, n_prev) if n_prev > 0 else 0.0) + (1.0 - al) * dc_o.get(p_id, 0.0)
                    if wt < 0.05:
                        continue
                    ev_v, pos_v = xr_epv_off[(sea, p_id)]
                    if pos_v == "QB":
                        o_qb += 63.0 * wt * ev_v
                    else:
                        o_nq += 63.0 * wt * ev_v
                for p_id in (set(dc_d) | set(trd)):
                    if p_id in outs or (sea, p_id) not in xr_epv_def:
                        continue
                    wt = al * (trd.get(p_id, 0.0) / max(1, n_prev) if n_prev > 0 else 0.0) + (1.0 - al) * dc_d.get(p_id, 0.0)
                    if wt < 0.05:
                        continue
                    d_s += 63.0 * wt * xr_epv_def[(sea, p_id)]
                return o_qb, o_nq + d_s

            h_bu_qb, h_bu_nq = _team_bu_roster(ht)
            a_bu_qb, a_bu_nq = _team_bu_roster(at)

            h_g, a_g = tm_games[(sea, ht)], tm_games[(sea, at)]
            h_wp = tm_wins[(sea, ht)] / max(1, h_g)
            a_wp = tm_wins[(sea, at)] / max(1, a_g)
            # Match v8/v9: only flag clinched/high-seed teams (wp >= 0.68) as resting starters in Week 18
            # (replacing wk18_rest_diff with simulated clinched_rest hurt 2021-2024 TUNE W18; kept honest!)
            h_rest_wk18 = (1.5 if h_bk > 0.0 else 0.5) if (wk == 18 and h_g >= 14 and h_wp >= 0.68) else 0.0
            a_rest_wk18 = (1.5 if a_bk > 0.0 else 0.5) if (wk == 18 and a_g >= 14 and a_wp >= 0.68) else 0.0
            gt_u = str(getattr(r, "game_type", "REG") or "REG").upper()
            lh_lev = lev_map.get((str(r.game_id), ht))
            la_lev = lev_map.get((str(r.game_id), at))
            if gt_u == "REG" and wk >= 14 and lh_lev is not None and la_lev is not None:
                # Strictly causal playoff/division/bye leverage replacing hardcoded wp buckets!
                max_rw = reg_max_wk.get(sea, 18)
                h_l = lh_lev["playoff_lev"] + lh_lev["div_lev"] + lh_lev["seed1_lev"]
                a_l = la_lev["playoff_lev"] + la_lev["div_lev"] + la_lev["seed1_lev"]
                if wk < max_rw:
                    h_stk = 1.0 if h_l >= 0.08 else (-0.5 if lh_lev["eliminated"] >= 0.95 else 0.2)
                    a_stk = 1.0 if a_l >= 0.08 else (-0.5 if la_lev["eliminated"] >= 0.95 else 0.2)
                else:
                    h_stk = 1.0 if h_l >= 0.15 else (-1.0 if (lh_lev["clinched"] >= 0.95 and h_np > 0.5) else -0.3)
                    a_stk = 1.0 if a_l >= 0.15 else (-1.0 if (la_lev["clinched"] >= 0.95 and a_np > 0.5) else -0.3)
            elif 14 <= wk <= 17 and h_g >= 8 and a_g >= 8:
                h_stk = 1.0 if 0.38 <= h_wp <= 0.78 else (-0.5 if h_wp < 0.32 else 0.2)
                a_stk = 1.0 if 0.38 <= a_wp <= 0.78 else (-0.5 if a_wp < 0.32 else 0.2)
            elif wk == 18 and h_g >= 14 and a_g >= 14:
                h_stk = 1.0 if (0.45 <= h_wp <= 0.67) else (-1.0 if h_rest_wk18 >= 1.0 else -0.3)
                a_stk = 1.0 if (0.45 <= a_wp <= 0.67) else (-1.0 if a_rest_wk18 >= 1.0 else -0.3)
            else:
                h_stk = a_stk = 0.0

            enc = is_stadium_enclosed(r.roof, ht)
            is_dome = 1.0 if enc else 0.0
            wv = float(r.wind) if pd.notna(r.wind) else 6.0
            tv = float(r.temp) if pd.notna(r.temp) else 62.0
            pv = float(r.fc_precip_mm) if pd.notna(r.fc_precip_mm) else 0.0
            out_wind = 0.0 if enc else float(np.clip(wv, 0.0, 35.0))
            wind_excess = max(0.0, out_wind - 10.0)
            out_cold = 0.0 if enc else float(max(0.0, 40.0 - tv))
            out_precip = 0.0 if enc else float(math.log1p(np.clip(pv, 0.0, 20.0)))
            wind_cold_int = (out_wind * out_cold) / 100.0

            is_home_adv = 0.0 if str(getattr(r, "location", "Home") or "Home").lower() == "neutral" else 1.0
            h_rest = float(r.home_rest) if pd.notna(r.home_rest) else 7.0
            a_rest = float(r.away_rest) if pd.notna(r.away_rest) else 7.0
            h_bye = 1.0 if h_rest >= 12.0 else 0.0
            a_bye = 1.0 if a_rest >= 12.0 else 0.0

            completed = pd.notna(r.home_score) and pd.notna(r.away_score)
            actual_tot = float(r.home_score + r.away_score) if completed else np.nan
            actual_mgn = float(r.home_score - r.away_score) if completed else np.nan

            rows.append({
                "game_id": str(r.game_id),
                "season": sea,
                "week": wk,
                "game_type": str(getattr(r, "game_type", "REG") or "REG"),
                "gameday_dt": r.gameday_dt,
                "gametime": str(getattr(r, "gametime", "13:00") or "13:00"),
                "home_team": str(r.home_team),
                "away_team": str(r.away_team),
                "home_qb_id": hqb,
                "away_qb_id": aqb,
                "home_qb_name": str(getattr(r, "home_qb_name", "") or ""),
                "away_qb_name": str(getattr(r, "away_qb_name", "") or ""),
                "roof": str(getattr(r, "roof", "") or ""),
                "actual_total": actual_tot,
                "actual_margin": actual_mgn,
                "home_win": float(actual_mgn > 0.0) if completed and actual_mgn != 0.0 else np.nan,
                # Benchmark-only columns
                "total_line": float(r.total_line) if pd.notna(r.total_line) else np.nan,
                "spread_line": float(r.spread_line) if pd.notna(r.spread_line) else np.nan,
                "vegas_home_wp": float(r.vegas_home_wp) if pd.notna(r.vegas_home_wp) else np.nan,
                "home_ml_dec": float(r.home_ml_dec) if pd.notna(r.home_ml_dec) else np.nan,
                "away_ml_dec": float(r.away_ml_dec) if pd.notna(r.away_ml_dec) else np.nan,
                "home_spread_dec": float(r.home_spread_dec) if pd.notna(r.home_spread_dec) else np.nan,
                "away_spread_dec": float(r.away_spread_dec) if pd.notna(r.away_spread_dec) else np.nan,
                "over_dec": float(r.over_dec) if pd.notna(r.over_dec) else np.nan,
                "under_dec": float(r.under_dec) if pd.notna(r.under_dec) else np.nan,
                # 13 Anti-symmetric Margin features
                "is_home_adv": is_home_adv,
                "ridge_mgn_pure_slow": float(r.h_ridge_mgn_slow - r.a_ridge_mgn_slow),
                "epa_net_fast": float((r.h_ridge_epa_off_fast - r.h_ridge_epa_def_fast) - (r.a_ridge_epa_off_fast - r.a_ridge_epa_def_fast)),
                "epa_net_slow": float((r.h_ridge_epa_off_slow - r.h_ridge_epa_def_slow) - (r.a_ridge_epa_off_slow - r.a_ridge_epa_def_slow)),
                "qb_epa_diff": h_qepa - a_qepa,
                "qb_drop_diff": h_qdrop - a_qdrop,
                "backup_qb_diff": -(h_bk - a_bk),
                "wk18_rest_diff": -(h_rest_wk18 - a_rest_wk18),
                "stakes_diff": h_stk - a_stk,
                "rest_diff": float(np.clip(h_rest - a_rest, -10.0, 10.0)),
                "post_bye_diff": h_bye - a_bye,
                "xrapm_nonqb_missing_diff": am_nq - hm_nq,
                "xrapm_qb_diff": h_qxr - a_qxr,
                "bu_qb_diff": h_bu_qb - a_bu_qb,
                "bu_nonqb_diff": h_bu_nq - a_bu_nq,
                # Strictly causal per-team QB & 22-man Bottom-Up roster ratings (used by preseason/in-season simulator)
                "h_qb_epa": float(h_qepa),
                "a_qb_epa": float(a_qepa),
                "h_bu_qb": float(h_bu_qb),
                "a_bu_qb": float(a_bu_qb),
                "h_bu_nonqb": float(h_bu_nq),
                "a_bu_nonqb": float(a_bu_nq),
                # 16 Symmetric Total features
                "ridge_total_slow": float(r.ridge_total_slow),
                "ridge_total_fast": float(r.ridge_total_fast),
                "ridge_rush_tot_slow": float(
                    getattr(r, "h_ridge_rush_off_slow", 0.0) + getattr(r, "a_ridge_rush_def_slow", 0.0)
                    + getattr(r, "a_ridge_rush_off_slow", 0.0) + getattr(r, "h_ridge_rush_def_slow", 0.0)
                ),
                "ridge_pass_tot_slow": float(
                    getattr(r, "h_ridge_pass_off_slow", 0.0) + getattr(r, "a_ridge_pass_def_slow", 0.0)
                    + getattr(r, "a_ridge_pass_off_slow", 0.0) + getattr(r, "h_ridge_pass_def_slow", 0.0)
                ),
                "ridge_exp_tot_fast": float(
                    getattr(r, "h_ridge_exp_off_fast", 0.0) + getattr(r, "a_ridge_exp_def_fast", 0.0)
                    + getattr(r, "a_ridge_exp_off_fast", 0.0) + getattr(r, "h_ridge_exp_def_fast", 0.0)
                ),
                "epa_total_slow": float(r.h_ridge_epa_off_slow + r.a_ridge_epa_def_slow + r.a_ridge_epa_off_slow + r.h_ridge_epa_def_slow),
                "epa_total_fast": float(r.h_ridge_epa_off_fast + r.a_ridge_epa_def_fast + r.a_ridge_epa_off_fast + r.h_ridge_epa_def_fast),
                "qb_epa_sum": h_qepa + a_qepa,
                "qb_drop_sum": h_qdrop + a_qdrop,
                "is_dome": is_dome,
                "outdoor_wind": out_wind,
                "wind_excess": wind_excess,
                "outdoor_cold": out_cold,
                "outdoor_precip": out_precip,
                "wind_cold_int": wind_cold_int,
                "div_game": float(r.div_game) if pd.notna(r.div_game) else 0.0,
                "lg_tot_90d": float(lg_tot_90d_cur),
                # Uncertainty context
                "ridge_epistemic_sd": float(r.ridge_epistemic_sd),
                "h_n_eff": float(r.h_n_eff),
                "a_n_eff": float(r.a_n_eff),
                "qb_unc_sum": (1.0 / math.sqrt(h_qn + 1.0)) + (1.0 / math.sqrt(a_qn + 1.0)) + 1.5 * (h_bk + a_bk) + 2.0 * (h_rest_wk18 + a_rest_wk18),
                "is_wk18": 1.0 if wk == 18 else 0.0,
            })

        # Update causal trackers ONLY AFTER gameday completes!
        day_tot_sum = 0.0
        day_tot_cnt = 0
        for r in grp.itertuples(index=False):
            if pd.isna(r.home_score) or pd.isna(r.away_score):
                continue
            gid = str(r.game_id)
            ht, at = str(r.h_canon), str(r.a_canon)
            sea = int(r.season)
            hs, as_ = float(r.home_score), float(r.away_score)
            day_tot_sum += hs + as_
            day_tot_cnt += 1
            if str(getattr(r, "game_type", "REG") or "REG") == "REG":
                tm_games[(sea, ht)] += 1
                tm_games[(sea, at)] += 1
                if hs > as_:
                    tm_wins[(sea, ht)] += 1.0
                elif as_ > hs:
                    tm_wins[(sea, at)] += 1.0
                else:
                    tm_wins[(sea, ht)] += 0.5
                    tm_wins[(sea, at)] += 0.5
            for tm_c, qraw in ((ht, r.home_qb_id), (at, r.away_qb_id)):
                qid = str(qraw) if pd.notna(qraw) and str(qraw) else ""
                if qid:
                    if int(r.week) == 1 and (sea, tm_c) not in tm_wk1_qb:
                        tm_wk1_qb[(sea, tm_c)] = qid
                    tm_qb_counts[(sea, tm_c)][qid] += 1
                    tm_qb_recent[(sea, tm_c)].append(qid)
                    if (gid, qid) in qb_stats:
                        qb_epa_hist[qid].append((day_ord_f, qb_stats[(gid, qid)]))
        if day_tot_cnt > 0:
            daily_tot_hist.append((day_ord_f, day_tot_sum, day_tot_cnt))

        # Update causal active-roster snap tracker ONLY AFTER gameday completes!
        sc_day = sc_by_day.get(day_ord_f)
        if sc_day is not None:
            day_teams_seen: set[tuple[int, str]] = set()
            sea_day = int(grp["season"].iloc[0])
            for sr in sc_day.itertuples(index=False):
                pid_s = str(sr.gsis_id) if pd.notna(sr.gsis_id) else ""
                tm_s = str(sr.team_canon)
                if pid_s:
                    op_v = float(sr.offense_pct)
                    dp_v = float(sr.defense_pct)
                    if op_v >= 0.15 or dp_v >= 0.15:
                        prev_st = tm_roster[tm_s].get(pid_s)
                        if prev_st is None:
                            tm_roster[tm_s][pid_s] = [day_ord_f, sea_day, op_v, dp_v, str(sr.pos_u), 1]
                        else:
                            n_c = (prev_st[5] + 1) if prev_st[1] == sea_day else 1
                            tm_roster[tm_s][pid_s] = [
                                day_ord_f,
                                sea_day,
                                0.5 * prev_st[2] + 0.5 * op_v,
                                0.5 * prev_st[3] + 0.5 * dp_v,
                                str(sr.pos_u),
                                n_c,
                            ]
                    if op_v > 0.0:
                        bu_roll_off[(sea_day, tm_s)][pid_s] = bu_roll_off[(sea_day, tm_s)].get(pid_s, 0.0) + op_v
                        day_teams_seen.add((sea_day, tm_s))
                    if dp_v > 0.0:
                        bu_roll_def[(sea_day, tm_s)][pid_s] = bu_roll_def[(sea_day, tm_s)].get(pid_s, 0.0) + dp_v
                        day_teams_seen.add((sea_day, tm_s))
            for k_ts in day_teams_seen:
                bu_roll_n[k_ts] += 1

        if ckpt_save_spec is not None and day_ord_f == ckpt_save_spec[2]:
            import copy as _copy
            from .feature_cache import load_or_build_checkpoint

            _c_name, _c_fp, _ = ckpt_save_spec
            _snap_df = pd.DataFrame(rows)
            _snap_st = _copy.deepcopy({
                "qb_epa_hist": qb_epa_hist,
                "tm_qb_counts": tm_qb_counts,
                "tm_qb_recent": tm_qb_recent,
                "tm_wk1_qb": tm_wk1_qb,
                "tm_wins": tm_wins,
                "tm_games": tm_games,
                "tm_roster": tm_roster,
                "bu_roll_off": bu_roll_off,
                "bu_roll_def": bu_roll_def,
                "bu_roll_n": bu_roll_n,
                "daily_tot_hist": daily_tot_hist,
            })
            load_or_build_checkpoint(
                _c_name,
                _c_fp,
                lambda _d=_snap_df, _s=_snap_st: (_d, _s),
                cache_dir=checkpoint_cache_dir,
                force_rebuild=True,
            )
            ckpt_save_spec = None

    if ckpt_hist_df is not None:
        return pd.concat([ckpt_hist_df, pd.DataFrame(rows)], ignore_index=True)
    return pd.DataFrame(rows)


def _fit_margin_and_logit(
    tr: pd.DataFrame,
    cfg: NFLMatchConfig,
    feats: tuple[str, ...] = MARGIN_FEATS,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    Xm = tr[list(feats)].to_numpy(dtype=np.float64)
    m_sd = np.maximum(1e-6, np.sqrt(np.nanmean(Xm * Xm, axis=0)))
    Xms = np.nan_to_num(Xm / m_sd, nan=0.0)
    ym = tr["actual_margin"].to_numpy(dtype=np.float64)

    reg_m = np.full(len(feats), cfg.ridge_alpha_mgn, dtype=np.float64)
    reg_m[0] = 5.0  # light penalty on HFA
    for nm in ("qb_drop_diff", "backup_qb_diff", "wk18_rest_diff"):
        if nm in feats:
            reg_m[feats.index(nm)] = cfg.ridge_alpha_mgn * 0.25
    if "xrapm_nonqb_missing_diff" in feats:
        reg_m[feats.index("xrapm_nonqb_missing_diff")] = cfg.ridge_alpha_mgn * 0.50
    wm = np.linalg.solve(Xms.T @ Xms + np.diag(reg_m), Xms.T @ ym)
    m_rsd = float(np.std(ym - Xms @ wm))

    # Direct anti-symmetric logistic regression on non-tie train games
    tr_ml = tr[tr["home_win"].notna()]
    Xml = np.nan_to_num(tr_ml[list(feats)].to_numpy(dtype=np.float64) / m_sd, nan=0.0)
    yml = tr_ml["home_win"].to_numpy(dtype=np.float64)
    l2_v = cfg.logit_l2_ml

    def fg(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xml @ w, -20.0, 20.0)
        p = expit(z)
        ll = -np.sum(yml * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - yml) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        pw = w.copy()
        pw[0] *= 0.1  # light penalty on HFA
        return float(ll + 0.5 * l2_v * np.dot(w, pw)), Xml.T @ (p - yml) + l2_v * pw

    w_log = minimize(fg, np.zeros(len(feats)), jac=True, method="BFGS").x
    return wm, m_sd, max(5.0, m_rsd), w_log


def _fit_total_huber(
    tr: pd.DataFrame,
    cfg: NFLMatchConfig,
) -> tuple[WeightedHuberTotalModel, np.ndarray, np.ndarray, float]:
    """Fit v10 recency-weighted + causal 90d league-offset + weather-L2 Huber Totals model."""
    Xt = tr[list(TOTAL_FEATS)].to_numpy(dtype=np.float64)
    t_mu = np.nanmean(Xt, axis=0)
    t_sd = np.maximum(1e-6, np.nanstd(Xt, axis=0))
    Xts = np.nan_to_num((Xt - t_mu) / t_sd, nan=0.0)
    yt_raw = tr["actual_total"].to_numpy(dtype=np.float64)
    use_off = bool(cfg.tot_use_lg_offset and "lg_tot_90d" in tr.columns)
    off = np.nan_to_num(tr["lg_tot_90d"].to_numpy(dtype=np.float64), nan=44.5) if use_off else np.full(len(tr), 44.5, dtype=np.float64)
    yt = yt_raw - off

    if cfg.tot_season_hl > 0.0 and "season" in tr.columns and len(tr) > 0:
        sea_arr = tr["season"].to_numpy(dtype=np.float64)
        max_s = float(np.nanmax(sea_arr))
        wt = np.power(0.5, np.maximum(0.0, max_s - sea_arr) / float(cfg.tot_season_hl))
    else:
        wt = np.ones(len(tr), dtype=np.float64)

    pen = np.array(
        [cfg.tot_l2_wx if c in TOTAL_WEATHER_FEATS else cfg.tot_l2_base for c in TOTAL_FEATS],
        dtype=np.float64,
    )
    delta = float(cfg.tot_huber_delta)

    def _fg(w: np.ndarray) -> tuple[float, np.ndarray]:
        r = (w[0] + Xts @ w[1:]) - yt
        ar = np.abs(r)
        loss = np.where(ar <= delta, 0.5 * r * r, delta * (ar - 0.5 * delta))
        dr = np.where(ar <= delta, r, delta * np.sign(r))
        g = np.empty_like(w)
        g[0] = float(np.sum(wt * dr))
        g[1:] = Xts.T @ (wt * dr) + pen * w[1:]
        return float(np.sum(wt * loss) + 0.5 * np.sum(pen * (w[1:] ** 2))), g

    w_hat = minimize(_fg, np.zeros(Xts.shape[1] + 1, dtype=np.float64), jac=True, method="L-BFGS-B").x
    hub = WeightedHuberTotalModel(
        coef_=w_hat[1:].copy(),
        intercept_=float(w_hat[0]),
        use_lg_offset=use_off,
    )
    t_rsd = float(np.std(yt_raw - hub.predict(Xts, lg_tot_90d=off)))
    return hub, t_mu, t_sd, max(5.0, t_rsd)


def fit_nfl_match_model(
    mdf: pd.DataFrame,
    *,
    train_min_season: int = 2018,
    train_max_season: int = 2024,
    config: NFLMatchConfig | None = None,
) -> NFLMatchModel:
    """Fit Champion v4 NFL Match Model strictly on seasons in [train_min_season, train_max_season]."""
    cfg = config or NFLMatchConfig()
    tr = mdf[
        (mdf["season"] >= train_min_season)
        & (mdf["season"] <= train_max_season)
        & mdf["actual_margin"].notna()
        & mdf["actual_total"].notna()
    ].copy()
    # Drop initial 4 burn-in weeks of the first training season when ratings are cold
    if train_min_season == int(mdf["season"].min()):
        tr = tr[~((tr["season"] == train_min_season) & (tr["week"] <= 4))].copy()

    wm, m_sd, m_rsd, w_log = _fit_margin_and_logit(tr, cfg)
    hub, t_mu, t_sd, t_rsd = _fit_total_huber(tr, cfg)

    # Fit auxiliary Bottom-Up 22-Man Active Roster head strictly on seasons with as-of xRAPM!
    bu_wm, bu_sd, bu_wlog = None, None, None
    if cfg.bu_w_max > 0.0 and set(BU_MARGIN_FEATS).issubset(tr.columns):
        tr_bu = tr[(tr["bu_nonqb_diff"].abs() > 1e-9) | (tr["bu_qb_diff"].abs() > 1e-9)]
        if len(tr_bu) >= 200:
            bu_wm, bu_sd, _, bu_wlog = _fit_margin_and_logit(tr_bu, cfg, feats=BU_MARGIN_FEATS)

    # Chronological season-by-season OOF residuals inside train window for heteroscedastic sigma
    seasons = sorted(int(s) for s in tr["season"].unique())
    oof_parts: list[pd.DataFrame] = []
    for s in seasons[1:]:
        sub_tr = tr[tr["season"] < s]
        sub_va = tr[tr["season"] == s].copy()
        if len(sub_tr) < 150 or sub_va.empty:
            continue
        swm, sm_sd, _, _ = _fit_margin_and_logit(sub_tr, cfg)
        shub, st_mu, st_sd, _ = _fit_total_huber(sub_tr, cfg)
        sub_va["oof_mgn"] = np.nan_to_num(sub_va[list(MARGIN_FEATS)].to_numpy(dtype=np.float64) / sm_sd, nan=0.0) @ swm
        sub_va_xts = np.nan_to_num((sub_va[list(TOTAL_FEATS)].to_numpy(dtype=np.float64) - st_mu) / st_sd, nan=0.0)
        sub_va_off = (
            np.nan_to_num(sub_va["lg_tot_90d"].to_numpy(dtype=np.float64), nan=44.5)
            if (shub.use_lg_offset and "lg_tot_90d" in sub_va.columns)
            else np.full(len(sub_va), 44.5, dtype=np.float64)
        )
        sub_va["oof_tot"] = shub.predict(sub_va_xts, lg_tot_90d=sub_va_off)
        oof_parts.append(sub_va)

    sigma_mgn_mdl = None
    sigma_tot_mdl = None
    mgn_var_mle = None
    tot_var_mle = None
    if oof_parts:
        oof = pd.concat(oof_parts, ignore_index=True)
        n_eff_min = np.minimum(oof["h_n_eff"].to_numpy(float), oof["a_n_eff"].to_numpy(float))
        sigma_mgn_mdl = HeteroscedasticSigmaModel.fit(
            oof["actual_margin"].to_numpy(float),
            oof["oof_mgn"].to_numpy(float),
            n_eff_min,
            oof[list(SIGMA_MGN_EXTRA)].to_numpy(float),
            alpha=150.0,
            scale_floor=10.0,
        )
        sigma_tot_mdl = HeteroscedasticSigmaModel.fit(
            oof["actual_total"].to_numpy(float),
            oof["oof_tot"].to_numpy(float),
            n_eff_min,
            oof[list(SIGMA_TOT_EXTRA)].to_numpy(float),
            alpha=150.0,
            scale_floor=10.0,
        )
        ep_oof = oof[list(MLE_EP_FEATS)].to_numpy(dtype=np.float64)
        mgn_var_mle = EpistemicVarianceMLE.fit(
            oof["actual_margin"].to_numpy(float) - oof["oof_mgn"].to_numpy(float),
            ep_oof,
            df_t=cfg.t_df_mgn,
            al_floor_sd=8.0,
        )
        tot_var_mle = EpistemicVarianceMLE.fit(
            oof["actual_total"].to_numpy(float) - oof["oof_tot"].to_numpy(float),
            ep_oof,
            df_t=cfg.t_df_tot,
            al_floor_sd=8.0,
        )

    return NFLMatchModel(
        config=cfg,
        mgn_coef=wm,
        mgn_sd=m_sd,
        mgn_resid_sd=m_rsd,
        ml_logit_coef=w_log,
        tot_huber=hub,
        tot_mu=t_mu,
        tot_sd=t_sd,
        tot_resid_sd=t_rsd,
        sigma_mgn_model=sigma_mgn_mdl,
        sigma_tot_model=sigma_tot_mdl,
        bu_mgn_coef=bu_wm,
        bu_mgn_sd=bu_sd,
        bu_logit_coef=bu_wlog,
        mgn_var_mle=mgn_var_mle,
        tot_var_mle=tot_var_mle,
    )


def build_expanding_match_script(
    mdf: pd.DataFrame,
    *,
    config: NFLMatchConfig | None = None,
) -> pd.DataFrame:
    """Produce strictly expanding OOF ``pred_total`` & ``pred_margin`` for every game (for market-free player props)."""
    cfg = config or NFLMatchConfig()
    seasons = sorted(int(s) for s in mdf["season"].unique())
    parts: list[pd.DataFrame] = []
    for s in seasons:
        sub_te = mdf[mdf["season"] == s].copy()
        sub_tr = mdf[(mdf["season"] < s) & mdf["actual_margin"].notna() & mdf["actual_total"].notna()]
        if len(sub_tr) < 180:
            # Earliest burn-in season: use strictly causal Ridge ratings directly
            sub_te["pred_total"] = sub_te["ridge_total_slow"].fillna(44.5)
            sub_te["pred_margin"] = sub_te["ridge_mgn_pure_slow"].fillna(0.0) + 1.8 * sub_te["is_home_adv"].fillna(1.0)
        else:
            mdl = fit_nfl_match_model(mdf, train_min_season=min(seasons), train_max_season=s - 1, config=cfg)
            pt, pm = mdl.predict(sub_te)
            sub_te["pred_total"] = pt
            sub_te["pred_margin"] = pm
        parts.append(sub_te[["game_id", "pred_total", "pred_margin"]])
    return pd.concat(parts, ignore_index=True)


def evaluate_nfl_match_oos(
    model: NFLMatchModel,
    mdf: pd.DataFrame,
    *,
    test_min_season: int = 2025,
    test_max_season: int | None = None,
) -> dict[str, Any]:
    """Evaluate NFL Match Model strictly OOS vs Vegas Closing Moneyline, Spread, and Total."""
    mask = (
        (mdf["season"] >= test_min_season)
        & mdf["total_line"].notna()
        & mdf["spread_line"].notna()
        & mdf["actual_margin"].notna()
    )
    if test_max_season is not None:
        mask &= mdf["season"] <= test_max_season
    te = mdf[mask].copy()
    comp = model.predict_components(te)
    ptot = comp["pred_total"]
    pmgn = comp["pred_margin"]
    pwp = comp["home_win_prob"]

    ml_mask = te["home_win"].notna() & te["vegas_home_wp"].notna()
    y_ml = te.loc[ml_mask, "home_win"].to_numpy(float)
    ll_mod = binary_logloss(y_ml, pwp[ml_mask.to_numpy()])
    ll_veg = binary_logloss(y_ml, te.loc[ml_mask, "vegas_home_wp"].to_numpy(float))
    ml_boot = paired_bootstrap_diff(ll_mod, ll_veg)

    mgn_boot = paired_bootstrap_diff(
        np.abs(te["actual_margin"].to_numpy(float) - pmgn),
        np.abs(te["actual_margin"].to_numpy(float) - te["spread_line"].to_numpy(float)),
    )
    tot_boot = paired_bootstrap_diff(
        np.abs(te["actual_total"].to_numpy(float) - ptot),
        np.abs(te["actual_total"].to_numpy(float) - te["total_line"].to_numpy(float)),
    )

    hw = te["outdoor_wind"].to_numpy(float) >= 14.0
    under_hit_all = float((te["actual_total"].to_numpy(float) < te["total_line"].to_numpy(float)).mean())
    under_hit_hw = float((te.loc[hw, "actual_total"] < te.loc[hw, "total_line"]).mean()) if hw.sum() >= 10 else np.nan
    wind_idx = TOTAL_FEATS.index("outdoor_wind")
    wex_idx = TOTAL_FEATS.index("wind_excess")

    return {
        "n_games": int(len(te)),
        "ml_n": int(ml_boot["n"]),
        "ml_ll_model": round(ml_boot["model_mean"], 5),
        "ml_ll_vegas": round(ml_boot["bench_mean"], 5),
        "ml_ll_gap": round(ml_boot["mean_diff"], 5),
        "ml_ll_ci": [round(ml_boot["ci_lo"], 5), round(ml_boot["ci_hi"], 5)],
        "ml_ll_p": round(ml_boot["p_two_sided"], 4),
        "ml_brier_model": round(float(np.mean((y_ml - pwp[ml_mask.to_numpy()]) ** 2)), 5),
        "ml_brier_vegas": round(float(np.mean((y_ml - te.loc[ml_mask, "vegas_home_wp"].to_numpy(float)) ** 2)), 5),
        "margin_mae_model": round(mgn_boot["model_mean"], 3),
        "margin_mae_vegas": round(mgn_boot["bench_mean"], 3),
        "margin_mae_gap": round(mgn_boot["mean_diff"], 3),
        "margin_rmse_model": round(float(np.sqrt(np.mean((te["actual_margin"].to_numpy(float) - pmgn) ** 2))), 3),
        "margin_rmse_vegas": round(float(np.sqrt(np.mean((te["actual_margin"].to_numpy(float) - te["spread_line"].to_numpy(float)) ** 2))), 3),
        "total_mae_model": round(tot_boot["model_mean"], 3),
        "total_mae_vegas": round(tot_boot["bench_mean"], 3),
        "total_mae_gap": round(tot_boot["mean_diff"], 3),
        "total_rmse_model": round(float(np.sqrt(np.mean((te["actual_total"].to_numpy(float) - ptot) ** 2))), 3),
        "total_rmse_vegas": round(float(np.sqrt(np.mean((te["actual_total"].to_numpy(float) - te["total_line"].to_numpy(float)) ** 2))), 3),
        "n_high_wind": int(hw.sum()),
        "under_rate_all": round(100.0 * under_hit_all, 1),
        "under_rate_high_wind": round(100.0 * under_hit_hw, 1) if np.isfinite(under_hit_hw) else None,
        "wind_coef_pts": round(float(model.tot_huber.coef_[wind_idx] + model.tot_huber.coef_[wex_idx]), 3),
    }
