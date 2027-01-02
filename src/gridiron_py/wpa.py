"""Dual-Track NFL Win Probability (WP) & Win Probability Added (WPA) engine.

Follows ``C:/dev/MODELING-PLAYBOOK.md`` Section 11:
  - **Track A (`wp_neutral` / `wpa_neutral`):** 100% team-strength-agnostic win probability driven
    solely by scoreboard, clock, 2nd-half kickoff indicator, timeouts, down/distance/field position,
    and Track A ``epv_geo``. Powers **fair clutch player ``wpa_neutral`` credit**.
  - **Track B (`wp_full` / `wpa_full`):** Market-free team-strength-aware live win probability
    anchoring on ``logit(wp_neutral)`` + time-decayed pre-game ``NFLMatchModel v4`` ``pred_margin``
    & ``pred_total`` + ``epv_full``. Powers **live win curves & Brier/LogLoss sharpness**.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .evaluation import binary_logloss, calibration_diagnostics, paired_bootstrap_diff

WP_NEUTRAL_FEATS: tuple[str, ...] = (
    "score_differential",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "qtr",
    "epv_geo",
    "exp_score_diff",
    "exp_score_diff_time_ratio",
    "receive_2h_ko",
    "down",
    "ydstogo",
    "yardline_100",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "kneel_clock_lock",
    "kneel_clock_margin",
)

# Monotonic constraints matching WP_NEUTRAL_FEATS (+1 = non-decreasing, 0 = unconstrained)
WP_NEUTRAL_MONOTONE: tuple[int, ...] = (1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1)


def _compute_kneel_clock_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly causal pre-snap victory-formation ``(kneel_clock_lock, kneel_clock_margin)``.

    Grounded in NFL clock rules & empirical audit (0 fumbles lost in 9,062 QB kneels 2000-2023;
    1,504/1,504 = 100.000% wins in 2018-2024 when ``yardline_100 <= 96`` excludes backed-up
    own-1-to-4-yard-line snaps where kneeling risks a safety).
    """
    qtr = pd.to_numeric(df["qtr"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    sd = pd.to_numeric(df["score_differential"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    dn = pd.to_numeric(df["down"], errors="coerce").fillna(4.0).to_numpy(dtype=np.float64)
    yl = pd.to_numeric(df["yardline_100"], errors="coerce").fillna(50.0).to_numpy(dtype=np.float64)
    gsec = pd.to_numeric(df["game_seconds_remaining"], errors="coerce").fillna(1800.0).to_numpy(dtype=np.float64)
    dto = pd.to_numeric(df["defteam_timeouts_remaining"], errors="coerce").fillna(3.0).to_numpy(dtype=np.float64)

    avail_burn = np.maximum(0.0, (4.0 - np.clip(dn, 1.0, 4.0)) - dto) * 38.0
    in_window = (qtr == 4.0) & (sd > 0.0) & (dn >= 1.0) & (dn <= 3.0) & (yl <= 96.0) & (gsec <= 120.0)
    can_kneel = in_window & (gsec <= avail_burn)
    margin = np.where(in_window, np.clip(avail_burn - gsec, -120.0, 120.0), -120.0)
    return can_kneel.astype(np.float64), margin.astype(np.float64)

WP_FULL_FEATS: tuple[str, ...] = (
    "pos_team_margin_adv",
    "spread_time_decayed",
    "pred_total_clean",
    "epv_full_delta",
    "game_seconds_remaining",
    "score_differential",
    "exp_score_diff",
)


def prepare_wp_features(plays_with_epv: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly causal WP features (``exp_score_diff``, Brownian time ratio, ``receive_2h_ko``,
    ``spread_time_decayed``) and exact game-outcome labels ``pos_team_won``."""
    out = plays_with_epv.copy()
    out["score_differential"] = pd.to_numeric(out["score_differential"], errors="coerce").fillna(0.0)
    out["game_seconds_remaining"] = pd.to_numeric(out["game_seconds_remaining"], errors="coerce").clip(0.0, 3600.0).fillna(1800.0)
    out["qtr"] = pd.to_numeric(out["qtr"], errors="coerce").clip(1.0, 5.0).fillna(1.0)

    # Does posteam receive the 2nd-half kickoff? (Only relevant in Half1!)
    if "home_opening_kickoff" in out.columns:
        hok = pd.to_numeric(out["home_opening_kickoff"], errors="coerce").fillna(0.0).to_numpy(float)
        # home_opening_kickoff == 1 means home received 1H kickoff -> AWAY receives 2H kickoff
        is_hp = (out["posteam"] == out["home_team"]).to_numpy()
        rec_2h = np.where(
            out["game_half"].astype(str).to_numpy() == "Half1",
            np.where(is_hp, 1.0 - hok, hok),
            0.0,
        )
    else:
        rec_2h = np.zeros(len(out), dtype=np.float64)
    out["receive_2h_ko"] = rec_2h

    ep_g = out["epv_geo"].to_numpy(dtype=np.float64)
    ep_f = out["epv_full"].to_numpy(dtype=np.float64) if "epv_full" in out.columns else ep_g
    sd = out["score_differential"].to_numpy(dtype=np.float64)
    gsec = out["game_seconds_remaining"].to_numpy(dtype=np.float64)

    out["exp_score_diff"] = sd + ep_g
    out["exp_score_diff_time_ratio"] = out["exp_score_diff"] / np.sqrt((gsec + 60.0) / 3600.0)
    klock, kmargin = _compute_kneel_clock_arrays(out)
    out["kneel_clock_lock"] = klock
    out["kneel_clock_margin"] = kmargin

    mgn_adv = out["pos_team_margin_adv"].to_numpy(dtype=np.float64) if "pos_team_margin_adv" in out.columns else np.zeros(len(out))
    out["spread_time_decayed"] = mgn_adv * np.power(np.clip(gsec / 3600.0, 0.0, 1.0), 0.85)
    out["pred_total_clean"] = (
        out["pos_team_exp_pts"].to_numpy(float) + out["def_team_exp_pts"].to_numpy(float)
        if "pos_team_exp_pts" in out.columns else np.full(len(out), 44.5)
    )
    out["epv_full_delta"] = ep_f - ep_g

    # Final game outcome oriented to posteam (1.0=won, 0.0=lost, NaN=tie)
    if {"home_score", "away_score"}.issubset(out.columns):
        hs = pd.to_numeric(out["home_score"], errors="coerce").to_numpy(float)
        as_ = pd.to_numeric(out["away_score"], errors="coerce").to_numpy(float)
        is_hp = (out["posteam"] == out["home_team"]).to_numpy()
        pos_final_diff = np.where(is_hp, hs - as_, as_ - hs)
        out["pos_team_won"] = np.where(
            np.isnan(pos_final_diff) | (pos_final_diff == 0.0),
            np.nan,
            (pos_final_diff > 0.0).astype(float),
        )
    else:
        out["pos_team_won"] = np.nan

    return out


@dataclass
class DualTrackWPModel:
    """Dual-track NFL Win Probability model: Track A (`wp_neutral`) + Track B (`wp_full`)."""

    neutral_model: Any
    full_residual_model: Any | None = None
    market_free: bool = True

    def predict_wp_neutral(self, df: pd.DataFrame) -> np.ndarray:
        """Track A: 100% team-strength-agnostic win probability (for fair clutch WPA)."""
        if "kneel_clock_lock" not in df.columns or "kneel_clock_margin" not in df.columns:
            klock, kmargin = _compute_kneel_clock_arrays(df)
            work = df.copy()
            work["kneel_clock_lock"] = klock
            work["kneel_clock_margin"] = kmargin
        else:
            work = df
            klock = work["kneel_clock_lock"].to_numpy(dtype=np.float64)
        X = work[list(WP_NEUTRAL_FEATS)].to_numpy(dtype=np.float64)
        p = np.asarray(self.neutral_model.predict_proba(X)[:, 1], dtype=np.float64)
        p = np.clip(p, 0.001, 0.999)
        return np.where(klock > 0.5, 0.999, p)

    def predict_wp_full(self, df: pd.DataFrame) -> np.ndarray:
        """Track B: market-free team-strength-aware live win probability."""
        p_neut = self.predict_wp_neutral(df)
        if self.full_residual_model is None:
            return p_neut
        klock = (
            df["kneel_clock_lock"].to_numpy(dtype=np.float64)
            if "kneel_clock_lock" in df.columns
            else _compute_kneel_clock_arrays(df)[0]
        )
        base_z = logit(np.clip(p_neut, 1e-4, 1.0 - 1e-4))
        Xf = df[list(WP_FULL_FEATS)].to_numpy(dtype=np.float64)
        dz = np.asarray(self.full_residual_model.predict(Xf, raw_score=True), dtype=np.float64)
        p_full = np.clip(expit(np.clip(base_z + dz, -12.0, 12.0)), 0.001, 0.999)
        return np.where(klock > 0.5, 0.999, p_full)


def fit_dual_track_wp_model(
    plays: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    fit_full_track: bool = True,
) -> DualTrackWPModel:
    """Fit Track A (`wp_neutral`) with monotone constraints and Track B (`wp_full`) residual on OOF logits."""
    import lightgbm as lgb

    df = prepare_wp_features(plays) if ("exp_score_diff" not in plays.columns or "kneel_clock_lock" not in plays.columns) else plays
    tr = df[(df["season"] <= train_max_season) & df["pos_team_won"].notna()].copy()
    Xn = tr[list(WP_NEUTRAL_FEATS)].to_numpy(dtype=np.float64)
    y = tr["pos_team_won"].to_numpy(dtype=np.int32)

    neut_mdl = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=120,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=2.0,
        reg_lambda=15.0,
        monotone_constraints=list(WP_NEUTRAL_MONOTONE),
        n_jobs=4,
        force_row_wise=True,
        random_state=42,
        verbose=-1,
    )
    neut_mdl.fit(Xn, y)

    full_mdl = None
    if fit_full_track and "pos_team_margin_adv" in tr.columns and tr["pos_team_margin_adv"].std() > 0.1:
        # Chronological season-OOF Track A logits so Track B never overfits Track A in-sample residuals!
        seasons = sorted(int(s) for s in tr["season"].unique())
        oof_z = np.zeros(len(tr), dtype=np.float64)
        tr_mask = np.zeros(len(tr), dtype=bool)
        for s in seasons[1:]:
            m_tr = (tr["season"] < s).to_numpy()
            m_va = (tr["season"] == s).to_numpy()
            if m_tr.sum() < 5000 or m_va.sum() < 500:
                continue
            sub_n = lgb.LGBMClassifier(
                objective="binary", n_estimators=160, learning_rate=0.05, num_leaves=31,
                min_child_samples=120, subsample=0.8, subsample_freq=1, colsample_bytree=0.85,
                reg_lambda=15.0, monotone_constraints=list(WP_NEUTRAL_MONOTONE),
                n_jobs=4, force_row_wise=True, random_state=42, verbose=-1,
            ).fit(Xn[m_tr], y[m_tr])
            p_va = np.clip(sub_n.predict_proba(Xn[m_va])[:, 1], 1e-4, 1.0 - 1e-4)
            oof_z[m_va] = logit(p_va)
            tr_mask |= m_va

        if tr_mask.sum() >= 5000:
            Xf = tr.loc[tr_mask, list(WP_FULL_FEATS)].to_numpy(dtype=np.float64)
            # Enforce monotonic +1 on pre-game spread & time-decayed spread!
            full_mdl = lgb.LGBMClassifier(
                objective="binary",
                n_estimators=120,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=250,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.85,
                reg_alpha=5.0,
                reg_lambda=40.0,
                monotone_constraints=[1, 1, 0, 0, 0, 0, 0],
                n_jobs=4,
                force_row_wise=True,
                random_state=43,
                verbose=-1,
            )
            full_mdl.fit(Xf, y[tr_mask], init_score=oof_z[tr_mask])

    return DualTrackWPModel(neutral_model=neut_mdl, full_residual_model=full_mdl, market_free=True)


def add_wpa_vars(plays: pd.DataFrame, model: DualTrackWPModel) -> pd.DataFrame:
    """Attach ``wp_neutral``, ``wpa_neutral``, ``wp_full``, and ``wpa_full`` to every scrimmage play."""
    out = prepare_wp_features(plays) if ("exp_score_diff" not in plays.columns or "kneel_clock_lock" not in plays.columns) else plays.copy()
    out = out.sort_values(["game_id", "play_id"]).reset_index(drop=True)

    wp_n = model.predict_wp_neutral(out)
    wp_f = model.predict_wp_full(out)
    out["wp_neutral"] = wp_n
    out["wp_full"] = wp_f

    same_game = out["game_id"].eq(out["game_id"].shift(-1)).to_numpy()
    same_pos = out["posteam"].eq(out["posteam"].shift(-1)).to_numpy()
    # Terminal outcome on final play of each game (0.5 if tie/unknown)
    term = out["pos_team_won"].fillna(0.5).to_numpy(dtype=np.float64)

    next_n = np.roll(wp_n, -1); next_n[-1] = 0.5
    next_f = np.roll(wp_f, -1); next_f[-1] = 0.5

    after_n = np.where(same_game, np.where(same_pos, next_n, 1.0 - next_n), term)
    after_f = np.where(same_game, np.where(same_pos, next_f, 1.0 - next_f), term)

    out["wp_neutral_after"] = after_n
    out["wpa_neutral"] = after_n - wp_n
    out["wp_full_after"] = after_f
    out["wpa_full"] = after_f - wp_f
    return out


def evaluate_wp_oos(
    plays_with_wp: pd.DataFrame,
    *,
    test_min_season: int = 2025,
) -> dict[str, Any]:
    """Evaluate Track A (`wp_neutral`) and Track B (`wp_full`) strictly OOS vs nflfastR `wp` & `vegas_wp`."""
    te = plays_with_wp[
        (plays_with_wp["season"] >= test_min_season)
        & plays_with_wp["pos_team_won"].notna()
        & plays_with_wp["wp"].notna()
    ].copy()
    y = te["pos_team_won"].to_numpy(dtype=np.float64)
    pn = te["wp_neutral"].to_numpy(float)
    pf = te["wp_full"].to_numpy(float)
    p_nf = np.clip(te["wp"].to_numpy(float), 0.001, 0.999)
    p_vg = np.clip(te["vegas_wp"].to_numpy(float), 0.001, 0.999) if "vegas_wp" in te.columns else np.full(len(te), np.nan)

    ll_n = binary_logloss(y, pn)
    ll_f = binary_logloss(y, pf)
    ll_nf = binary_logloss(y, p_nf)
    ll_vg = binary_logloss(y, p_vg)

    # Game-level clustered mean log-loss (paired bootstrap across games, NOT plays, for honest SEs!)
    gdf = pd.DataFrame({
        "game_id": te["game_id"].to_numpy(),
        "ll_n": ll_n, "ll_f": ll_f, "ll_nf": ll_nf, "ll_vg": ll_vg,
    }).groupby("game_id", as_index=False).mean()
    boot_n_vs_nf = paired_bootstrap_diff(gdf["ll_n"], gdf["ll_nf"])
    boot_f_vs_n = paired_bootstrap_diff(gdf["ll_f"], gdf["ll_n"])
    boot_f_vs_vg = paired_bootstrap_diff(gdf["ll_f"], gdf["ll_vg"])

    cal_n = calibration_diagnostics(y, pn)
    cal_f = calibration_diagnostics(y, pf)

    # Quarter breakdown (Q1-Q3 vs Q4)
    q13 = te["qtr"] <= 3
    q4 = te["qtr"] >= 4
    return {
        "n_plays": int(len(te)),
        "n_games": int(len(gdf)),
        "ll_wp_neutral": round(float(ll_n.mean()), 5),
        "ll_nflfastr_wp": round(float(ll_nf.mean()), 5),
        "neutral_vs_nflfastr_game_ci": [round(boot_n_vs_nf["ci_lo"], 5), round(boot_n_vs_nf["ci_hi"], 5)],
        "ll_wp_full_mf": round(float(ll_f.mean()), 5),
        "ll_nflfastr_vegas_wp": round(float(ll_vg.mean()), 5),
        "full_vs_neutral_delta": round(boot_f_vs_n["mean_diff"], 5),
        "full_vs_neutral_ci": [round(boot_f_vs_n["ci_lo"], 5), round(boot_f_vs_n["ci_hi"], 5)],
        "full_vs_vegas_delta": round(boot_f_vs_vg["mean_diff"], 5),
        "brier_wp_neutral": round(float(np.mean((y - pn) ** 2)), 5),
        "brier_wp_full_mf": round(float(np.mean((y - pf) ** 2)), 5),
        "brier_nflfastr_wp": round(float(np.mean((y - p_nf) ** 2)), 5),
        "brier_vegas_wp": round(float(np.mean((y - p_vg) ** 2)), 5),
        "cal_slope_neutral": cal_n["cal_slope"],
        "cal_ece_neutral": cal_n["ece"],
        "cal_slope_full": cal_f["cal_slope"],
        "cal_ece_full": cal_f["ece"],
        "q13_ll_neutral": round(float(ll_n[q13.to_numpy()].mean()), 5),
        "q13_ll_full_mf": round(float(ll_f[q13.to_numpy()].mean()), 5),
        "q4_ll_neutral": round(float(ll_n[q4.to_numpy()].mean()), 5),
        "q4_ll_full_mf": round(float(ll_f[q4.to_numpy()].mean()), 5),
    }
