"""Dual-Track NFL Expected Points Value (EPV) engine following MODELING-PLAYBOOK Section 11.

Two strictly separated tracks:
  - **Track A (`epv_geo`):** 100% player- and team-agnostic 7-class next-score probability model
    (`no_score`, `opp_td`, `opp_fg`, `opp_safety`, `safety`, `fg`, `td`). Sole canonical ledger
    for play-by-play ``delta_epv`` player credit, SPM, and 22-man xRAPM.
  - **Track B (`epv_full`):** Market-free team-strength-aware tactical/live overlay anchoring on
    ``epv_geo`` class log-odds plus strictly causal pre-game ``NFLMatchModel v4`` team expectations
    (used strictly for live threat / 4th-down / ``wp_full`` — NEVER for player ``delta_epv``!).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.special import softmax

from .weather import is_stadium_enclosed

# 7 next-score classes from possession team perspective
EP_CLASSES: tuple[str, ...] = (
    "no_score",    # 0 ->  0 pts
    "opp_td",      # 1 -> -7 pts
    "opp_fg",      # 2 -> -3 pts
    "opp_safety",  # 3 -> -2 pts
    "safety",      # 4 -> +2 pts
    "fg",          # 5 -> +3 pts
    "td",          # 6 -> +7 pts
)
EP_WEIGHTS = np.array([0.0, -7.0, -3.0, -2.0, 2.0, 3.0, 7.0], dtype=np.float64)

EPV_GEO_FEATS: tuple[str, ...] = (
    "yardline_100",
    "down",
    "ydstogo",
    "log_ydstogo",
    "goal_to_go",
    "half_seconds_remaining",
    "is_half2",
    "two_min_drill",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "is_dome",
    "outdoor_wind",
    "wind_excess",
    "outdoor_cold",
)

EPV_FULL_EXTRA_FEATS: tuple[str, ...] = (
    "pos_team_exp_pts",
    "def_team_exp_pts",
    "pos_team_margin_adv",
)

PBP_EPV_LOAD_COLS: tuple[str, ...] = (
    "game_id", "play_id", "season", "week", "season_type", "qtr", "game_half",
    "home_team", "away_team", "posteam", "defteam", "play_type",
    "down", "ydstogo", "yardline_100", "goal_to_go", "yards_gained",
    "half_seconds_remaining", "game_seconds_remaining",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "score_differential", "posteam_score", "defteam_score",
    "posteam_score_post", "defteam_score_post", "home_score", "away_score",
    "total_home_score", "total_away_score", "home_opening_kickoff",
    "sp", "touchdown", "pass_touchdown", "rush_touchdown", "return_touchdown",
    "field_goal_result", "safety", "extra_point_result",
    "roof", "wind", "temp", "ep", "epa", "wp", "wpa", "vegas_wp", "vegas_wpa",
    "td_prob", "fg_prob", "opp_td_prob", "opp_fg_prob", "no_score_prob",
    "safety_prob", "opp_safety_prob",
    "pass_attempt", "rush_attempt", "complete_pass", "sack", "interception",
    "fumble_lost", "air_yards", "yards_after_catch", "qb_scramble", "qb_dropback",
    "passer_player_id", "passer_player_name",
    "rusher_player_id", "rusher_player_name",
    "receiver_player_id", "receiver_player_name",
    "sack_player_id", "sack_player_name",
    "half_sack_1_player_id", "half_sack_2_player_id",
    "interception_player_id", "interception_player_name",
    "pass_defense_1_player_id", "tackle_for_loss_1_player_id",
    "solo_tackle_1_player_id", "assist_tackle_1_player_id",
    "fumble_recovery_1_player_id", "fumble_recovery_1_team",
    "fixed_drive", "penalty", "penalty_team", "penalty_player_id",
    "penalty_player_name", "penalty_type", "penalty_yards", "desc",
)


def load_pbp_for_epv_wpa(
    pbp_paths: Sequence[Any],
    *,
    columns: Sequence[str] = PBP_EPV_LOAD_COLS,
) -> pd.DataFrame:
    """Fast column-pruned loader across multiple season ``play_by_play_{yr}.parquet`` files."""
    import pyarrow.parquet as pq

    parts: list[pd.DataFrame] = []
    for p in pbp_paths:
        avail = set(pq.read_schema(p).names)
        cols = [c for c in columns if c in avail]
        parts.append(pd.read_parquet(p, columns=cols))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def prepare_epv_plays(
    pbp: pd.DataFrame,
    *,
    match_script_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build clean scrimmage play table with exact next-score labels (within half) and agnostic features."""
    df = pbp.copy()
    df = df.sort_values(["game_id", "play_id"]).reset_index(drop=True)

    # Identify exact scoring events on EVERY play before filtering to scrimmage plays!
    # Scoring delta from home perspective (strictly monotone within game)
    th = pd.to_numeric(df["total_home_score"], errors="coerce").ffill().fillna(0.0)
    ta = pd.to_numeric(df["total_away_score"], errors="coerce").ffill().fillna(0.0)
    # Use posteam_score_post - posteam_score for play-level score type
    ps_pre = pd.to_numeric(df["posteam_score"], errors="coerce").fillna(0.0)
    ds_pre = pd.to_numeric(df["defteam_score"], errors="coerce").fillna(0.0)
    ps_post = pd.to_numeric(df["posteam_score_post"], errors="coerce").fillna(ps_pre)
    ds_post = pd.to_numeric(df["defteam_score_post"], errors="coerce").fillna(ds_pre)

    # Exclude PAT/2pt plays from being "next score" events (TD already accounts for ~7 pts)
    is_xp = df["play_type"].astype(str).isin(["extra_point"]) | (
        (pd.to_numeric(df.get("two_point_attempt", 0), errors="coerce").fillna(0.0) > 0.5)
        if "two_point_attempt" in df.columns else False
    )
    pos_pts = np.where(is_xp, 0.0, ps_post - ps_pre)
    def_pts = np.where(is_xp, 0.0, ds_post - ds_pre)

    # Map play-level scoring event to signed home score code (+6=home TD, +3=home FG, +2=home Safety, negative=away)
    is_home_pos = (df["posteam"] == df["home_team"]).to_numpy()
    home_sc_code = np.zeros(len(df), dtype=np.int8)
    # TD (>=6 pts)
    p_td = pos_pts >= 6.0
    d_td = def_pts >= 6.0
    p_fg = (pos_pts == 3.0)
    d_fg = (def_pts == 3.0)
    p_sf = (pos_pts == 2.0)
    d_sf = (def_pts == 2.0)

    home_sc_code = np.where(p_td, np.where(is_home_pos, 6, -6), home_sc_code)
    home_sc_code = np.where(d_td, np.where(is_home_pos, -6, 6), home_sc_code)
    home_sc_code = np.where(p_fg, np.where(is_home_pos, 3, -3), home_sc_code)
    home_sc_code = np.where(d_fg, np.where(is_home_pos, -3, 3), home_sc_code)
    home_sc_code = np.where(p_sf, np.where(is_home_pos, 2, -2), home_sc_code)
    home_sc_code = np.where(d_sf, np.where(is_home_pos, -2, 2), home_sc_code)

    df["_home_sc_code"] = home_sc_code
    df["_play_pos_pts"] = np.where(p_td, 7.0, np.where(p_fg, 3.0, np.where(p_sf, 2.0, 0.0)))
    df["_play_def_pts"] = np.where(d_td, 7.0, np.where(d_fg, 3.0, np.where(d_sf, 2.0, 0.0)))

    # Backward-fill next non-zero score within each (game_id, game_half) — strictly O(N) vectorized!
    sc_series = pd.Series(np.where(home_sc_code != 0, home_sc_code, np.nan), index=df.index)
    next_home_sc = sc_series.groupby([df["game_id"], df["game_half"]]).bfill().fillna(0.0).to_numpy(dtype=np.int8)

    # Orient next score to current play's posteam perspective
    next_pos_sc = np.where(is_home_pos, next_home_sc, -next_home_sc)
    # Map to class 0..6: 0=no_score, 1=opp_td(-6), 2=opp_fg(-3), 3=opp_saf(-2), 4=saf(+2), 5=fg(+3), 6=td(+6)
    label_map = {0: 0, -6: 1, -3: 2, -2: 3, 2: 4, 3: 5, 6: 6}
    df["next_score_class"] = pd.Series(next_pos_sc).map(label_map).fillna(0).astype(np.int8)
    df["next_score_pts"] = EP_WEIGHTS[df["next_score_class"].to_numpy()]

    # Filter to valid scrimmage plays (down 1..4, yardline_100 in 1..99, Half1/Half2/Overtime)
    valid = (
        df["posteam"].notna()
        & df["defteam"].notna()
        & df["down"].isin([1, 2, 3, 4])
        & df["yardline_100"].between(1, 99)
        & df["play_type"].isin(["pass", "run", "punt", "field_goal", "qb_kneel", "qb_spike", "no_play"])
    )
    out = df[valid].copy().reset_index(drop=True)

    # Agnostic Track A features
    out["yardline_100"] = pd.to_numeric(out["yardline_100"], errors="coerce").fillna(50.0)
    out["down"] = pd.to_numeric(out["down"], errors="coerce").fillna(1.0)
    out["ydstogo"] = pd.to_numeric(out["ydstogo"], errors="coerce").clip(1.0, 40.0).fillna(10.0)
    out["log_ydstogo"] = np.log1p(out["ydstogo"])
    out["goal_to_go"] = pd.to_numeric(out["goal_to_go"], errors="coerce").fillna(0.0)
    out["half_seconds_remaining"] = pd.to_numeric(out["half_seconds_remaining"], errors="coerce").clip(0.0, 1800.0).fillna(900.0)
    out["is_half2"] = (out["game_half"].astype(str) == "Half2").astype(float)
    out["two_min_drill"] = (out["half_seconds_remaining"] <= 120.0).astype(float)
    out["posteam_timeouts_remaining"] = pd.to_numeric(out["posteam_timeouts_remaining"], errors="coerce").clip(0.0, 3.0).fillna(3.0)
    out["defteam_timeouts_remaining"] = pd.to_numeric(out["defteam_timeouts_remaining"], errors="coerce").clip(0.0, 3.0).fillna(3.0)

    # Roof & weather (zeroed inside domes)
    roof_s = out["roof"] if "roof" in out.columns else pd.Series("outdoors", index=out.index)
    enc = np.array([is_stadium_enclosed(rf, ht) for rf, ht in zip(roof_s, out["home_team"])], dtype=bool)
    out["is_dome"] = enc.astype(float)
    w_raw = pd.to_numeric(out["wind"], errors="coerce").fillna(6.0) if "wind" in out.columns else pd.Series(6.0, index=out.index)
    t_raw = pd.to_numeric(out["temp"], errors="coerce").fillna(62.0) if "temp" in out.columns else pd.Series(62.0, index=out.index)
    out["outdoor_wind"] = np.where(enc, 0.0, np.clip(w_raw.to_numpy(float), 0.0, 35.0))
    out["wind_excess"] = np.maximum(0.0, out["outdoor_wind"] - 10.0)
    out["outdoor_cold"] = np.where(enc, 0.0, np.maximum(0.0, 40.0 - t_raw.to_numpy(float)))

    # Optional Track B pre-game market-free team strength (strictly from expanding MatchModel v4!)
    if match_script_df is not None and not match_script_df.empty:
        ms = match_script_df[["game_id", "pred_total", "pred_margin"]].drop_duplicates("game_id")
        out = out.merge(ms, on="game_id", how="left")
        pt = out["pred_total"].fillna(44.5).to_numpy(float)
        pm = out["pred_margin"].fillna(0.0).to_numpy(float)
        is_hp = (out["posteam"] == out["home_team"]).to_numpy()
        pos_mgn = np.where(is_hp, pm, -pm)
        out["pos_team_exp_pts"] = 0.5 * pt + 0.5 * pos_mgn
        out["def_team_exp_pts"] = 0.5 * pt - 0.5 * pos_mgn
        out["pos_team_margin_adv"] = pos_mgn
    else:
        out["pos_team_exp_pts"] = 22.25
        out["def_team_exp_pts"] = 22.25
        out["pos_team_margin_adv"] = 0.0

    return out


@dataclass
class DualTrackEPVModel:
    """Dual-track NFL Expected Points model: Track A (`epv_geo`) + Track B (`epv_full`)."""

    geo_model: Any
    full_model: Any | None = None
    market_free: bool = True

    def predict_geo_probs(self, df: pd.DataFrame) -> np.ndarray:
        """Return (N, 7) class probabilities aligned to EP_CLASSES (handles missing rare classes cleanly)."""
        X = df[list(EPV_GEO_FEATS)].to_numpy(dtype=np.float64)
        raw_p = np.asarray(self.geo_model.predict_proba(X), dtype=np.float64)
        if raw_p.shape[1] == len(EP_CLASSES):
            return raw_p
        full_p = np.zeros((len(X), len(EP_CLASSES)), dtype=np.float64)
        for j, cls in enumerate(getattr(self.geo_model, "classes_", range(raw_p.shape[1]))):
            full_p[:, int(cls)] = raw_p[:, j]
        return full_p

    def predict_epv_geo(self, df: pd.DataFrame) -> np.ndarray:
        """Expected points under Track A (agnostic, sole canonical rating ledger)."""
        probs = self.predict_geo_probs(df)
        return probs @ EP_WEIGHTS

    def predict_epv_full(self, df: pd.DataFrame) -> np.ndarray:
        """Expected points under Track B (market-free team-strength-aware tactical overlay)."""
        if self.full_model is None:
            return self.predict_epv_geo(df)
        X_geo = df[list(EPV_GEO_FEATS)].to_numpy(dtype=np.float64)
        raw_geo = np.asarray(self.geo_model.predict(X_geo, raw_score=True), dtype=np.float64)
        X_full = df[list(EPV_GEO_FEATS) + list(EPV_FULL_EXTRA_FEATS)].to_numpy(dtype=np.float64)
        raw_delta = np.asarray(self.full_model.predict(X_full, raw_score=True), dtype=np.float64)
        probs = softmax(raw_geo + raw_delta, axis=1)
        return probs @ EP_WEIGHTS


def fit_dual_track_epv_model(
    plays: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    fit_full_track: bool = True,
) -> DualTrackEPVModel:
    """Fit Track A (`epv_geo`) and optional Track B (`epv_full`) strictly on seasons <= train_max_season.

    Excludes Overtime plays from regulation next-score training (OT has sudden-death rules).
    """
    import lightgbm as lgb

    tr = plays[(plays["season"] <= train_max_season) & (plays["game_half"].isin(["Half1", "Half2"]))].copy()
    X_geo = tr[list(EPV_GEO_FEATS)].to_numpy(dtype=np.float64)
    y = tr["next_score_class"].to_numpy(dtype=np.int32)

    geo_mdl = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=7,
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=80,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=10.0,
        n_jobs=4,
        force_row_wise=True,
        random_state=42,
        verbose=-1,
    )
    geo_mdl.fit(X_geo, y)

    full_mdl = None
    if fit_full_track and "pos_team_margin_adv" in tr.columns and tr["pos_team_margin_adv"].std() > 0.1:
        # Chronological OOF raw logits from Track A to prevent overfitting Track B residual!
        seasons = sorted(int(s) for s in tr["season"].unique())
        oof_raw = np.zeros((len(tr), 7), dtype=np.float64)
        tr_mask = np.zeros(len(tr), dtype=bool)
        for s in seasons[1:]:
            m_tr = (tr["season"] < s).to_numpy()
            m_va = (tr["season"] == s).to_numpy()
            if m_tr.sum() < 5000 or m_va.sum() < 500:
                continue
            sub_g = lgb.LGBMClassifier(
                objective="multiclass", num_class=7, n_estimators=160, learning_rate=0.05,
                num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.85, reg_lambda=10.0, n_jobs=4, force_row_wise=True,
                random_state=42, verbose=-1,
            ).fit(X_geo[m_tr], y[m_tr])
            oof_raw[m_va] = sub_g.predict(X_geo[m_va], raw_score=True)
            tr_mask |= m_va

        if tr_mask.sum() >= 5000:
            X_full = tr.loc[tr_mask, list(EPV_GEO_FEATS) + list(EPV_FULL_EXTRA_FEATS)].to_numpy(dtype=np.float64)
            y_sub = y[tr_mask]
            full_mdl = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=7,
                n_estimators=80,
                learning_rate=0.03,
                num_leaves=15,
                min_child_samples=200,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=5.0,
                reg_lambda=40.0,
                n_jobs=4,
                force_row_wise=True,
                random_state=43,
                verbose=-1,
            )
            full_mdl.fit(X_full, y_sub, init_score=oof_raw[tr_mask].ravel(order="F"))

    return DualTrackEPVModel(geo_model=geo_mdl, full_model=full_mdl, market_free=True)


def add_epv_vars(
    plays: pd.DataFrame,
    model: DualTrackEPVModel,
) -> pd.DataFrame:
    """Attach ``epv_geo``, ``epv_full``, ``epv_geo_after``, and ``delta_epv_geo`` (sole rating ledger!).

    Handles touchdowns (+7/-7), field goals (+3/-3), safeties (+2/-2), turnovers/punts
    (possession flips negate next-play EPV), and end-of-half boundaries (``epv_after = 0``).
    """
    out = plays.copy().sort_values(["game_id", "play_id"]).reset_index(drop=True)
    probs = model.predict_geo_probs(out)
    ep_geo = probs @ EP_WEIGHTS
    out["epv_geo"] = ep_geo
    out["epv_full"] = model.predict_epv_full(out)
    for idx, cname in enumerate(EP_CLASSES):
        out[f"epv_p_{cname}"] = probs[:, idx]

    # Next scrimmage play within the same (game_id, game_half)
    same_game = out["game_id"].eq(out["game_id"].shift(-1))
    same_half = out["game_half"].eq(out["game_half"].shift(-1))
    same_pos = out["posteam"].eq(out["posteam"].shift(-1))
    next_ep = out["epv_geo"].shift(-1).fillna(0.0).to_numpy(dtype=np.float64)

    # Play scored directly?
    pos_pts = out["_play_pos_pts"].to_numpy(dtype=np.float64) if "_play_pos_pts" in out.columns else np.zeros(len(out))
    def_pts = out["_play_def_pts"].to_numpy(dtype=np.float64) if "_play_def_pts" in out.columns else np.zeros(len(out))
    scored = (pos_pts > 0.0) | (def_pts > 0.0)

    # Non-scoring transition: same half -> next_ep (negated if possession flipped), else 0 (half end)
    cont_after = np.where(
        same_game & same_half,
        np.where(same_pos, next_ep, -next_ep),
        0.0,
    )
    ep_after = np.where(scored, pos_pts - def_pts, cont_after)
    out["epv_geo_after"] = ep_after
    out["delta_epv_geo"] = ep_after - ep_geo
    return out


def evaluate_epv_oos(
    plays_with_epv: pd.DataFrame,
    *,
    test_min_season: int = 2025,
) -> dict[str, Any]:
    """Evaluate Track A (`epv_geo`) and Track B (`epv_full`) strictly OOS vs nflfastR published `ep`."""
    te = plays_with_epv[
        (plays_with_epv["season"] >= test_min_season)
        & (plays_with_epv["game_half"].isin(["Half1", "Half2"]))
        & plays_with_epv["ep"].notna()
    ].copy()
    y_cls = te["next_score_class"].to_numpy(dtype=np.int32)
    y_pts = te["next_score_pts"].to_numpy(dtype=np.float64)

    p_geo = te[[f"epv_p_{c}" for c in EP_CLASSES]].to_numpy(dtype=np.float64)
    mll_geo = float(-np.mean(np.log(np.clip(p_geo[np.arange(len(y_cls)), y_cls], 1e-6, 1.0))))

    # nflfastR 7-class probabilities benchmark
    nf_cols = ["no_score_prob", "opp_td_prob", "opp_fg_prob", "opp_safety_prob", "safety_prob", "fg_prob", "td_prob"]
    if all(c in te.columns for c in nf_cols):
        p_nf = te[nf_cols].to_numpy(dtype=np.float64)
        ok_nf = np.all(np.isfinite(p_nf), axis=1)
        mll_nf = float(-np.mean(np.log(np.clip(p_nf[ok_nf, y_cls[ok_nf]], 1e-6, 1.0))))
    else:
        mll_nf = np.nan

    ep_geo = te["epv_geo"].to_numpy(float)
    ep_full = te["epv_full"].to_numpy(float)
    ep_nf = te["ep"].to_numpy(float)
    ok_epa = te["epa"].notna() & te["delta_epv_geo"].notna()

    return {
        "n_plays": int(len(te)),
        "mll_epv_geo": round(mll_geo, 5),
        "mll_nflfastr": round(mll_nf, 5) if np.isfinite(mll_nf) else None,
        "mll_diff_vs_nflfastr": round(mll_geo - mll_nf, 5) if np.isfinite(mll_nf) else None,
        "ep_rmse_geo": round(float(np.sqrt(np.mean((y_pts - ep_geo) ** 2))), 4),
        "ep_rmse_full": round(float(np.sqrt(np.mean((y_pts - ep_full) ** 2))), 4),
        "ep_rmse_nflfastr": round(float(np.sqrt(np.mean((y_pts - ep_nf) ** 2))), 4),
        "corr_ep_vs_nflfastr": round(float(np.corrcoef(ep_geo, ep_nf)[0, 1]), 4),
        "corr_delta_epv_vs_epa": round(float(np.corrcoef(te.loc[ok_epa, "delta_epv_geo"], te.loc[ok_epa, "epa"])[0, 1]), 4),
        "mean_delta_epv_geo": round(float(te["delta_epv_geo"].mean()), 5),
    }
