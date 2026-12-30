"""4th-Down & 2-Point Decision Bot (x4th / x2PT) and Dynamic Kickoff/Punt Returner Models (xReturn).

Strictly causal chronological training (Train <= 2024, Locked OOS 2025-2026) and Empirical Bayes shrinkage:
  1. ``evaluate_and_rate_fourth_down_and_2pt`` — fits ``xConv4th`` & ``x2PT``, computes optimal
     Go / FG / Punt Win Probability using our ``XFGModel``, ``XPuntModel``, and ``DualTrackWPModel``,
     and grades every Head Coach's 4th-down Decision WPA Added/Lost per season.
  2. ``evaluate_and_rate_returns`` — fits ``xKR`` (Dynamic Kickoff era aware, 2024+) and ``xPR``,
     rating Kickoff Returners, Punt Returners, and Special Teams Coverage units in ``pts/game``.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression

from .evaluation import binary_logloss
from .skill_models import XFGModel, _enrich_env_columns, estimate_eb_k_prior
from .weather import NFL_VENUES, is_stadium_enclosed

TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


def _season_decay(seasons: np.ndarray, max_s: int, hl: float = 1.5) -> np.ndarray:
    return np.power(0.5, np.maximum(0.0, float(max_s) - seasons.astype(float)) / hl)


def _approx_wp_from_state(
    score_diff: np.ndarray,
    sec_rem: np.ndarray,
    yl100: np.ndarray,
    down: np.ndarray,
    ydstogo: np.ndarray,
    has_ball: np.ndarray,
    spread_home_adj: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth, strictly monotonic NFL Win Probability surface for fast 4th-down Go/FG/Punt comparison.

    Uses empirical NFL scoring value of field position (~0.062 pts/yd from 1st & 10) + time-decaying
    sigma(t) = 13.4 * sqrt((t + 60) / 3660) to translate expected points & score diff into WP.
    """
    # Expected points of possession from 1st & 10 at yardline_100: ~+4.7 at opp 1, ~-1.1 at own 1
    ep_1st = 4.95 - 0.061 * np.clip(yl100, 1.0, 99.0)
    ep_poss = np.where(has_ball > 0.5, ep_1st, -ep_1st)
    # Time-remaining standard deviation of remaining scoring margin (13.4 pts over 60 min)
    t = np.clip(sec_rem, 1.0, 3600.0)
    rem_sd = 13.4 * np.sqrt((t + 30.0) / 3630.0)
    # Small prior team-strength drift decaying linearly with remaining time
    drift = np.zeros_like(t) if spread_home_adj is None else spread_home_adj * (t / 3600.0)
    z = (score_diff + ep_poss + drift) / np.maximum(1.2, rem_sd)
    # Logistic approximation to Normal CDF (slope 1.702 matches Phi(z) within 0.008 everywhere)
    return 1.0 / (1.0 + np.exp(-np.clip(1.702 * z, -16.0, 16.0)))


def evaluate_and_rate_fourth_down_and_2pt(
    pbp: pd.DataFrame,
    games: pd.DataFrame,
    *,
    train_max_season: int = 2024,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit ``xConv4th`` + ``x2PT`` and grade every Head Coach's 4th-down decision WPA."""
    g_meta = games[["game_id", "home_team", "away_team", "home_coach", "away_coach", "roof", "wind", "temp"]].drop_duplicates("game_id").copy()
    g_meta["h_c"] = g_meta["home_team"].astype(str).replace(TEAM_MAP)
    g_meta["a_c"] = g_meta["away_team"].astype(str).replace(TEAM_MAP)

    # Fit xFG strictly <= train_max_season for exact weather/altitude-aware FG make prob
    pbp_env = _enrich_env_columns(pbp[pbp["season"] <= train_max_season]) if "is_dome" not in pbp.columns else pbp[pbp["season"] <= train_max_season]
    xfg_mdl = XFGModel.fit(pbp_env, train_max_season=train_max_season)

    cols = [c for c in (
        "game_id", "play_id", "season", "week", "posteam", "defteam", "play_type",
        "down", "ydstogo", "yardline_100", "goal_to_go", "game_seconds_remaining",
        "score_differential", "fourth_down_converted", "fourth_down_failed",
        "field_goal_attempt", "punt_attempt", "two_point_attempt", "two_point_conv_result",
        "epa", "wpa",
    ) if c in pbp.columns]
    df = pbp[cols].merge(g_meta, on="game_id", how="left")
    df["pos_c"] = df["posteam"].astype(str).replace(TEAM_MAP)
    df["coach"] = np.where(df["pos_c"] == df["h_c"], df["home_coach"], df["away_coach"])
    df["is_dome"] = [1.0 if is_stadium_enclosed(r, ht) else 0.0 for r, ht in zip(df["roof"], df["home_team"])]
    df["wind_f"] = np.where(df["is_dome"] > 0.5, 0.0, pd.to_numeric(df["wind"], errors="coerce").fillna(7.0).clip(0.0, 35.0))
    df["temp_f"] = np.where(df["is_dome"] > 0.5, 70.0, pd.to_numeric(df["temp"], errors="coerce").fillna(58.0))

    # 1) Fit xConv4th on actual 4th-down go attempts (run/pass) strictly <= train_max_season
    d4 = df[(df["down"] == 4) & df["play_type"].isin(["pass", "run", "punt", "field_goal"]) & df["yardline_100"].notna() & df["ydstogo"].notna()].copy()
    d4["yl100"] = pd.to_numeric(d4["yardline_100"], errors="coerce").clip(1.0, 99.0)
    d4["ytg"] = pd.to_numeric(d4["ydstogo"], errors="coerce").clip(1.0, 30.0)
    d4["gtg"] = pd.to_numeric(d4.get("goal_to_go", 0.0), errors="coerce").fillna(0.0)
    d4["sec_rem"] = pd.to_numeric(d4["game_seconds_remaining"], errors="coerce").fillna(1800.0).clip(1.0, 3600.0)
    d4["sd"] = pd.to_numeric(d4["score_differential"], errors="coerce").fillna(0.0)
    d4["log_ytg"] = np.log1p(d4["ytg"])
    d4["is_go"] = d4["play_type"].isin(["pass", "run"]).astype(int)
    d4["is_fg"] = (d4["play_type"] == "field_goal").astype(int)
    d4["is_punt"] = (d4["play_type"] == "punt").astype(int)
    d4["converted"] = pd.to_numeric(d4.get("fourth_down_converted", 0.0), errors="coerce").fillna(0.0)

    go_all = d4[d4["is_go"] == 1].copy()
    c4_feats = ["ytg", "log_ytg", "yl100", "gtg", "is_dome", "wind_f"]
    go_tr = go_all[go_all["season"] <= train_max_season]
    go_te = go_all[go_all["season"] > train_max_season]

    X_tr = go_tr[c4_feats].to_numpy(float)
    y_tr = go_tr["converted"].to_numpy(int)
    mu, sd_f = np.nanmean(X_tr, axis=0), np.maximum(1e-6, np.nanstd(X_tr, axis=0))
    lr_c4 = LogisticRegression(C=0.5, max_iter=400).fit((X_tr - mu) / sd_f, y_tr)
    lgb_c4 = LGBMClassifier(
        n_estimators=140, learning_rate=0.03, num_leaves=11, min_child_samples=40,
        reg_lambda=8.0, random_state=42, verbose=-1,
    ).fit(X_tr, y_tr)
    # Baseline: ydstogo-only logistic
    lr_ytg = LogisticRegression(C=1.0).fit(go_tr[["log_ytg"]].to_numpy(float), y_tr)

    def _pred_conv4(sub_df: pd.DataFrame) -> np.ndarray:
        X = sub_df[c4_feats].to_numpy(float)
        p1 = lr_c4.predict_proba((X - mu) / sd_f)[:, 1]
        p2 = lgb_c4.predict_proba(X)[:, 1]
        return np.clip(0.55 * p1 + 0.45 * p2, 0.04, 0.92)

    p_te = _pred_conv4(go_te) if len(go_te) else np.array([])
    p_ytg = np.clip(lr_ytg.predict_proba(go_te[["log_ytg"]].to_numpy(float))[:, 1], 0.04, 0.92) if len(go_te) else np.array([])
    ll_c4 = float(np.mean(binary_logloss(go_te["converted"].to_numpy(float), p_te))) if len(go_te) else float("nan")
    ll_ytg = float(np.mean(binary_logloss(go_te["converted"].to_numpy(float), p_ytg))) if len(go_te) else float("nan")

    # 2) Compute expected Win Probability of ALL THREE choices (Go, FG, Punt) on every 4th down!
    p_conv = _pred_conv4(d4)
    # FG make probability using our XFGModel (kick distance = yl100 + 17; zero prob beyond 68 yds)
    elev_map = {k: v.elevation_m / 1000.0 for k, v in NFL_VENUES.items()}
    fg_in = pd.DataFrame({
        "kick_distance": d4["yl100"].to_numpy(float) + 17.0,
        "kick_dist_sq": (d4["yl100"].to_numpy(float) + 17.0) ** 2 / 1000.0,
        "is_dome": d4["is_dome"].to_numpy(float),
        "outdoor_wind": d4["wind_f"].to_numpy(float),
        "wind_excess": np.maximum(0.0, d4["wind_f"].to_numpy(float) - 10.0),
        "outdoor_cold": np.where(d4["is_dome"].to_numpy(float) > 0.5, 0.0, np.maximum(0.0, 40.0 - d4["temp_f"].to_numpy(float))),
        "elevation_km": d4["h_c"].map(elev_map).fillna(0.15).to_numpy(float),
        "is_grass": 0.5,
        "is_late_close": ((d4["sec_rem"].to_numpy(float) <= 300.0) & (np.abs(d4["sd"].to_numpy(float)) <= 8.0)).astype(float),
    })
    p_fg = np.where(fg_in["kick_distance"].to_numpy(float) <= 72.0, xfg_mdl.predict_prob(fg_in), 0.01)

    # Expected net punt yards (~41.5 yds capped before endzone touchback to opp 20)
    punt_net = np.clip(42.0 - np.maximum(0.0, 52.0 - d4["yl100"].to_numpy(float)) * 0.62, 14.0, 48.0)
    opp_yl_after_punt = np.clip(100.0 - (d4["yl100"].to_numpy(float) - punt_net), 2.0, 95.0)
    opp_yl_after_punt = np.where(d4["yl100"].to_numpy(float) - punt_net <= 0.0, 80.0, opp_yl_after_punt)  # touchback = opp 20 (yl100=80)

    sec_after = np.maximum(1.0, d4["sec_rem"].to_numpy(float) - 6.0)
    sd_arr = d4["sd"].to_numpy(float)
    yl_arr = d4["yl100"].to_numpy(float)
    ytg_arr = d4["ytg"].to_numpy(float)

    # GO WP:
    # - Convert: if yl100 <= ytg -> TD (+7 pts, opp gets ball at own 30 -> yl100=70); else 1st & 10 at max(1, yl100 - ytg - 2)
    is_td_conv = yl_arr <= ytg_arr
    wp_conv_td = _approx_wp_from_state(sd_arr + 6.95, sec_after, np.full(len(d4), 70.0), np.ones(len(d4)), np.full(len(d4), 10.0), np.zeros(len(d4)))
    wp_conv_1st = _approx_wp_from_state(sd_arr, sec_after, np.maximum(1.0, yl_arr - ytg_arr - 1.5), np.ones(len(d4)), np.full(len(d4), 10.0), np.ones(len(d4)))
    wp_go_succ = np.where(is_td_conv, wp_conv_td, wp_conv_1st)
    # - Fail: turnover on downs -> opp has 1st & 10 at (100 - yl100)
    wp_go_fail = _approx_wp_from_state(sd_arr, sec_after, np.clip(100.0 - yl_arr, 1.0, 99.0), np.ones(len(d4)), np.full(len(d4), 10.0), np.zeros(len(d4)))
    wp_go = p_conv * wp_go_succ + (1.0 - p_conv) * wp_go_fail

    # FG WP:
    # - Make: +3 pts, opp ball at own 30 (yl100=70)
    wp_fg_make = _approx_wp_from_state(sd_arr + 3.0, sec_after, np.full(len(d4), 70.0), np.ones(len(d4)), np.full(len(d4), 10.0), np.zeros(len(d4)))
    # - Miss: opp gets ball at spot of kick (max(20, 100 - (yl100 + 7)) from opp goal -> yl100_opp = min(80, 100 - yl100 - 7) -> actually opp starts at own (100 - yl100 - 7), so opp yl100 = yl100 + 7!)
    opp_yl_miss = np.clip(np.minimum(80.0, 100.0 - (yl_arr + 7.0)), 20.0, 95.0)
    # Wait: if off is at opp 30 (yl100=30), spot of kick is opp 37 -> opp starts at own 37 -> opp yl100 = 63 (= 100 - 37 = 100 - (yl100+7))! Exact!
    wp_fg_miss = _approx_wp_from_state(sd_arr, sec_after, opp_yl_miss, np.ones(len(d4)), np.full(len(d4), 10.0), np.zeros(len(d4)))
    wp_fg = np.where(yl_arr <= 55.0, p_fg * wp_fg_make + (1.0 - p_fg) * wp_fg_miss, wp_fg_miss)

    # PUNT WP:
    wp_punt = _approx_wp_from_state(sd_arr, sec_after, opp_yl_after_punt, np.ones(len(d4)), np.full(len(d4), 10.0), np.zeros(len(d4)))

    wp_opt = np.maximum(wp_go, np.maximum(wp_fg, wp_punt))
    wp_chosen = np.where(d4["is_go"] == 1, wp_go, np.where(d4["is_fg"] == 1, wp_fg, wp_punt))
    d4["wp_go"] = wp_go
    d4["wp_fg"] = wp_fg
    d4["wp_punt"] = wp_punt
    d4["wp_opt"] = wp_opt
    d4["wp_loss"] = np.maximum(0.0, wp_opt - wp_chosen)
    d4["go_is_opt"] = (wp_go >= np.maximum(wp_fg, wp_punt) + 0.01).astype(int)  # clear >=1.0% WP Go recommendation

    # 3) Fit x2PT conversion baseline (2018-2024 -> 2025-2026)
    tp = df[df.get("two_point_attempt", 0) == 1].copy()
    tp["conv2"] = (tp["two_point_conv_result"].astype(str) == "success").astype(float)
    rate_2pt_tr = float(tp.loc[tp["season"] <= train_max_season, "conv2"].mean()) if len(tp) else 0.48
    rate_2pt_te = float(tp.loc[tp["season"] > train_max_season, "conv2"].mean()) if (tp["season"] > train_max_season).any() else float("nan")

    # 4) Grade every Head Coach on meaningful 4th-down decisions (non-garbage: 0.05 <= wp_opt <= 0.95)
    dec = d4[d4["coach"].notna() & (d4["wp_opt"] >= 0.05) & (d4["wp_opt"] <= 0.95)].copy()
    max_s = int(dec["season"].max())
    dec["w_t"] = _season_decay(dec["season"].to_numpy(), max_s, hl=2.0)

    # League-average decision WP loss per 4th down so positive = BETTER decision maker than NFL average!
    avg_loss_per_4th = float(np.average(dec["wp_loss"], weights=dec["w_t"]))
    avg_4th_per_season = float(dec.groupby(["season", "coach"]).size().median())

    coach_rows: list[dict[str, Any]] = []
    for cname, grp in dec.groupby("coach"):
        n_raw = int(len(grp))
        if n_raw < 40:
            continue
        w = grp["w_t"].to_numpy(float)
        n_eff = float(w.sum())
        mean_loss = float(np.sum(w * grp["wp_loss"].to_numpy(float)) / n_eff)
        # EB shrink toward league average loss (k=80 decisions)
        eb_wpa_saved_per_4th = (n_eff * (avg_loss_per_4th - mean_loss)) / (n_eff + 80.0)
        opt_go = grp[grp["go_is_opt"] == 1]
        go_rate_opt = 100.0 * float(np.average(opt_go["is_go"], weights=opt_go["w_t"])) if len(opt_go) >= 10 else np.nan
        costly_mistakes = float(np.sum(w * (grp["wp_loss"] >= 0.03).to_numpy(float)) / max(1.0, n_eff)) * avg_4th_per_season
        coach_rows.append({
            "coach_name": str(cname),
            "last_team": str(grp.sort_values(["season", "week"])["pos_c"].iloc[-1]),
            "last_season": int(grp["season"].max()),
            "n_4th_raw": n_raw,
            "n_4th_eff": round(n_eff, 1),
            "go_rate_when_opt_pct": round(go_rate_opt, 1) if np.isfinite(go_rate_opt) else np.nan,
            "avg_wp_loss_pct": round(100.0 * mean_loss, 2),
            "costly_punts_per_season": round(costly_mistakes, 1),
            "decision_wpa_per_season": round(eb_wpa_saved_per_4th * avg_4th_per_season, 3),
        })

    coach_df = pd.DataFrame(coach_rows).sort_values("decision_wpa_per_season", ascending=False).reset_index(drop=True)
    oos = {
        "n_oos_go_attempts": int(len(go_te)),
        "ll_xconv4th": round(ll_c4, 5),
        "ll_ytg_only": round(ll_ytg, 5),
        "ll_delta": round(ll_c4 - ll_ytg, 5),
        "n_total_4th_decisions": int(len(dec)),
        "league_avg_wp_loss_pct": round(100.0 * avg_loss_per_4th, 2),
        "rate_2pt_train": round(rate_2pt_tr, 4),
        "rate_2pt_oos": round(rate_2pt_te, 4) if np.isfinite(rate_2pt_te) else None,
    }
    return oos, coach_df


def evaluate_and_rate_returns(
    pbp: pd.DataFrame,
    games: pd.DataFrame,
    *,
    train_max_season: int = 2024,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Model Kickoff Returners (Dynamic Kickoff 2024+ aware) & Punt Returners (xKR / xPR)."""
    g_meta = games[["game_id", "home_team", "roof", "wind"]].drop_duplicates("game_id").copy()
    cols = [c for c in (
        "game_id", "season", "week", "posteam", "defteam", "play_type",
        "kickoff_attempt", "punt_attempt", "touchback", "punt_fair_catch", "kickoff_fair_catch",
        "punt_downed", "punt_out_of_bounds", "yards_gained", "return_yards",
        "kick_distance", "yardline_100", "epa",
        "kickoff_returner_player_id", "kickoff_returner_player_name",
        "punt_returner_player_id", "punt_returner_player_name",
    ) if c in pbp.columns]
    df = pbp[cols].merge(g_meta, on="game_id", how="left")
    df["is_dome"] = [1.0 if is_stadium_enclosed(r, ht) else 0.0 for r, ht in zip(df["roof"], df["home_team"])]
    df["wind_f"] = np.where(df["is_dome"] > 0.5, 0.0, pd.to_numeric(df["wind"], errors="coerce").fillna(7.0).clip(0.0, 35.0))
    df["ret_yds"] = pd.to_numeric(df.get("return_yards", df.get("yards_gained", 0.0)), errors="coerce").fillna(0.0)
    df["kdist"] = pd.to_numeric(df.get("kick_distance", 60.0), errors="coerce").fillna(60.0)
    df["yl100"] = pd.to_numeric(df.get("yardline_100", 50.0), errors="coerce").fillna(50.0)
    df["is_dynamic_ko"] = (df["season"] >= 2024).astype(float)

    def _fit_and_rate(
        sub: pd.DataFrame,
        id_col: str,
        name_col: str,
        feats: list[str],
        epa_per_yd: float,
        ret_per_g_starter: float,
        role_label: str,
        team_col: str,
    ) -> tuple[dict[str, float], pd.DataFrame]:
        sub = sub[sub[id_col].notna()].copy()
        tr = sub[sub["season"] <= train_max_season]
        te = sub[sub["season"] > train_max_season]
        mdl = LGBMRegressor(
            n_estimators=120, learning_rate=0.03, num_leaves=11, min_child_samples=35,
            reg_lambda=10.0, random_state=42, verbose=-1,
        ).fit(tr[feats].to_numpy(float), tr["ret_yds"].to_numpy(float))
        pred_te = mdl.predict(te[feats].to_numpy(float)) if len(te) else np.array([])
        base_te = np.full(len(te), float(tr["ret_yds"].mean()))
        mae_m = float(np.mean(np.abs(te["ret_yds"].to_numpy(float) - pred_te))) if len(te) else float("nan")
        mae_b = float(np.mean(np.abs(te["ret_yds"].to_numpy(float) - base_te))) if len(te) else float("nan")

        sub["xret"] = mdl.predict(sub[feats].to_numpy(float))
        sub["ret_oe"] = sub["ret_yds"] - sub["xret"]
        tr_sub = sub[sub["season"] <= train_max_season]
        k_eb = float(estimate_eb_k_prior(tr_sub, id_col, "ret_oe", min_n=10, fallback=60.0))

        max_s = int(sub["season"].max())
        sub["w_t"] = _season_decay(sub["season"].to_numpy(), max_s, hl=1.5)
        rows = []
        for pid, grp in sub.groupby(id_col):
            w = grp["w_t"].to_numpy(float)
            n_eff = float(w.sum())
            if n_eff < 8.0:
                continue
            oe_raw = float(np.sum(w * grp["ret_oe"].to_numpy(float)) / n_eff)
            oe_eb = (n_eff * oe_raw) / (n_eff + k_eb)
            last_r = grp.sort_values(["season", "week"]).iloc[-1]
            rows.append({
                "player_id": str(pid),
                "player_name": str(last_r[name_col]) if pd.notna(last_r[name_col]) else str(pid),
                "role": role_label,
                "last_team": TEAM_MAP.get(str(last_r[team_col]), str(last_r[team_col])),
                "last_season": int(last_r["season"]),
                "returns_eff": round(n_eff, 1),
                "avg_ret_yds": round(float(np.sum(w * grp["ret_yds"].to_numpy(float)) / n_eff), 1),
                "ret_yds_oe_per_att": round(oe_eb, 2),
                "ret_pts_per_game": round(oe_eb * epa_per_yd * ret_per_g_starter, 3),
            })
        out_df = pd.DataFrame(rows).sort_values("ret_pts_per_game", ascending=False).reset_index(drop=True)
        return {"n_oos": int(len(te)), "mae_model": round(mae_m, 3), "mae_base": round(mae_b, 3), "eb_k": round(k_eb, 1)}, out_df

    kr_sub = df[
        (df["kickoff_attempt"] == 1)
        & (df.get("touchback", 0).fillna(0) == 0)
        & (df.get("kickoff_fair_catch", 0).fillna(0) == 0)
    ].copy()
    pr_sub = df[
        (df["punt_attempt"] == 1)
        & (df.get("touchback", 0).fillna(0) == 0)
        & (df.get("punt_fair_catch", 0).fillna(0) == 0)
        & (df.get("punt_downed", 0).fillna(0) == 0)
        & (df.get("punt_out_of_bounds", 0).fillna(0) == 0)
    ].copy()
    # In nflverse play_by_play: kickoff receiving/returning team = posteam; punt returning team = defteam!
    kr_oos, kr_df = _fit_and_rate(kr_sub, "kickoff_returner_player_id", "kickoff_returner_player_name", ["kdist", "is_dynamic_ko", "is_dome", "wind_f"], 0.062, 2.0, "KR", "posteam")
    pr_oos, pr_df = _fit_and_rate(pr_sub, "punt_returner_player_id", "punt_returner_player_name", ["kdist", "yl100", "is_dome", "wind_f"], 0.065, 2.0, "PR", "defteam")

    return {"xkr": kr_oos, "xpr": pr_oos}, kr_df, pr_df
