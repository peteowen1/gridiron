"""Strictly causal NFL player-level prop projection engine (Passing/Rushing/Receiving Yards, Receptions, Anytime TD).

Every player, snap-share, target-share, opponent defense, and teammate-out usage redistribution
feature is computed strictly from games with ``gameday < current_gameday`` (zero future leakage).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

PROP_SPECS: dict[str, dict[str, Any]] = {
    "passing_yards": {"positions": ("QB",), "min_prev_games": 2, "kind": "continuous"},
    "rushing_yards": {"positions": ("RB", "QB"), "min_prev_games": 2, "kind": "continuous"},
    "receiving_yards": {"positions": ("WR", "TE", "RB"), "min_prev_games": 2, "kind": "continuous"},
    "receptions": {"positions": ("WR", "TE", "RB"), "min_prev_games": 2, "kind": "continuous"},
    "anytime_td": {"positions": ("RB", "WR", "TE", "QB"), "min_prev_games": 2, "kind": "binary"},
}

FEATURE_COLS: tuple[str, ...] = (
    "stat_ewma_fast",
    "stat_ewma_slow",
    "snap_ewma_fast",
    "snap_ewma_slow",
    "tshare_ewma",
    "wopr_ewma",
    "carry_ewma",
    "att_ewma",
    "td_ewma",
    "opp_allow_ewma",
    "missing_team_tshare",
    "missing_team_carries",
    "vegas_total",
    "team_implied_pts",
    "team_spread",
    "is_home",
    "is_dome",
    "outdoor_wind",
    "outdoor_cold",
    "rest_diff",
)


@dataclass(frozen=True)
class NFLPropConfig:
    fast_hl: float = 4.0
    slow_hl: float = 16.0
    prior_k_fast: float = 3.0
    prior_k_slow: float = 6.0
    ridge_alpha: float = 50.0
    logit_l2: float = 40.0


@dataclass
class LinearHead:
    coef: np.ndarray
    intercept: float
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    resid_sd: float
    kind: str  # "continuous" or "binary"

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.feat_mu) / self.feat_sd
        z = self.intercept + Xs @ self.coef
        if self.kind == "binary":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        return np.maximum(0.0, z)


@dataclass
class NFLPropModels:
    config: NFLPropConfig
    heads: dict[str, LinearHead]
    feature_cols: tuple[str, ...] = FEATURE_COLS


def _ewma(vals: list[float], hl: float, prior: float, k: float) -> float:
    if not vals:
        return prior
    arr = np.asarray(vals[-40:], dtype=np.float64)
    w = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=np.float64) / hl)
    return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> LinearHead:
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    ym = float(np.mean(y))
    yc = y - ym
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    w = np.linalg.solve(A, Xs.T @ yc)
    pred = np.maximum(0.0, ym + Xs @ w)
    resid_sd = float(np.std(y - pred))
    return LinearHead(coef=w, intercept=ym, feat_mu=mu, feat_sd=sd, resid_sd=max(1.0, resid_sd), kind="continuous")


def _fit_logit(X: np.ndarray, y: np.ndarray, l2: float) -> LinearHead:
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
    return LinearHead(coef=w_opt[1:], intercept=float(w_opt[0]), feat_mu=mu, feat_sd=sd, resid_sd=0.0, kind="binary")


def predict_over_prob(pred_mu: float, pred_sd: float, line: float) -> float:
    """Return P(stat > line) under calibrated normal approximation (clipped to [0.01, 0.99])."""
    sd = max(0.5, float(pred_sd))
    p = float(1.0 - norm.cdf((float(line) - float(pred_mu)) / sd))
    return float(np.clip(p, 0.01, 0.99))


def build_causal_nfl_player_features(
    player_week: pd.DataFrame,
    games: pd.DataFrame,
    snap_counts: pd.DataFrame | None = None,
    injuries: pd.DataFrame | None = None,
    config: NFLPropConfig | None = None,
) -> pd.DataFrame:
    """Construct strictly causal pre-game NFL player-week feature table (gameday < current_gameday)."""
    cfg = config or NFLPropConfig()

    g = games.copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"]).dt.normalize()
    g = g[g["gameday_dt"].notna()].copy()
    g["is_dome"] = g["roof"].astype(str).str.lower().isin(["dome", "closed"]).astype(float)
    wind_raw = pd.to_numeric(g["wind"], errors="coerce").fillna(6.0)
    temp_raw = pd.to_numeric(g["temp"], errors="coerce").fillna(65.0)
    g["outdoor_wind"] = np.where(g["is_dome"] > 0.5, 0.0, np.clip(wind_raw, 0.0, 35.0))
    g["outdoor_cold"] = np.where(g["is_dome"] > 0.5, 0.0, np.maximum(0.0, 45.0 - temp_raw))
    g["total_line_f"] = pd.to_numeric(g["total_line"], errors="coerce").fillna(44.5)
    # nflverse spread_line > 0 means home team is favored by spread_line points
    g["spread_line_f"] = pd.to_numeric(g["spread_line"], errors="coerce").fillna(0.0)
    g["home_rest_f"] = pd.to_numeric(g["home_rest"], errors="coerce").fillna(7.0)
    g["away_rest_f"] = pd.to_numeric(g["away_rest"], errors="coerce").fillna(7.0)

    g_cols = [
        "game_id", "season", "week", "gameday_dt", "home_team", "away_team",
        "is_dome", "outdoor_wind", "outdoor_cold", "total_line_f", "spread_line_f",
        "home_rest_f", "away_rest_f",
    ]
    g_sub = g[g_cols].drop_duplicates("game_id")

    pw = player_week.copy()
    pw = pw[pw["position"].isin(["QB", "RB", "WR", "TE"])].copy()
    for c in (
        "passing_yards", "rushing_yards", "receiving_yards", "receptions", "targets",
        "carries", "attempts", "rushing_tds", "receiving_tds", "target_share", "wopr",
    ):
        pw[c] = pd.to_numeric(pw[c], errors="coerce").fillna(0.0) if c in pw.columns else 0.0
    pw["anytime_td"] = ((pw["rushing_tds"] + pw["receiving_tds"]) >= 1.0).astype(float)

    # Merge exact game context on (season, week, team) or game_id
    if "game_id" in pw.columns and pw["game_id"].notna().any():
        df = pw.merge(g_sub, on=["game_id", "season", "week"], how="inner")
    else:
        g_h = g_sub.assign(team=g_sub["home_team"])
        g_a = g_sub.assign(team=g_sub["away_team"])
        df = pw.merge(pd.concat([g_h, g_a], ignore_index=True), on=["season", "week", "team"], how="inner")

    df["is_home"] = (df["team"] == df["home_team"]).astype(float)
    df["team_spread"] = np.where(df["is_home"] > 0.5, df["spread_line_f"], -df["spread_line_f"])
    df["team_implied_pts"] = 0.5 * df["total_line_f"] + 0.5 * df["team_spread"]
    df["rest_diff"] = np.where(
        df["is_home"] > 0.5, df["home_rest_f"] - df["away_rest_f"], df["away_rest_f"] - df["home_rest_f"]
    )

    # Merge snap_counts (offense_pct)
    if snap_counts is not None and not snap_counts.empty and "gsis_id" in snap_counts.columns:
        sc = snap_counts[["game_id", "gsis_id", "offense_pct"]].dropna(subset=["gsis_id"]).copy()
        sc["offense_pct"] = pd.to_numeric(sc["offense_pct"], errors="coerce").fillna(0.0)
        sc = sc.groupby(["game_id", "gsis_id"], as_index=False)["offense_pct"].max()
        df = df.merge(sc, left_on=["game_id", "player_id"], right_on=["game_id", "gsis_id"], how="left")
        df["offense_pct"] = df["offense_pct"].fillna(0.0)
    else:
        df["offense_pct"] = 0.0

    # Pre-index weekly OUT injuries by (season, week, team) -> set of out player_ids
    out_by_swt: dict[tuple[int, int, str], set[str]] = defaultdict(set)
    if injuries is not None and not injuries.empty and {"season", "week", "team", "gsis_id", "report_status"}.issubset(injuries.columns):
        inj_out = injuries[injuries["report_status"].astype(str).str.lower().isin(["out", "doubtful"])]
        for s_v, w_v, t_v, gid in zip(inj_out["season"], inj_out["week"], inj_out["team"], inj_out["gsis_id"]):
            if pd.notna(gid):
                out_by_swt[(int(s_v), int(w_v), str(t_v))].add(str(gid))

    df = df.sort_values(["gameday_dt", "game_id", "player_id"]).reset_index(drop=True)

    # Strictly causal expanding states updated ONLY AFTER each gameday completes!
    p_hist: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    opp_pass_hist: dict[str, list[float]] = defaultdict(list)
    opp_rush_hist: dict[str, list[float]] = defaultdict(list)
    opp_rec_hist: dict[str, list[float]] = defaultdict(list)
    opp_td_hist: dict[str, list[float]] = defaultdict(list)

    pos_priors = {
        "QB": {"passing_yards": 225.0, "rushing_yards": 18.0, "receiving_yards": 0.0, "receptions": 0.0, "anytime_td": 0.14},
        "RB": {"passing_yards": 0.0, "rushing_yards": 42.0, "receiving_yards": 16.0, "receptions": 2.0, "anytime_td": 0.34},
        "WR": {"passing_yards": 0.0, "rushing_yards": 2.0, "receiving_yards": 40.0, "receptions": 3.1, "anytime_td": 0.24},
        "TE": {"passing_yards": 0.0, "rushing_yards": 0.5, "receiving_yards": 28.0, "receptions": 2.5, "anytime_td": 0.20},
    }

    # Track last causal target_share & carries per player for teammate-out redistribution
    last_tshare: dict[str, float] = {}
    last_carries: dict[str, float] = {}

    out_rows: list[dict[str, Any]] = []
    for gday, day_grp in df.groupby("gameday_dt", sort=True):
        # 1) Emit strictly causal pre-game features for every player on gday
        for r in day_grp.itertuples(index=False):
            pid = str(r.player_id)
            pos = str(r.position)
            opp = str(r.opponent_team)
            tm = str(r.team)
            h = p_hist[pid]
            n_prev = len(h["snap"])

            # Teammate-out usage redistribution (strictly from pre-game OUT report + prior player usage!)
            out_pids = out_by_swt.get((int(r.season), int(r.week), tm), set())
            miss_ts = sum(last_tshare.get(op, 0.0) for op in out_pids if op != pid)
            miss_cr = sum(last_carries.get(op, 0.0) for op in out_pids if op != pid)

            snap_f = _ewma(h["snap"], cfg.fast_hl, 0.40, cfg.prior_k_fast)
            snap_s = _ewma(h["snap"], cfg.slow_hl, 0.40, cfg.prior_k_slow)
            tsh = _ewma(h["tshare"], cfg.fast_hl, 0.10, cfg.prior_k_fast)
            wopr = _ewma(h["wopr"], cfg.fast_hl, 0.15, cfg.prior_k_fast)
            car = _ewma(h["carries"], cfg.fast_hl, 6.0 if pos == "RB" else 1.0, cfg.prior_k_fast)
            att = _ewma(h["attempts"], cfg.fast_hl, 30.0 if pos == "QB" else 0.0, cfg.prior_k_fast)
            td_e = _ewma(h["td"], cfg.slow_hl, pos_priors[pos]["anytime_td"], cfg.prior_k_slow)

            opp_pass = _ewma(opp_pass_hist[opp], 10.0, 225.0, 5.0)
            opp_rush = _ewma(opp_rush_hist[opp], 10.0, 112.0, 5.0)
            opp_rec = _ewma(opp_rec_hist[opp], 10.0, 235.0, 5.0)
            opp_td = _ewma(opp_td_hist[opp], 10.0, 2.2, 5.0)

            base_rec = {
                "game_id": r.game_id,
                "season": int(r.season),
                "week": int(r.week),
                "gameday_dt": r.gameday_dt,
                "player_id": pid,
                "player_name": str(getattr(r, "player_display_name", getattr(r, "player_name", pid))),
                "position": pos,
                "team": tm,
                "opponent_team": opp,
                "n_prev_games": n_prev,
                "snap_ewma_fast": snap_f,
                "snap_ewma_slow": snap_s,
                "tshare_ewma": tsh,
                "wopr_ewma": wopr,
                "carry_ewma": car,
                "att_ewma": att,
                "td_ewma": td_e,
                "missing_team_tshare": min(0.65, miss_ts),
                "missing_team_carries": min(25.0, miss_cr),
                "vegas_total": float(r.total_line_f),
                "team_implied_pts": float(r.team_implied_pts),
                "team_spread": float(r.team_spread),
                "is_home": float(r.is_home),
                "is_dome": float(r.is_dome),
                "outdoor_wind": float(r.outdoor_wind),
                "outdoor_cold": float(r.outdoor_cold),
                "rest_diff": float(r.rest_diff),
                "opp_pass_allow": opp_pass,
                "opp_rush_allow": opp_rush,
                "opp_rec_allow": opp_rec,
                "opp_td_allow": opp_td,
                # Per-stat causal EWMA baselines + actual targets
                "passing_yards_fast": _ewma(h["passing_yards"], cfg.fast_hl, pos_priors[pos]["passing_yards"], cfg.prior_k_fast),
                "passing_yards_slow": _ewma(h["passing_yards"], cfg.slow_hl, pos_priors[pos]["passing_yards"], cfg.prior_k_slow),
                "rushing_yards_fast": _ewma(h["rushing_yards"], cfg.fast_hl, pos_priors[pos]["rushing_yards"], cfg.prior_k_fast),
                "rushing_yards_slow": _ewma(h["rushing_yards"], cfg.slow_hl, pos_priors[pos]["rushing_yards"], cfg.prior_k_slow),
                "receiving_yards_fast": _ewma(h["receiving_yards"], cfg.fast_hl, pos_priors[pos]["receiving_yards"], cfg.prior_k_fast),
                "receiving_yards_slow": _ewma(h["receiving_yards"], cfg.slow_hl, pos_priors[pos]["receiving_yards"], cfg.prior_k_slow),
                "receptions_fast": _ewma(h["receptions"], cfg.fast_hl, pos_priors[pos]["receptions"], cfg.prior_k_fast),
                "receptions_slow": _ewma(h["receptions"], cfg.slow_hl, pos_priors[pos]["receptions"], cfg.prior_k_slow),
                "anytime_td_fast": _ewma(h["td"], cfg.fast_hl, pos_priors[pos]["anytime_td"], cfg.prior_k_fast),
                "anytime_td_slow": td_e,
                "passing_yards": float(r.passing_yards),
                "rushing_yards": float(r.rushing_yards),
                "receiving_yards": float(r.receiving_yards),
                "receptions": float(r.receptions),
                "anytime_td": float(r.anytime_td),
            }
            out_rows.append(base_rec)

        # 2) Update strictly causal states ONLY AFTER gday finishes
        # Team-game opponent defense totals
        opp_pass_g: dict[tuple[str, str], float] = defaultdict(float)
        opp_rush_g: dict[tuple[str, str], float] = defaultdict(float)
        opp_rec_g: dict[tuple[str, str], float] = defaultdict(float)
        opp_td_g: dict[tuple[str, str], float] = defaultdict(float)
        for r in day_grp.itertuples(index=False):
            pid = str(r.player_id)
            h = p_hist[pid]
            h["snap"].append(float(r.offense_pct))
            h["tshare"].append(float(r.target_share))
            h["wopr"].append(float(r.wopr))
            h["carries"].append(float(r.carries))
            h["attempts"].append(float(r.attempts))
            h["passing_yards"].append(float(r.passing_yards))
            h["rushing_yards"].append(float(r.rushing_yards))
            h["receiving_yards"].append(float(r.receiving_yards))
            h["receptions"].append(float(r.receptions))
            h["td"].append(float(r.anytime_td))
            last_tshare[pid] = _ewma(h["tshare"], cfg.fast_hl, 0.0, 2.0)
            last_carries[pid] = _ewma(h["carries"], cfg.fast_hl, 0.0, 2.0)
            gk = (str(r.game_id), str(r.opponent_team))
            opp_pass_g[gk] += float(r.passing_yards)
            opp_rush_g[gk] += float(r.rushing_yards)
            opp_rec_g[gk] += float(r.receiving_yards)
            opp_td_g[gk] += float(r.rushing_tds + r.receiving_tds)
        for (_, opp), v in opp_pass_g.items():
            opp_pass_hist[opp].append(v)
        for (_, opp), v in opp_rush_g.items():
            opp_rush_hist[opp].append(v)
        for (_, opp), v in opp_rec_g.items():
            opp_rec_hist[opp].append(v)
        for (_, opp), v in opp_td_g.items():
            opp_td_hist[opp].append(v)

    return pd.DataFrame(out_rows)


def _prop_feature_matrix(df: pd.DataFrame, prop: str) -> np.ndarray:
    opp_col = {
        "passing_yards": "opp_pass_allow",
        "rushing_yards": "opp_rush_allow",
        "receiving_yards": "opp_rec_allow",
        "receptions": "opp_rec_allow",
        "anytime_td": "opp_td_allow",
    }[prop]
    cols = [
        f"{prop}_fast",
        f"{prop}_slow",
        "snap_ewma_fast",
        "snap_ewma_slow",
        "tshare_ewma",
        "wopr_ewma",
        "carry_ewma",
        "att_ewma",
        "td_ewma",
        opp_col,
        "missing_team_tshare",
        "missing_team_carries",
        "vegas_total",
        "team_implied_pts",
        "team_spread",
        "is_home",
        "is_dome",
        "outdoor_wind",
        "outdoor_cold",
        "rest_diff",
    ]
    return df[cols].to_numpy(dtype=np.float64)


def fit_nfl_player_prop_models(
    feat_df: pd.DataFrame,
    *,
    train_max_season: int = 2024,
    config: NFLPropConfig | None = None,
) -> NFLPropModels:
    """Fit all 5 NFL player prop heads strictly on seasons <= train_max_season."""
    cfg = config or NFLPropConfig()
    heads: dict[str, LinearHead] = {}
    for prop, spec in PROP_SPECS.items():
        sub = feat_df[
            (feat_df["season"] <= train_max_season)
            & (feat_df["position"].isin(spec["positions"]))
            & (feat_df["n_prev_games"] >= spec["min_prev_games"])
        ].copy()
        if prop == "passing_yards":
            sub = sub[sub["att_ewma"] >= 10.0]
        elif prop == "rushing_yards":
            sub = sub[sub["carry_ewma"] >= 4.0]
        elif prop in ("receiving_yards", "receptions"):
            sub = sub[sub["tshare_ewma"] >= 0.08]
        else:
            sub = sub[(sub["snap_ewma_fast"] >= 0.25) | (sub["carry_ewma"] >= 4.0) | (sub["tshare_ewma"] >= 0.08)]
        X = _prop_feature_matrix(sub, prop)
        y = sub[prop].to_numpy(dtype=np.float64)
        if spec["kind"] == "binary":
            heads[prop] = _fit_logit(X, y, l2=cfg.logit_l2)
        else:
            heads[prop] = _fit_ridge(X, y, alpha=cfg.ridge_alpha)
    return NFLPropModels(config=cfg, heads=heads)


def evaluate_nfl_player_props_oos(
    models: NFLPropModels,
    feat_df: pd.DataFrame,
    *,
    test_min_season: int = 2025,
) -> pd.DataFrame:
    """Evaluate all 5 NFL player props strictly out-of-sample on seasons >= test_min_season."""
    rows = []
    for prop, spec in PROP_SPECS.items():
        sub = feat_df[
            (feat_df["season"] >= test_min_season)
            & (feat_df["position"].isin(spec["positions"]))
            & (feat_df["n_prev_games"] >= spec["min_prev_games"])
        ].copy()
        if prop == "passing_yards":
            sub = sub[sub["att_ewma"] >= 10.0]
        elif prop == "rushing_yards":
            sub = sub[sub["carry_ewma"] >= 4.0]
        elif prop in ("receiving_yards", "receptions"):
            sub = sub[sub["tshare_ewma"] >= 0.08]
        else:
            sub = sub[(sub["snap_ewma_fast"] >= 0.25) | (sub["carry_ewma"] >= 4.0) | (sub["tshare_ewma"] >= 0.08)]
        X = _prop_feature_matrix(sub, prop)
        y = sub[prop].to_numpy(dtype=np.float64)
        pred = models.heads[prop].predict(X)
        base = sub[f"{prop}_slow"].to_numpy(dtype=np.float64)
        if spec["kind"] == "binary":
            pm = np.clip(pred, 1e-4, 1.0 - 1e-4)
            pb = np.clip(base, 1e-4, 1.0 - 1e-4)
            ll_m = float(-np.mean(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm)))
            ll_b = float(-np.mean(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb)))
            rows.append({
                "prop": prop, "n": len(sub), "metric": "LogLoss",
                "model": round(ll_m, 5), "baseline": round(ll_b, 5), "delta": round(ll_m - ll_b, 5),
                "resid_sd": None,
            })
        else:
            mae_m = float(np.mean(np.abs(y - pred)))
            mae_b = float(np.mean(np.abs(y - base)))
            rmse_m = float(np.sqrt(np.mean((y - pred) ** 2)))
            rmse_b = float(np.sqrt(np.mean((y - base) ** 2)))
            rows.append({
                "prop": prop, "n": len(sub), "metric": "MAE (RMSE)",
                "model": round(mae_m, 3), "baseline": round(mae_b, 3), "delta": round(mae_m - mae_b, 3),
                "rmse_model": round(rmse_m, 3), "rmse_base": round(rmse_b, 3),
                "resid_sd": round(models.heads[prop].resid_sd, 2),
            })
    return pd.DataFrame(rows)
