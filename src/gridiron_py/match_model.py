"""Strictly causal NFL Weather- & QB-Adjusted Totals & Spreads model benchmarked vs Vegas closing lines."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm


MATCH_FEATS: tuple[str, ...] = (
    "h_off_ewma",
    "a_off_ewma",
    "h_def_ewma",
    "a_def_ewma",
    "h_qb_epa",
    "a_qb_epa",
    "is_dome",
    "outdoor_wind",
    "outdoor_cold",
    "div_game",
    "rest_diff",
    "both_short_rest",
)


@dataclass
class NFLMatchModel:
    tot_coef: np.ndarray
    tot_int: float
    tot_mu: np.ndarray
    tot_sd: np.ndarray
    tot_resid_sd: float
    mgn_coef: np.ndarray
    mgn_int: float
    mgn_mu: np.ndarray
    mgn_sd: np.ndarray
    mgn_resid_sd: float

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X = df[list(MATCH_FEATS)].to_numpy(dtype=np.float64)
        Xt = np.nan_to_num((X - self.tot_mu) / self.tot_sd, nan=0.0)
        Xm = np.nan_to_num((X - self.mgn_mu) / self.mgn_sd, nan=0.0)
        return self.tot_int + Xt @ self.tot_coef, self.mgn_int + Xm @ self.mgn_coef


def _ewma(vals: list[float], hl: float, prior: float, k: float) -> float:
    if not vals:
        return prior
    arr = np.asarray(vals[-32:], dtype=np.float64)
    w = np.power(0.5, np.arange(len(arr) - 1, -1, -1, dtype=np.float64) / hl)
    return float((np.sum(w * arr) + k * prior) / (np.sum(w) + k))


def build_nfl_match_features(
    games: pd.DataFrame,
    player_week: pd.DataFrame | None = None,
    *,
    min_season: int = 2018,
) -> pd.DataFrame:
    """Build strictly causal pre-game NFL match features (gameday < current_gameday)."""
    g = games.copy()
    g["season"] = pd.to_numeric(g["season"], errors="coerce")
    g = g[g["season"] >= min_season].copy()
    g["gameday_dt"] = pd.to_datetime(g["gameday"]).dt.normalize()
    g = g[g["gameday_dt"].notna() & g["home_score"].notna() & g["away_score"].notna()].copy()
    g = g.sort_values(["gameday_dt", "game_id"]).reset_index(drop=True)

    # Pre-index causal QB passing EPA per (game_id, qb_id) if player_week available
    qb_epa_by_gp: dict[tuple[str, str], float] = {}
    if player_week is not None and not player_week.empty and {"game_id", "player_id", "passing_epa"}.issubset(player_week.columns):
        qbs = player_week[player_week["position"] == "QB"][["game_id", "player_id", "passing_epa"]].dropna()
        for gid, pid, epa in zip(qbs["game_id"], qbs["player_id"], qbs["passing_epa"]):
            qb_epa_by_gp[(str(gid), str(pid))] = float(epa)

    tm_pf: dict[str, list[float]] = defaultdict(list)
    tm_pa: dict[str, list[float]] = defaultdict(list)
    qb_epa_hist: dict[str, list[float]] = defaultdict(list)

    rows: list[dict[str, Any]] = []
    for _, day_grp in g.groupby("gameday_dt", sort=True):
        for r in day_grp.itertuples(index=False):
            ht, at = str(r.home_team), str(r.away_team)
            hqb, aqb = str(r.home_qb_id or ""), str(r.away_qb_id or "")
            is_dome = 1.0 if str(r.roof or "").lower() in ("dome", "closed") else 0.0
            wind_v = float(r.wind) if pd.notna(r.wind) else 6.0
            temp_v = float(r.temp) if pd.notna(r.temp) else 65.0
            h_rest = float(r.home_rest) if pd.notna(r.home_rest) else 7.0
            a_rest = float(r.away_rest) if pd.notna(r.away_rest) else 7.0
            rows.append({
                "game_id": str(r.game_id),
                "season": int(r.season),
                "week": int(r.week),
                "gameday_dt": r.gameday_dt,
                "home_team": ht,
                "away_team": at,
                "actual_total": float(r.home_score + r.away_score),
                "actual_margin": float(r.home_score - r.away_score),
                "total_line": float(r.total_line) if pd.notna(r.total_line) else np.nan,
                "spread_line": float(r.spread_line) if pd.notna(r.spread_line) else np.nan,
                "h_off_ewma": _ewma(tm_pf[ht], 10.0, 22.0, 4.0),
                "a_off_ewma": _ewma(tm_pf[at], 10.0, 22.0, 4.0),
                "h_def_ewma": _ewma(tm_pa[ht], 10.0, 22.0, 4.0),
                "a_def_ewma": _ewma(tm_pa[at], 10.0, 22.0, 4.0),
                "h_qb_epa": _ewma(qb_epa_hist[hqb], 12.0, 0.0, 5.0) if hqb else 0.0,
                "a_qb_epa": _ewma(qb_epa_hist[aqb], 12.0, 0.0, 5.0) if aqb else 0.0,
                "is_dome": is_dome,
                "outdoor_wind": 0.0 if is_dome > 0.5 else float(np.clip(wind_v, 0.0, 35.0)),
                "outdoor_cold": 0.0 if is_dome > 0.5 else float(max(0.0, 45.0 - temp_v)),
                "div_game": float(r.div_game) if pd.notna(r.div_game) else 0.0,
                "rest_diff": h_rest - a_rest,
                "both_short_rest": 1.0 if (h_rest <= 5 and a_rest <= 5) else 0.0,
            })
        for r in day_grp.itertuples(index=False):
            ht, at = str(r.home_team), str(r.away_team)
            tm_pf[ht].append(float(r.home_score)); tm_pa[ht].append(float(r.away_score))
            tm_pf[at].append(float(r.away_score)); tm_pa[at].append(float(r.home_score))
            gid = str(r.game_id)
            for qb_id in (str(r.home_qb_id or ""), str(r.away_qb_id or "")):
                if (gid, qb_id) in qb_epa_by_gp:
                    qb_epa_hist[qb_id].append(qb_epa_by_gp[(gid, qb_id)])
    return pd.DataFrame(rows)


def fit_nfl_match_model(mdf: pd.DataFrame, *, train_max_season: int = 2024, alpha: float = 80.0) -> NFLMatchModel:
    tr = mdf[(mdf["season"] >= 2019) & (mdf["season"] <= train_max_season)].copy()
    X = tr[list(MATCH_FEATS)].to_numpy(dtype=np.float64)
    mu = np.nanmean(X, axis=0)
    sd = np.maximum(1e-6, np.nanstd(X, axis=0))
    Xs = np.nan_to_num((X - mu) / sd, nan=0.0)
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])

    yt = tr["actual_total"].to_numpy(dtype=np.float64)
    ym_t = float(np.mean(yt))
    wt = np.linalg.solve(A, Xs.T @ (yt - ym_t))
    tot_rsd = float(np.std(yt - (ym_t + Xs @ wt)))

    ymg = tr["actual_margin"].to_numpy(dtype=np.float64)
    ym_m = float(np.mean(ymg))
    wm = np.linalg.solve(A, Xs.T @ (ymg - ym_m))
    mgn_rsd = float(np.std(ymg - (ym_m + Xs @ wm)))

    return NFLMatchModel(
        tot_coef=wt, tot_int=ym_t, tot_mu=mu, tot_sd=sd, tot_resid_sd=max(5.0, tot_rsd),
        mgn_coef=wm, mgn_int=ym_m, mgn_mu=mu, mgn_sd=sd, mgn_resid_sd=max(5.0, mgn_rsd),
    )


def evaluate_nfl_match_oos(model: NFLMatchModel, mdf: pd.DataFrame, *, test_min_season: int = 2025) -> dict[str, Any]:
    te = mdf[(mdf["season"] >= test_min_season) & mdf["total_line"].notna() & mdf["spread_line"].notna()].copy()
    ptot, pmgn = model.predict(te)
    # High-wind outdoor slice (wind >= 14 mph)
    hw = te["outdoor_wind"].to_numpy(float) >= 14.0
    under_hit_all = float((te["actual_total"].to_numpy(float) < te["total_line"].to_numpy(float)).mean())
    under_hit_hw = float((te.loc[hw, "actual_total"] < te.loc[hw, "total_line"]).mean()) if hw.sum() >= 10 else np.nan
    return {
        "n_games": int(len(te)),
        "total_mae_model": round(float(np.mean(np.abs(te["actual_total"] - ptot))), 3),
        "total_mae_vegas": round(float(np.mean(np.abs(te["actual_total"] - te["total_line"]))), 3),
        "margin_mae_model": round(float(np.mean(np.abs(te["actual_margin"] - pmgn))), 3),
        "margin_mae_vegas": round(float(np.mean(np.abs(te["actual_margin"] - te["spread_line"]))), 3),
        "n_high_wind": int(hw.sum()),
        "under_rate_all": round(100.0 * under_hit_all, 1),
        "under_rate_high_wind": round(100.0 * under_hit_hw, 1) if np.isfinite(under_hit_hw) else None,
        "wind_coef_pts": round(float(model.tot_coef[MATCH_FEATS.index("outdoor_wind")]), 3),
    }
