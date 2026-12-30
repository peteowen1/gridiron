"""Correlated NFL Same-Game Multi (SGP) Joint Player-Prop Gaussian Copula Engine.

Strictly causal (Train <= 2024 -> Locked OOS 2025-2026):
  1. Converts every player prop outcome into its Probability Integral Transform (PIT)
     ``u = F(y | x)`` under our calibrated PropHead distributions (Normal, 50/50 Normal+Gamma,
     NegBin, Bernoulli latent probit), then maps to latent Gaussian residuals ``z = Phi^-1(u)``.
  2. Estimates the shrunk role-to-role residual correlation matrix ``R`` across:
       - Same-player pairs: (QB PassYds, QB PassTD), (WR1 RecYds, WR1 Rec), (WR1 RecYds, WR1 TD),
         (RB RushYds, RB TD), (RB RushYds, RB RecYds)
       - Same-team cross-player pairs: (QB PassYds, WR1/WR2/TE1 RecYds), (QB PassTD, WR1/TE1 TD),
         (QB PassYds, RB RushYds), (WR1 RecYds, WR2 RecYds)
       - Cross-team shootout/script pairs: (Home QB PassYds, Away QB PassYds),
         (Home RB RushYds, Away QB PassYds), (Home WR1 RecYds, Away WR1 RecYds)
  3. Prices arbitrary 2-leg (exact BVN CDF) and k-leg (antithetic Gaussian copula MC) joint
     Same-Game Multi probabilities ``P(Leg_1 AND ... AND Leg_k)`` and verifies locked 2025-2026
     OOS Joint LogLoss, Brier, and calibration against the naive independent product ``prod(p_i)``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, norm

from .distributions import (
    gamma_over_prob,
    negbin_over_prob,
    normal_gamma_over_prob,
    normal_over_prob,
)
from .evaluation import binary_logloss, paired_bootstrap_diff
from .player_props import (
    NFLPropModels,
    _prop_feature_matrix,
    _prop_filter,
)

# Canonical team-slot x prop leg keys tracked in the SGP copula
SGP_SLOTS: tuple[str, ...] = (
    "QB_py", "QB_ptd",
    "WR1_rcy", "WR1_rec", "WR1_td",
    "WR2_rcy", "WR2_rec", "WR2_td",
    "TE1_rcy", "TE1_rec", "TE1_td",
    "RB1_ry", "RB1_rcy", "RB1_td",
)

# Full 28-node game-level vector: team A (home) slots + team B (away) slots
TEAM_MAP: dict[str, str] = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


@dataclass
class NFLSGPCopulaModel:
    """Calibrated positive-definite Gaussian copula for NFL Same-Game Multi pricing."""

    slot_names: tuple[str, ...]
    same_team_corr: np.ndarray        # (14, 14) PSD correlation matrix within one team
    cross_team_corr: np.ndarray       # (14, 14) symmetric cross-team correlation block
    full_game_corr: np.ndarray        # (28, 28) exact symmetric PSD block matrix [[S, C], [C^T, S]]
    shrink_lambda: float
    pair_counts: dict[tuple[str, str], int]
    train_max_season: int

    def get_pair_rho(self, slot_a: str, slot_b: str, same_team: bool = True) -> float:
        idx = {s: i for i, s in enumerate(self.slot_names)}
        if slot_a not in idx or slot_b not in idx:
            return 0.0
        ia, ib = idx[slot_a], idx[slot_b]
        if same_team:
            return float(self.same_team_corr[ia, ib])
        return float(self.cross_team_corr[ia, ib])

    def price_joint_prob(
        self,
        leg_probs: Sequence[float],
        leg_slots: Sequence[str],
        leg_teams: Sequence[str],
        *,
        leg_directions: Sequence[str] | None = None,
        n_mc: int = 25_000,
        seed: int = 42,
    ) -> dict[str, float]:
        """Compute exact/MC correlated joint probability ``P(all legs hit)`` vs independent product.

        ``leg_directions`` defaults to ``"over"`` for every leg; pass ``"under"`` to flip the
        sign of that leg's latent Gaussian variable (exact copula symmetry!).
        """
        k = len(leg_probs)
        probs = np.clip(np.asarray(leg_probs, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        p_ind = float(np.prod(probs))
        if k <= 1:
            return {
                "p_joint": p_ind,
                "p_indep": p_ind,
                "corr_multiplier": 1.0,
                "fair_odds_joint": round(1.0 / max(1e-4, p_ind), 3),
                "fair_odds_indep": round(1.0 / max(1e-4, p_ind), 3),
            }

        dirs = [str(d).lower() for d in (leg_directions or ["over"] * k)]
        signs = np.array([-1.0 if d in ("under", "no") else 1.0 for d in dirs], dtype=np.float64)

        # Build k x k correlation submatrix from canonical PSD game matrix
        R = np.eye(k, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                same_tm = str(leg_teams[i]) == str(leg_teams[j])
                rho = self.get_pair_rho(str(leg_slots[i]), str(leg_slots[j]), same_team=same_tm)
                rho_signed = float(np.clip(rho * signs[i] * signs[j], -0.95, 0.95))
                R[i, j] = R[j, i] = rho_signed

        # Ensure strict PSD
        eigvals, eigvecs = np.linalg.eigh(R)
        if np.min(eigvals) < 1e-5:
            eigvals = np.maximum(eigvals, 1e-5)
            R = eigvecs @ np.diag(eigvals) @ eigvecs.T
            d_inv = 1.0 / np.sqrt(np.diag(R))
            R = R * np.outer(d_inv, d_inv)
            np.fill_diagonal(R, 1.0)

        # Thresholds: P(Z_i > thresh_i) = probs[i] <=> P(Z_i <= -thresh_i) = probs[i]
        # Equivalently P(Z_1 <= q_1, ..., Z_k <= q_k) where q_i = Phi^-1(probs[i]) (by symmetry of -Z)!
        q = norm.ppf(probs)

        if k == 2:
            p_joint = float(multivariate_normal.cdf(q, mean=np.zeros(2), cov=R))
        else:
            # Antithetic Cholesky Monte Carlo for 3+ legs (low variance, fast)
            rng = np.random.default_rng(seed)
            L = np.linalg.cholesky(R)
            half = max(2_000, n_mc // 2)
            z_raw = rng.standard_normal((half, k))
            z_all = np.vstack([z_raw, -z_raw]) @ L.T
            hits = np.all(z_all <= q[None, :], axis=1)
            p_joint = float(np.mean(hits))

        p_joint = float(np.clip(p_joint, 1e-5, 1.0 - 1e-5))
        return {
            "p_joint": round(p_joint, 5),
            "p_indep": round(p_ind, 5),
            "corr_multiplier": round(p_joint / max(1e-6, p_ind), 4),
            "fair_odds_joint": round(1.0 / p_joint, 3),
            "fair_odds_indep": round(1.0 / max(1e-5, p_ind), 3),
        }

    def pair_summary_df(self) -> pd.DataFrame:
        """Return tidy table of notable same-team & cross-team correlations for inspection/R2."""
        rows: list[dict[str, Any]] = []
        n = len(self.slot_names)
        for i in range(n):
            for j in range(i + 1, n):
                sa, sb = self.slot_names[i], self.slot_names[j]
                rho = float(self.same_team_corr[i, j])
                cnt = int(self.pair_counts.get((sa, sb), 0))
                if cnt >= 150 and abs(rho) >= 0.04:
                    rows.append({
                        "scope": "Same Team",
                        "leg_1": sa,
                        "leg_2": sb,
                        "rho": round(rho, 4),
                        "n_pairs": cnt,
                    })
        # Notable cross-team pairs (symmetric upper triangle incl. diagonal e.g. QB_py vs Opp QB_py)
        for i in range(n):
            for j in range(i, n):
                sa, sb = self.slot_names[i], self.slot_names[j]
                rho = float(self.cross_team_corr[i, j])
                cnt = int(self.pair_counts.get((f"H:{sa}", f"A:{sb}"), 0))
                if cnt >= 150 and abs(rho) >= 0.04:
                    rows.append({
                        "scope": "Cross Team",
                        "leg_1": sa,
                        "leg_2": f"Opp_{sb}",
                        "rho": round(rho, 4),
                        "n_pairs": cnt,
                    })
        return pd.DataFrame(rows).sort_values("rho", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def _assign_team_game_roles(feat_df: pd.DataFrame) -> pd.DataFrame:
    """Assign strictly pre-game depth-chart/EWMA roles (QB, WR1, WR2, TE1, RB1) per (game_id, team)."""
    d = feat_df.copy()
    d["team_c"] = d["team"].astype(str).replace(TEAM_MAP)
    d["role_slot"] = ""

    # Starting QB per (game_id, team_c): highest att_ewma_fast among QBs
    qbs = d[d["position"] == "QB"].sort_values(["game_id", "team_c", "att_ewma_fast"], ascending=[True, True, False])
    qb1_idx = qbs.groupby(["game_id", "team_c"]).head(1).index
    d.loc[qb1_idx, "role_slot"] = "QB"

    # WR1 & WR2 per (game_id, team_c): strictly causal pre-game tshare_ewma_fast rank
    wrs = d[d["position"] == "WR"].sort_values(["game_id", "team_c", "tshare_ewma_fast"], ascending=[True, True, False])
    wr_rk = wrs.groupby(["game_id", "team_c"]).cumcount()
    d.loc[wrs.index[wr_rk == 0], "role_slot"] = "WR1"
    d.loc[wrs.index[wr_rk == 1], "role_slot"] = "WR2"

    # TE1 per (game_id, team_c)
    tes = d[d["position"] == "TE"].sort_values(["game_id", "team_c", "tshare_ewma_fast"], ascending=[True, True, False])
    d.loc[tes.groupby(["game_id", "team_c"]).head(1).index, "role_slot"] = "TE1"

    # RB1 per (game_id, team_c): strictly causal pre-game carry_ewma_fast rank
    rbs = d[d["position"] == "RB"].sort_values(["game_id", "team_c", "carry_ewma_fast"], ascending=[True, True, False])
    d.loc[rbs.groupby(["game_id", "team_c"]).head(1).index, "role_slot"] = "RB1"
    return d


def _compute_pit_z_and_events(
    sub_df: pd.DataFrame,
    models: NFLPropModels,
    prop: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (pit_z, p_over_line, y_over_line) for every row in sub_df using PropHead distribution."""
    head = models.heads[prop]
    X = _prop_feature_matrix(sub_df, prop)
    pred = head.predict(X)
    y = sub_df[prop].to_numpy(dtype=np.float64)
    n_prev = sub_df["n_prev_games"].to_numpy(dtype=np.float64)
    ex = sub_df[list(head.sigma_extra_cols)].to_numpy(dtype=np.float64)
    sig = head.predict_sigma(pred, n_prev, ex)

    if head.dist == "bernoulli":
        p_yes = np.clip(pred, 0.01, 0.99)
        # Standardized Pearson residual mapped smoothly to latent z for correlation estimation
        z = np.where(y > 0.5, norm.ppf(np.clip(1.0 - 0.5 * p_yes, 0.02, 0.98)), norm.ppf(np.clip(0.5 * (1.0 - p_yes), 0.02, 0.98)))
        return z, p_yes, (y > 0.5).astype(np.float64)

    # Synthetic realistic market line = rounded 0.5-increment near pred_mean (zero outcome leakage!)
    if prop in ("passing_tds", "receptions"):
        line = np.maximum(0.5, np.floor(pred) + 0.5)
    else:
        line = np.maximum(0.5, np.round(pred - 0.5) + 0.5)

    # Mid-point CDF u = P(Y < y) + 0.5*P(Y == y) via exact head distribution
    if head.dist == "negbin":
        p_gt_y = np.array([negbin_over_prob(pred[i], head.nb_r, y[i]) for i in range(len(y))])
        p_ge_y = np.array([negbin_over_prob(pred[i], head.nb_r, y[i] - 0.5) for i in range(len(y))])
        u = np.clip(1.0 - 0.5 * (p_gt_y + p_ge_y), 0.005, 0.995)
        p_over = np.array([negbin_over_prob(pred[i], head.nb_r, line[i]) for i in range(len(y))])
    elif head.dist == "normal_gamma":
        p_gt_y = np.array([normal_gamma_over_prob(pred[i], sig[i], y[i], w_norm=0.50, p_zero=0.0) for i in range(len(y))])
        u = np.clip(1.0 - p_gt_y, 0.005, 0.995)
        p_over = np.array([normal_gamma_over_prob(pred[i], sig[i], line[i], w_norm=0.50, p_zero=0.0) for i in range(len(y))])
    elif head.dist == "gamma":
        pz = head.p_zero_base * np.exp(-np.maximum(0.0, pred) / 25.0)
        p_gt_y = np.array([gamma_over_prob(pred[i], sig[i], y[i], p_zero=pz[i]) for i in range(len(y))])
        u = np.clip(1.0 - p_gt_y, 0.005, 0.995)
        p_over = np.array([gamma_over_prob(pred[i], sig[i], line[i], p_zero=pz[i]) for i in range(len(y))])
    else:
        u = np.clip(norm.cdf((y - pred) / np.maximum(1.0, sig)), 0.005, 0.995)
        p_over = np.array([normal_over_prob(pred[i], sig[i], line[i]) for i in range(len(y))])

    z = np.clip(norm.ppf(u), -3.2, 3.2)
    return z, np.clip(p_over, 0.01, 0.99), (y > line).astype(np.float64)


def _build_game_slot_panel(
    feat_df: pd.DataFrame,
    models: NFLPropModels,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pivot strictly pre-game role slots into wide (game_id, team_c) matrices for z, p_over, y_over."""
    tagged = _assign_team_game_roles(feat_df)
    slot_prop_map: list[tuple[str, str, str]] = [
        ("QB_py", "QB", "passing_yards"),
        ("QB_ptd", "QB", "passing_tds"),
        ("WR1_rcy", "WR1", "receiving_yards"),
        ("WR1_rec", "WR1", "receptions"),
        ("WR1_td", "WR1", "anytime_td"),
        ("WR2_rcy", "WR2", "receiving_yards"),
        ("WR2_rec", "WR2", "receptions"),
        ("WR2_td", "WR2", "anytime_td"),
        ("TE1_rcy", "TE1", "receiving_yards"),
        ("TE1_rec", "TE1", "receptions"),
        ("TE1_td", "TE1", "anytime_td"),
        ("RB1_ry", "RB1", "rushing_yards"),
        ("RB1_rcy", "RB1", "receiving_yards"),
        ("RB1_td", "RB1", "anytime_td"),
    ]
    base_keys = tagged[["game_id", "season", "team_c", "is_home"]].drop_duplicates(["game_id", "team_c"]).copy()
    z_df = base_keys.copy()
    p_df = base_keys.copy()
    y_df = base_keys.copy()

    for slot_key, role_k, prop in slot_prop_map:
        sub = tagged[tagged["role_slot"] == role_k].copy()
        if sub.empty:
            continue
        z_arr, p_arr, y_arr = _compute_pit_z_and_events(sub, models, prop)
        tmp = pd.DataFrame({
            "game_id": sub["game_id"].to_numpy(),
            "team_c": sub["team_c"].to_numpy(),
            "_z": z_arr,
            "_p": p_arr,
            "_y": y_arr,
        }).drop_duplicates(["game_id", "team_c"])
        z_df = z_df.merge(tmp[["game_id", "team_c", "_z"]].rename(columns={"_z": slot_key}), on=["game_id", "team_c"], how="left")
        p_df = p_df.merge(tmp[["game_id", "team_c", "_p"]].rename(columns={"_p": slot_key}), on=["game_id", "team_c"], how="left")
        y_df = y_df.merge(tmp[["game_id", "team_c", "_y"]].rename(columns={"_y": slot_key}), on=["game_id", "team_c"], how="left")

    for df_x in (z_df, p_df, y_df):
        for sk in SGP_SLOTS:
            if sk not in df_x.columns:
                df_x[sk] = np.nan
    return z_df, p_df, y_df


def fit_and_evaluate_sgp_copula(
    feat_df: pd.DataFrame,
    models: NFLPropModels,
    *,
    train_min_season: int = 2019,
    train_max_season: int = 2024,
    shrink_lambda: float = 0.08,
) -> tuple[NFLSGPCopulaModel, dict[str, Any]]:
    """Fit Gaussian Copula residual correlations on ``<= train_max_season`` & verify locked OOS."""
    z_df, p_df, y_df = _build_game_slot_panel(feat_df, models)
    tr_z = z_df[(z_df["season"] >= train_min_season) & (z_df["season"] <= train_max_season)].copy()

    n = len(SGP_SLOTS)
    S = np.eye(n, dtype=np.float64)
    pair_counts: dict[tuple[str, str], int] = {}

    # 1) Same-team empirical correlations
    for i in range(n):
        for j in range(i + 1, n):
            sa, sb = SGP_SLOTS[i], SGP_SLOTS[j]
            v = tr_z[[sa, sb]].dropna()
            pair_counts[(sa, sb)] = int(len(v))
            if len(v) >= 60:
                rho = float(v[sa].corr(v[sb]))
                if np.isfinite(rho):
                    S[i, j] = S[j, i] = rho

    # 2) Cross-team empirical correlations (join Home & Away rows on game_id, symmetrized H<->A!)
    zh = tr_z[tr_z["is_home"] > 0.5][["game_id", *SGP_SLOTS]].drop_duplicates("game_id")
    za = tr_z[tr_z["is_home"] < 0.5][["game_id", *SGP_SLOTS]].drop_duplicates("game_id")
    zg = zh.merge(za, on="game_id", suffixes=("_h", "_a"))

    C = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i, n):
            sa, sb = SGP_SLOTS[i], SGP_SLOTS[j]
            # Pool (Home_i, Away_j) and (Away_i, Home_j) for exact Home/Away symmetry!
            v1 = zg[[f"{sa}_h", f"{sb}_a"]].dropna().to_numpy(dtype=np.float64)
            v2 = zg[[f"{sa}_a", f"{sb}_h"]].dropna().to_numpy(dtype=np.float64)
            vv = np.vstack([v1, v2]) if (len(v1) and len(v2)) else (v1 if len(v1) else v2)
            pair_counts[(f"H:{sa}", f"A:{sb}")] = int(len(vv) // 2) if len(vv) else 0
            if len(vv) >= 80:
                rho = float(np.corrcoef(vv[:, 0], vv[:, 1])[0, 1])
                if np.isfinite(rho):
                    C[i, j] = C[j, i] = rho

    # Assemble 28x28 game matrix, apply shrinkage toward identity, and project to exact PSD
    G = np.block([[S, C], [C.T, S]])
    G = (1.0 - shrink_lambda) * G + shrink_lambda * np.eye(2 * n)
    eigvals, eigvecs = np.linalg.eigh(G)
    eigvals = np.maximum(eigvals, 1e-4)
    G_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    d_inv = 1.0 / np.sqrt(np.diag(G_psd))
    G_psd = G_psd * np.outer(d_inv, d_inv)
    np.fill_diagonal(G_psd, 1.0)

    S_psd = G_psd[:n, :n]
    C_psd = G_psd[:n, n:]

    copula = NFLSGPCopulaModel(
        slot_names=SGP_SLOTS,
        same_team_corr=S_psd,
        cross_team_corr=C_psd,
        full_game_corr=G_psd,
        shrink_lambda=shrink_lambda,
        pair_counts=pair_counts,
        train_max_season=train_max_season,
    )

    # 3) Locked OOS Verification (season > train_max_season) on real 2-leg & 3-leg SGP combos!
    te_p = p_df[p_df["season"] > train_max_season].copy()
    te_y = y_df[y_df["season"] > train_max_season].copy()

    # Standard high-interest NFL Same-Game Multi 2-leg pairs (same-team)
    test_2leg_same: list[tuple[str, str, str]] = [
        ("QB_py + WR1_rcy", "QB_py", "WR1_rcy"),
        ("QB_py + QB_ptd", "QB_py", "QB_ptd"),
        ("QB_ptd + WR1_td", "QB_ptd", "WR1_td"),
        ("WR1_rcy + WR1_rec", "WR1_rcy", "WR1_rec"),
        ("WR1_rcy + WR1_td", "WR1_rcy", "WR1_td"),
        ("RB1_ry + RB1_td", "RB1_ry", "RB1_td"),
        ("QB_py + RB1_ry (Neg)", "QB_py", "RB1_ry"),
        ("QB_py + TE1_rcy", "QB_py", "TE1_rcy"),
    ]
    pair_evals: list[dict[str, Any]] = []
    all_ll_cop: list[np.ndarray] = []
    all_ll_ind: list[np.ndarray] = []

    for lbl, sa, sb in test_2leg_same:
        m_ok = te_p[sa].notna() & te_p[sb].notna() & te_y[sa].notna() & te_y[sb].notna()
        if int(m_ok.sum()) < 30:
            continue
        p1 = te_p.loc[m_ok, sa].to_numpy(float)
        p2 = te_p.loc[m_ok, sb].to_numpy(float)
        y12 = (te_y.loc[m_ok, sa].to_numpy(float) * te_y.loc[m_ok, sb].to_numpy(float))
        rho = copula.get_pair_rho(sa, sb, same_team=True)
        q1, q2 = norm.ppf(np.clip(p1, 1e-4, 1 - 1e-4)), norm.ppf(np.clip(p2, 1e-4, 1 - 1e-4))
        R2 = np.array([[1.0, rho], [rho, 1.0]])
        p_cop = np.clip(np.array([float(multivariate_normal.cdf([q1[i], q2[i]], mean=[0.0, 0.0], cov=R2)) for i in range(len(p1))]), 1e-4, 1 - 1e-4)
        p_ind = np.clip(p1 * p2, 1e-4, 1 - 1e-4)
        ll_c = binary_logloss(y12, p_cop)
        ll_i = binary_logloss(y12, p_ind)
        all_ll_cop.append(ll_c)
        all_ll_ind.append(ll_i)
        pair_evals.append({
            "combo": lbl,
            "n": int(len(y12)),
            "rho": round(rho, 3),
            "actual_hit_pct": round(100.0 * float(y12.mean()), 1),
            "copula_pred_pct": round(100.0 * float(p_cop.mean()), 1),
            "indep_pred_pct": round(100.0 * float(p_ind.mean()), 1),
            "ll_copula": round(float(np.mean(ll_c)), 5),
            "ll_indep": round(float(np.mean(ll_i)), 5),
            "ll_delta": round(float(np.mean(ll_c) - np.mean(ll_i)), 5),
        })

    # 3-leg iconic SGP combo: QB_py + WR1_rcy + WR1_rec
    m3 = te_p["QB_py"].notna() & te_p["WR1_rcy"].notna() & te_p["WR1_rec"].notna()
    tri_eval: dict[str, Any] = {}
    if int(m3.sum()) >= 50:
        p1 = te_p.loc[m3, "QB_py"].to_numpy(float)
        p2 = te_p.loc[m3, "WR1_rcy"].to_numpy(float)
        p3 = te_p.loc[m3, "WR1_rec"].to_numpy(float)
        y123 = te_y.loc[m3, "QB_py"].to_numpy(float) * te_y.loc[m3, "WR1_rcy"].to_numpy(float) * te_y.loc[m3, "WR1_rec"].to_numpy(float)
        p_cop3 = np.array([
            copula.price_joint_prob([p1[i], p2[i], p3[i]], ["QB_py", "WR1_rcy", "WR1_rec"], ["T", "T", "T"], n_mc=6_000, seed=100 + i)["p_joint"]
            for i in range(len(p1))
        ])
        p_ind3 = np.clip(p1 * p2 * p3, 1e-4, 1 - 1e-4)
        ll_c3 = binary_logloss(y123, p_cop3)
        ll_i3 = binary_logloss(y123, p_ind3)
        b3 = paired_bootstrap_diff(ll_c3, ll_i3)
        tri_eval = {
            "combo": "3-Leg: QB_py + WR1_rcy + WR1_rec",
            "n": int(len(y123)),
            "actual_hit_pct": round(100.0 * float(y123.mean()), 1),
            "copula_pred_pct": round(100.0 * float(p_cop3.mean()), 1),
            "indep_pred_pct": round(100.0 * float(p_ind3.mean()), 1),
            "ll_copula": round(b3["model_mean"], 5),
            "ll_indep": round(b3["bench_mean"], 5),
            "ll_delta": round(b3["mean_diff"], 5),
            "ci_lo": round(b3["ci_lo"], 5),
            "ci_hi": round(b3["ci_hi"], 5),
        }

    pooled_ll_c = np.concatenate(all_ll_cop) if all_ll_cop else np.array([])
    pooled_ll_i = np.concatenate(all_ll_ind) if all_ll_ind else np.array([])
    b_all = paired_bootstrap_diff(pooled_ll_c, pooled_ll_i) if len(pooled_ll_c) else {}

    oos = {
        "n_2leg_oos": int(len(pooled_ll_c)),
        "pooled_2leg_ll_copula": round(b_all.get("model_mean", float("nan")), 5),
        "pooled_2leg_ll_indep": round(b_all.get("bench_mean", float("nan")), 5),
        "pooled_2leg_ll_delta": round(b_all.get("mean_diff", float("nan")), 5),
        "pooled_2leg_ci_lo": round(b_all.get("ci_lo", float("nan")), 5),
        "pooled_2leg_ci_hi": round(b_all.get("ci_hi", float("nan")), 5),
        "pair_evals": pair_evals,
        "triple_eval": tri_eval,
    }
    return copula, oos
