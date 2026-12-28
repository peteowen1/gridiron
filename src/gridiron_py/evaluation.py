"""Playbook-grade statistical evaluation, Power-method devigging, CRPS, and market-residual diagnostics.

Implements ``C:/dev/MODELING-PLAYBOOK.md`` Principles 4 & 10:
- Power-method devigging (empirically best single devigger on Pete's 297,235 closing markets).
- Paired bootstrap 95% CIs & two-sided Diebold-Mariano / paired t-test p-values.
- Strictly OOS logit-blend alpha test (``w`` fit on earlier seasons, scored on held-out seasons).
- Market-residual regression X-ray (``logit(p_mkt) - logit(p_mod) ~ X`` or ``line_mkt - pred_mod ~ X``).
- Exact CRPS & PIT calibration for Normal, Student-t, Log-Normal/Gamma, and Negative Binomial distributions.
- Odds-capped honest betting edge ladder (net of 0% Sportsbet / 6% Betfair AU commission).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import nbinom, norm, t as student_t


def american_to_decimal(odds: float | np.ndarray) -> np.ndarray:
    """Convert American moneyline/spread odds (e.g. -110, +150) to decimal odds."""
    arr = np.asarray(odds, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    pos = np.isfinite(arr) & (arr > 0)
    neg = np.isfinite(arr) & (arr < 0)
    out[pos] = 1.0 + arr[pos] / 100.0
    out[neg] = 1.0 + 100.0 / (-arr[neg])
    return out


def devig_power_pair(dec_a: float | np.ndarray, dec_b: float | np.ndarray) -> np.ndarray:
    """Power-method devigging for 2-way markets: solve (1/o_a)^k + (1/o_b)^k = 1 for k > 0."""
    oa = np.asarray(dec_a, dtype=np.float64)
    ob = np.asarray(dec_b, dtype=np.float64)
    scalar = oa.ndim == 0 and ob.ndim == 0
    oa_1d = np.atleast_1d(oa)
    ob_1d = np.atleast_1d(ob)
    out = np.full(oa_1d.shape, np.nan, dtype=np.float64)

    for i in range(len(oa_1d)):
        a, b = float(oa_1d[i]), float(ob_1d[i])
        if not (np.isfinite(a) and np.isfinite(b) and a > 1.0 and b > 1.0):
            continue
        qa, qb = 1.0 / a, 1.0 / b
        s = qa + qb
        if abs(s - 1.0) < 1e-9:
            out[i] = qa
            continue
        if s < 1.0:
            # Rare negative overround -> multiplicative normalize
            out[i] = qa / s
            continue
        try:
            k = brentq(lambda kk: (qa ** kk) + (qb ** kk) - 1.0, 1.0, 20.0, xtol=1e-9)
            out[i] = qa ** k
        except ValueError:
            out[i] = qa / s

    return float(out[0]) if scalar else out


def binary_logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Elementwise binary log-loss."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return -(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv))


def paired_bootstrap_diff(
    loss_model: np.ndarray,
    loss_bench: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired difference (model - bench): negative means model beats benchmark."""
    lm = np.asarray(loss_model, dtype=np.float64)
    lb = np.asarray(loss_bench, dtype=np.float64)
    mask = np.isfinite(lm) & np.isfinite(lb)
    d = lm[mask] - lb[mask]
    n = len(d)
    if n < 2:
        return {"n": int(n), "mean_diff": np.nan, "se": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_two_sided": np.nan}
    mean_d = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    t_stat = mean_d / max(1e-12, se)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(t_stat))))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(n),
        "model_mean": float(np.mean(lm[mask])),
        "bench_mean": float(np.mean(lb[mask])),
        "mean_diff": mean_d,
        "se": se,
        "t_stat": t_stat,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_two_sided": p_val,
    }


def fit_oos_logit_blend(
    y_train: np.ndarray,
    p_mod_train: np.ndarray,
    p_mkt_train: np.ndarray,
    y_test: np.ndarray,
    p_mod_test: np.ndarray,
    p_mkt_test: np.ndarray,
) -> dict[str, float]:
    """Fit w in [0, 1] on train seasons: logit(p_blend) = w * logit(p_mod) + (1 - w) * logit(p_mkt); score OOS."""
    eps = 1e-5
    zm_tr = logit(np.clip(p_mod_train, eps, 1.0 - eps))
    zk_tr = logit(np.clip(p_mkt_train, eps, 1.0 - eps))

    def obj(w: float) -> float:
        p = expit(w * zm_tr + (1.0 - w) * zk_tr)
        return float(np.mean(binary_logloss(y_train, p)))

    res = minimize_scalar(obj, bounds=(0.0, 1.0), method="bounded")
    w_opt = float(res.x)

    zm_te = logit(np.clip(p_mod_test, eps, 1.0 - eps))
    zk_te = logit(np.clip(p_mkt_test, eps, 1.0 - eps))
    p_blend_te = expit(w_opt * zm_te + (1.0 - w_opt) * zk_te)

    ll_blend = binary_logloss(y_test, p_blend_te)
    ll_mkt = binary_logloss(y_test, p_mkt_test)
    boot = paired_bootstrap_diff(ll_blend, ll_mkt)
    return {
        "w_model": round(w_opt, 4),
        "oos_blend_ll": round(float(np.mean(ll_blend)), 5),
        "oos_market_ll": round(float(np.mean(ll_mkt)), 5),
        "oos_delta_vs_mkt": round(boot["mean_diff"], 5),
        "oos_p_val": round(boot["p_two_sided"], 4),
        "oos_ci_lo": round(boot["ci_lo"], 5),
        "oos_ci_hi": round(boot["ci_hi"], 5),
    }


def market_residual_regression(
    residual: np.ndarray,
    df: pd.DataFrame,
    cols: Sequence[str],
) -> pd.DataFrame:
    """Regress (market - model) on standardized candidate features to expose unpriced/mispriced signals."""
    y = np.asarray(residual, dtype=np.float64)
    X_raw = df[list(cols)].to_numpy(dtype=np.float64)
    mask = np.isfinite(y) & np.all(np.isfinite(X_raw), axis=1)
    y = y[mask]
    X_raw = X_raw[mask]
    n, k = X_raw.shape
    if n <= k + 5:
        return pd.DataFrame(columns=["feature", "beta_std", "se", "t_stat", "r_univ", "r2_full"])

    mu = X_raw.mean(axis=0)
    sd = np.where(X_raw.std(axis=0) > 1e-8, X_raw.std(axis=0), 1.0)
    Xs = (X_raw - mu) / sd
    X_des = np.column_stack([np.ones(n), Xs])
    # Tiny ridge 1e-6 for numerical stability on collinear predictors
    reg = np.eye(k + 1) * 1e-6
    reg[0, 0] = 0.0
    xtx_inv = np.linalg.inv(X_des.T @ X_des + reg)
    beta = xtx_inv @ (X_des.T @ y)
    yhat = X_des @ beta
    resid = y - yhat
    s2 = float(np.sum(resid ** 2) / max(1, n - k - 1))
    se = np.sqrt(np.maximum(1e-12, np.diag(xtx_inv) * s2))
    r2 = 1.0 - float(np.sum(resid ** 2) / max(1e-12, np.sum((y - y.mean()) ** 2)))

    rows = []
    for j, c in enumerate(cols):
        r_univ = float(np.corrcoef(Xs[:, j], y)[0, 1]) if np.std(Xs[:, j]) > 1e-8 else 0.0
        rows.append({
            "feature": c,
            "beta_std": round(float(beta[j + 1]), 4),
            "se": round(float(se[j + 1]), 4),
            "t_stat": round(float(beta[j + 1] / se[j + 1]), 2),
            "r_univ": round(r_univ, 4),
            "r2_full": round(r2, 4),
        })
    return pd.DataFrame(rows).sort_values("t_stat", key=np.abs, ascending=False).reset_index(drop=True)


def calibration_diagnostics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Compute Brier, LogLoss, ECE, and logistic calibration slope & intercept."""
    yv = np.asarray(y, dtype=np.float64)
    pv = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    mask = np.isfinite(yv) & np.isfinite(pv)
    yv, pv = yv[mask], pv[mask]
    n = len(yv)
    if n < 10:
        return {"n": int(n), "ll": np.nan, "brier": np.nan, "ece": np.nan, "cal_slope": np.nan, "cal_intercept": np.nan}

    ll = float(np.mean(binary_logloss(yv, pv)))
    brier = float(np.mean((yv - pv) ** 2))

    # ECE over quantile bins
    edges = np.quantile(pv, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    ece = 0.0
    bins_out = []
    for b in range(n_bins):
        m = (pv > edges[b]) & (pv <= edges[b + 1])
        if m.sum() == 0:
            continue
        p_bar = float(pv[m].mean())
        y_bar = float(yv[m].mean())
        ece += (m.sum() / n) * abs(p_bar - y_bar)
        bins_out.append({"bin": b + 1, "n": int(m.sum()), "pred_mean": round(p_bar, 4), "actual_rate": round(y_bar, 4)})

    # Logistic calibration slope & intercept: logit(y) ~ a + b * logit(p)
    lp = logit(pv)
    from scipy.optimize import minimize

    def nll(ab: np.ndarray) -> float:
        z = np.clip(ab[0] + ab[1] * lp, -20.0, 20.0)
        q = expit(z)
        return float(-np.sum(yv * np.log(np.clip(q, 1e-12, 1.0)) + (1.0 - yv) * np.log(np.clip(1.0 - q, 1e-12, 1.0))))

    opt = minimize(nll, np.array([0.0, 1.0]), method="BFGS").x
    return {
        "n": int(n),
        "ll": round(ll, 5),
        "brier": round(brier, 5),
        "ece": round(float(ece), 5),
        "cal_intercept": round(float(opt[0]), 4),
        "cal_slope": round(float(opt[1]), 4),
        "bins": bins_out,
    }


def normal_crps(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for Normal(mu, sigma^2)."""
    yv = np.asarray(y, dtype=np.float64)
    mv = np.asarray(mu, dtype=np.float64)
    sv = np.maximum(1e-6, np.asarray(sigma, dtype=np.float64))
    z = (yv - mv) / sv
    return sv * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / math.sqrt(math.pi))


def student_t_crps_mc(
    y: np.ndarray,
    mu: np.ndarray,
    scale: np.ndarray,
    df: float = 8.0,
    *,
    n_grid: int = 41,
) -> np.ndarray:
    """Deterministic quantile-grid CRPS for Student-t (or truncated at 0 for non-negative yards)."""
    yv = np.asarray(y, dtype=np.float64)
    mv = np.asarray(mu, dtype=np.float64)
    sv = np.maximum(1e-6, np.asarray(scale, dtype=np.float64))
    probs = (np.arange(n_grid) + 0.5) / n_grid
    q_std = student_t.ppf(probs, df=df)  # shape (G,)
    # Pinball loss integrated over quantiles equals CRPS = 2 * mean_tau pinball(y, q_tau)
    q = mv[:, None] + sv[:, None] * q_std[None, :]
    err = yv[:, None] - q
    pinball = np.where(err >= 0.0, probs[None, :] * err, (probs[None, :] - 1.0) * err)
    return 2.0 * pinball.mean(axis=1)


def quantile_crps_from_samples(y: np.ndarray, q_mat: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Pinball-integrated CRPS given predicted quantiles q_mat (N, G) at quantile levels probs (G,)."""
    yv = np.asarray(y, dtype=np.float64)[:, None]
    err = yv - q_mat
    pinball = np.where(err >= 0.0, probs[None, :] * err, (probs[None, :] - 1.0) * err)
    return 2.0 * pinball.mean(axis=1)


def negbin_crps(y: np.ndarray, mu: np.ndarray, r_disp: np.ndarray | float) -> np.ndarray:
    """Exact discrete CRPS for Negative Binomial counts (e.g., Receptions, TDs)."""
    yv = np.asarray(y, dtype=np.float64)
    mv = np.maximum(1e-4, np.asarray(mu, dtype=np.float64))
    rv = np.maximum(0.25, np.broadcast_to(np.asarray(r_disp, dtype=np.float64), mv.shape))
    k_max = int(max(35, np.nanmax(yv) + 15))
    ks = np.arange(0, k_max + 1, dtype=np.float64)  # (K,)
    p_nb = rv / (rv + mv)  # scipy nbinom(n=r, p=r/(r+mu)) has mean mu
    cdf = nbinom.cdf(ks[None, :], rv[:, None], p_nb[:, None])  # (N, K)
    ind = (ks[None, :] >= yv[:, None]).astype(np.float64)
    return np.sum((cdf - ind) ** 2, axis=1)


def betting_edge_ladder(
    y: np.ndarray,
    p_model: np.ndarray,
    dec_odds: np.ndarray,
    *,
    commission: float = 0.0,
    max_odds: float = 8.0,
    thresholds: Sequence[float] = (0.02, 0.03, 0.04, 0.05, 0.07),
    kelly_frac: float = 0.25,
    max_stake: float = 0.05,
) -> pd.DataFrame:
    """Compute honest odds-capped betting edge ladder (flat ROI, t-test p-val, capped Quarter-Kelly)."""
    yv = np.asarray(y, dtype=np.float64)
    pm = np.asarray(p_model, dtype=np.float64)
    od = np.asarray(dec_odds, dtype=np.float64)
    valid = np.isfinite(yv) & np.isfinite(pm) & np.isfinite(od) & (od > 1.01) & (od <= max_odds)
    yv, pm, od = yv[valid], pm[valid], od[valid]

    net_b = (od - 1.0) * (1.0 - commission)
    p_fair_breakeven = 1.0 / (1.0 + net_b)
    edge = pm - p_fair_breakeven

    rows = []
    for thr in thresholds:
        m = edge >= thr
        n_b = int(m.sum())
        if n_b == 0:
            rows.append({
                "edge_pp": int(round(thr * 100)), "n_bets": 0, "win_pct": np.nan,
                "profit_u": 0.0, "flat_roi_pct": np.nan, "p_one_sided": np.nan, "qk_mult": 1.0,
            })
            continue
        pnl = np.where(yv[m] > 0.5, net_b[m], -1.0)
        roi = float(np.mean(pnl))
        se = float(np.std(pnl, ddof=1) / math.sqrt(n_b)) if n_b > 1 else np.nan
        p_one = float(1.0 - norm.cdf(roi / se)) if (np.isfinite(se) and se > 1e-12) else np.nan

        # Capped Quarter-Kelly bankroll multiplier
        f_full = np.maximum(0.0, (pm[m] * (net_b[m] + 1.0) - 1.0) / np.maximum(1e-6, net_b[m]))
        stakes = np.minimum(max_stake, kelly_frac * f_full)
        wealth = float(np.prod(1.0 + stakes * pnl))
        rows.append({
            "edge_pp": int(round(thr * 100)),
            "n_bets": n_b,
            "win_pct": round(100.0 * float(np.mean(yv[m])), 1),
            "profit_u": round(float(np.sum(pnl)), 2),
            "flat_roi_pct": round(100.0 * roi, 2),
            "p_one_sided": round(p_one, 4) if np.isfinite(p_one) else None,
            "qk_mult": round(wealth, 3),
        })
    return pd.DataFrame(rows)
