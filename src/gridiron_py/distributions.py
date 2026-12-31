"""Domain-physics predictive distributions for NFL matches and player props.

Replaces homoscedastic global Normal plug-in approximations with proper sport-specific distributions:
- **Receptions / Passing TDs:** Negative Binomial (discrete count, exact ``P(X > line)`` for ``.5`` lines).
- **Rushing / Receiving Yards:** Zero-aware heteroscedastic Gamma / Truncated-Normal mixture (non-negative,
  right-skewed, variance scaling with predicted mean + epistemic uncertainty).
- **Passing Yards:** Heteroscedastic Student-t / Normal (heavy-tail injury/benching & blowout dispersion).
- **Anytime TD:** Temperature-calibrated probability + Poisson hazard consistency check.
- **Match Margin & Total:** Heteroscedastic Student-t / Gauss-Hermite integrated probabilities over
  ``sigma_tot^2 = sigma_aleatoric^2(context) + sigma_epistemic^2(N_eff, qb_unc)``.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, gamma as gamma_fn, logit
from scipy.stats import gamma as gamma_dist, nbinom, norm, t as student_t

# 7-point Gauss-Hermite nodes and weights for integrating standard Normal N(0, 1)
_GH7_X, _GH7_W = np.polynomial.hermite.hermgauss(7)
GH7_NODES = _GH7_X * math.sqrt(2.0)
GH7_WEIGHTS = _GH7_W / math.sqrt(math.pi)

# Precomputed monotone lookup CV(k) -> k for 0-parameter Zero-Aware Weibull (matches empirical RB skewness)
_WK_GRID = np.geomspace(0.45, 25.0, 2000)
_WCV_GRID = np.sqrt(
    np.maximum(1e-9, gamma_fn(1.0 + 2.0 / _WK_GRID) / (gamma_fn(1.0 + 1.0 / _WK_GRID) ** 2) - 1.0)
)
_WCV_INC = _WCV_GRID[::-1]
_WK_DEC = _WK_GRID[::-1]


def negbin_over_prob(mu: float | np.ndarray, r_disp: float | np.ndarray, line: float) -> np.ndarray:
    """Return P(X > line) for Negative Binomial with mean ``mu`` and dispersion ``r_disp`` (var = mu + mu^2/r)."""
    m = np.maximum(1e-4, np.asarray(mu, dtype=np.float64))
    r = np.maximum(0.25, np.asarray(r_disp, dtype=np.float64))
    k_floor = math.floor(float(line))  # e.g., line=4.5 -> P(X >= 5) = 1 - CDF(4)
    p_nb = r / (r + m)
    prob = 1.0 - nbinom.cdf(k_floor, r, p_nb)
    return np.clip(prob, 0.005, 0.995)


def fit_negbin_dispersion(y: np.ndarray, mu: np.ndarray) -> float:
    """Fit global Negative Binomial dispersion parameter ``r`` by maximum likelihood on training residuals."""
    yv = np.maximum(0.0, np.round(np.asarray(y, dtype=np.float64)))
    mv = np.maximum(1e-3, np.asarray(mu, dtype=np.float64))

    def nll(log_r: float) -> float:
        r = math.exp(log_r)
        p = r / (r + mv)
        ll = nbinom.logpmf(yv, r, p)
        return float(-np.sum(np.where(np.isfinite(ll), ll, -30.0)))

    res = minimize_scalar(nll, bounds=(math.log(0.5), math.log(200.0)), method="bounded")
    return float(math.exp(res.x))


def gamma_over_prob(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    line: float,
    *,
    p_zero: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return P(X > line) under zero-inflated Gamma matched to positive-part mean and std dev.

    For non-negative skewed yards (rushing, receiving), Gamma(k, scale=theta) with
    ``k = (mu_pos / sigma)^2``, ``theta = sigma^2 / mu_pos`` avoids impossible negative mass
    and captures the right tail accurately across alternate yardage ladders (25+, 40+, 60+, 80+, 100+).
    """
    m = np.maximum(0.5, np.asarray(mu, dtype=np.float64))
    s = np.maximum(1.0, np.asarray(sigma, dtype=np.float64))
    pz = np.clip(np.asarray(p_zero, dtype=np.float64), 0.0, 0.95)
    # Positive-part mean so total E[X] = (1 - pz) * m_pos = m
    m_pos = m / np.maximum(0.05, 1.0 - pz)
    k = np.clip((m_pos / s) ** 2, 0.35, 100.0)
    theta = m_pos / k
    if float(line) < 0.0:
        prob = np.ones_like(m, dtype=np.float64)
    else:
        prob = (1.0 - pz) * (1.0 - gamma_dist.cdf(float(line), a=k, scale=theta))
    return np.clip(prob, 0.005, 0.995)


def gamma_crps(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    p_zero: np.ndarray | float = 0.0,
    n_grid: int = 41,
) -> np.ndarray:
    """Deterministic quantile-grid CRPS for zero-inflated Gamma predictive distributions."""
    yv = np.maximum(0.0, np.asarray(y, dtype=np.float64))
    m = np.maximum(0.5, np.asarray(mu, dtype=np.float64))
    s = np.maximum(1.0, np.asarray(sigma, dtype=np.float64))
    pz = np.clip(np.broadcast_to(np.asarray(p_zero, dtype=np.float64), m.shape), 0.0, 0.95)
    m_pos = m / np.maximum(0.05, 1.0 - pz)
    k = np.clip((m_pos / s) ** 2, 0.35, 100.0)
    theta = m_pos / k

    probs = (np.arange(n_grid) + 0.5) / n_grid  # (G,)
    # Map overall quantile tau to conditional Gamma quantile: max(0, (tau - pz) / (1 - pz))
    u = np.clip((probs[None, :] - pz[:, None]) / np.maximum(0.05, 1.0 - pz[:, None]), 0.0, 1.0 - 1e-6)
    q_mat = np.where(u <= 1e-9, 0.0, gamma_dist.ppf(np.maximum(u, 1e-9), a=k[:, None], scale=theta[:, None]))
    err = yv[:, None] - q_mat
    pinball = np.where(err >= 0.0, probs[None, :] * err, (probs[None, :] - 1.0) * err)
    return 2.0 * pinball.mean(axis=1)


def weibull_params(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    p_zero: float | np.ndarray = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return zero-aware Weibull shape ``k``, scale ``lam``, and ``p_zero`` matched to ``(mu, sigma)``."""
    m = np.maximum(0.5, np.asarray(mu, dtype=np.float64))
    s = np.maximum(1.0, np.asarray(sigma, dtype=np.float64))
    pz = np.clip(np.broadcast_to(np.asarray(p_zero, dtype=np.float64), m.shape), 0.0, 0.95)
    m_pos = m / np.maximum(0.05, 1.0 - pz)
    cv = np.clip(s / m_pos, _WCV_INC[0], _WCV_INC[-1])
    k = np.interp(cv, _WCV_INC, _WK_DEC)
    lam = m_pos / gamma_fn(1.0 + 1.0 / k)
    return k, lam, pz


def weibull_over_prob(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    line: float | np.ndarray,
    *,
    p_zero: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return P(X > line) under 0-parameter Zero-Aware Weibull matched to positive-part mean & std.

    For NFL RB rushing yards (empirical skewness ~+0.62..+0.71 at CV~0.50), Gamma forces excessive
    skewness (+1.01) causing systematic under-prediction on featured RB1 main lines; Weibull matches
    the empirical shape directly with zero extra fitted parameters.
    """
    k, lam, pz = weibull_params(np.atleast_1d(mu), np.atleast_1d(sigma), p_zero)
    ln = np.asarray(line, dtype=np.float64)
    if np.ndim(ln) == 0:
        if float(ln) < 0.0:
            prob = np.ones_like(k, dtype=np.float64)
        else:
            prob = (1.0 - pz) * np.exp(-np.power(np.maximum(0.0, float(ln)) / lam, k))
    else:
        prob = np.where(ln < 0.0, 1.0, (1.0 - pz) * np.exp(-np.power(np.maximum(0.0, ln) / lam, k)))
    out = np.clip(prob, 0.005, 0.995)
    if np.ndim(mu) == 0 and np.ndim(sigma) == 0 and np.ndim(line) == 0:
        return out[0]
    return out


def weibull_crps(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    p_zero: np.ndarray | float = 0.0,
    n_grid: int = 41,
) -> np.ndarray:
    """Deterministic quantile-grid CRPS for zero-inflated Weibull predictive distributions."""
    yv = np.maximum(0.0, np.asarray(y, dtype=np.float64))
    k, lam, pz = weibull_params(mu, sigma, p_zero)
    probs = (np.arange(n_grid) + 0.5) / n_grid
    u = np.clip((probs[None, :] - pz[:, None]) / np.maximum(0.05, 1.0 - pz[:, None]), 0.0, 1.0 - 1e-6)
    q_mat = np.where(u <= 1e-9, 0.0, lam[:, None] * np.power(-np.log1p(-np.maximum(u, 1e-9)), 1.0 / k[:, None]))
    err = yv[:, None] - q_mat
    pinball = np.where(err >= 0.0, probs[None, :] * err, (probs[None, :] - 1.0) * err)
    return 2.0 * pinball.mean(axis=1)


def normal_over_prob(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    line: float,
) -> np.ndarray:
    """Return P(X > line) for heteroscedastic Normal with mean ``mu`` and std ``sigma``."""
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(0.5, np.asarray(sigma, dtype=np.float64))
    prob = 1.0 - norm.cdf((float(line) - m) / s)
    return np.clip(prob, 0.005, 0.995)


def student_t_over_prob(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    line: float,
    *,
    df: float = 10.0,
) -> np.ndarray:
    """Return P(X > line) for Student-t with mean ``mu``, total std ``sigma``, and degrees of freedom ``df``."""
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(0.5, np.asarray(sigma, dtype=np.float64))
    # Student-t variance is scale^2 * df / (df - 2), so scale = sigma * sqrt((df - 2) / df)
    scale = s * math.sqrt(max(1.0, df - 2.0) / df) if df > 2.0 else s
    prob = 1.0 - student_t.cdf((float(line) - m) / scale, df=df)
    return np.clip(prob, 0.005, 0.995)


def normal_gamma_over_prob(
    mu: float | np.ndarray,
    sigma: float | np.ndarray,
    line: float,
    *,
    w_norm: float = 0.50,
    p_zero: float | np.ndarray = 0.0,
) -> np.ndarray:
    """Return P(X > line) for a 50/50 Normal + Gamma mixture (calibrated median + right-skewed yards tail)."""
    m = np.asarray(mu, dtype=np.float64)
    s = np.maximum(0.5, np.asarray(sigma, dtype=np.float64))
    p_norm = np.clip(1.0 - norm.cdf((float(line) - m) / s), 0.005, 0.995)
    p_gam = gamma_over_prob(m, s, line, p_zero=p_zero)
    return np.clip(w_norm * p_norm + (1.0 - w_norm) * p_gam, 0.005, 0.995)


def normal_gamma_crps(
    y: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    w_norm: float = 0.50,
    p_zero: np.ndarray | float = 0.0,
    n_grid: int = 41,
) -> np.ndarray:
    """Deterministic quantile-grid CRPS for the Normal + Gamma mixture distribution."""
    yv = np.maximum(0.0, np.asarray(y, dtype=np.float64))
    m = np.maximum(0.5, np.asarray(mu, dtype=np.float64))
    s = np.maximum(1.0, np.asarray(sigma, dtype=np.float64))
    # Evaluate exact mixture CDF on a dense line grid covering [0, max(y, mu + 5*sigma)]
    hi = np.maximum(yv, m + 5.0 * s)
    u = (np.arange(n_grid) + 0.5) / n_grid  # (G,)
    x_grid = hi[:, None] * u[None, :]  # (N, G)
    dx = hi / n_grid

    cdf_n = norm.cdf((x_grid - m[:, None]) / s[:, None])
    pz = np.clip(np.broadcast_to(np.asarray(p_zero, dtype=np.float64), m.shape), 0.0, 0.95)
    m_pos = m / np.maximum(0.05, 1.0 - pz)
    k = np.clip((m_pos / s) ** 2, 0.35, 100.0)
    theta = m_pos / k
    cdf_g = pz[:, None] + (1.0 - pz[:, None]) * gamma_dist.cdf(x_grid, a=k[:, None], scale=theta[:, None])
    cdf_mix = w_norm * cdf_n + (1.0 - w_norm) * cdf_g
    ind = (x_grid >= yv[:, None]).astype(np.float64)
    return np.sum(((cdf_mix - ind) ** 2) * dx[:, None], axis=1)


def gh_integrated_win_prob(
    margin_mu: np.ndarray,
    sigma_aleatoric: np.ndarray,
    sigma_epistemic: np.ndarray,
    *,
    df: float = 12.0,
    line: float = 0.0,
) -> np.ndarray:
    """Compute P(margin > line) via 7-point Gauss-Hermite quadrature over epistemic shock delta ~ N(0, sigma_ep^2).

    Note: for pure Gaussian aleatoric + Gaussian epistemic this reduces to Normal(mu, sqrt(s_a^2 + s_e^2)),
    while for Student-t aleatoric (heavy NFL blowout/injury tails) GH integration preserves exact kurtosis!
    """
    m = np.asarray(margin_mu, dtype=np.float64)[:, None]
    sa = np.maximum(1.0, np.asarray(sigma_aleatoric, dtype=np.float64))[:, None]
    se = np.maximum(0.0, np.asarray(sigma_epistemic, dtype=np.float64))[:, None]
    scale_a = sa * math.sqrt(max(1.0, df - 2.0) / df) if df > 2.0 else sa
    shifted = m + se * GH7_NODES[None, :]
    probs = 1.0 - student_t.cdf((float(line) - shifted) / scale_a, df=df)
    out = probs @ GH7_WEIGHTS
    return np.clip(out, 0.005, 0.995)


@dataclass
class TemperatureCalibrator:
    """Strictly OOS logit temperature & intercept calibrator: p_cal = sigmoid(a + b * logit(p))."""

    intercept: float = 0.0
    slope: float = 1.0

    @classmethod
    def fit(cls, y: np.ndarray, p: np.ndarray, *, l2_slope: float = 0.5) -> "TemperatureCalibrator":
        from scipy.optimize import minimize

        yv = np.asarray(y, dtype=np.float64)
        pv = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        lp = logit(pv)

        def nll(ab: np.ndarray) -> float:
            z = np.clip(ab[0] + ab[1] * lp, -20.0, 20.0)
            q = expit(z)
            ll = -np.sum(yv * np.log(np.clip(q, 1e-12, 1.0)) + (1.0 - yv) * np.log(np.clip(1.0 - q, 1e-12, 1.0)))
            pen = 0.5 * l2_slope * ((ab[1] - 1.0) ** 2 + ab[0] ** 2)
            return float(ll + pen)

        res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
        return cls(intercept=float(res.x[0]), slope=float(np.clip(res.x[1], 0.35, 2.0)))

    def predict(self, p: np.ndarray) -> np.ndarray:
        pv = np.clip(np.asarray(p, dtype=np.float64), 1e-5, 1.0 - 1e-5)
        return np.clip(expit(self.intercept + self.slope * logit(pv)), 0.005, 0.995)


@dataclass
class HeteroscedasticSigmaModel:
    """Predicts positive residual std dev ``sigma(mu, n_prev, context)`` via log-scale Ridge on OOF |y - mu|."""

    coef: np.ndarray
    intercept: float
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    scale_floor: float
    scale_mult: float = 1.0

    @classmethod
    def fit(
        cls,
        y: np.ndarray,
        mu_pred: np.ndarray,
        n_prev: np.ndarray,
        extra_feats: np.ndarray | None = None,
        *,
        alpha: float = 100.0,
        scale_floor: float = 1.0,
    ) -> "HeteroscedasticSigmaModel":
        resid_abs = np.abs(np.asarray(y, dtype=np.float64) - np.asarray(mu_pred, dtype=np.float64))
        # E[|N(0, sigma)|] = sigma * sqrt(2/pi) => sigma_hat ~ sqrt(pi/2) * |resid|
        raw_s = np.maximum(scale_floor * 0.25, resid_abs * math.sqrt(math.pi / 2.0))
        target = np.log(raw_s)

        X = cls._design(mu_pred, n_prev, extra_feats)
        fmu = np.nanmean(X, axis=0)
        fsd = np.maximum(1e-6, np.nanstd(X, axis=0))
        Xs = np.nan_to_num((X - fmu) / fsd, nan=0.0)
        ym = float(np.mean(target))
        w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (target - ym))
        pred_s = np.maximum(scale_floor, np.exp(np.clip(ym + Xs @ w, -3.0, 6.0)))
        # Match global RMS residual variance exactly (prevents Jensen log-mean bias)
        rms_ratio = float(np.sqrt(np.mean((y - mu_pred) ** 2) / np.maximum(1e-6, np.mean(pred_s ** 2))))
        return cls(
            coef=w,
            intercept=ym,
            feat_mu=fmu,
            feat_sd=fsd,
            scale_floor=scale_floor,
            scale_mult=float(np.clip(rms_ratio, 0.70, 1.60)),
        )

    @staticmethod
    def _design(mu_pred: np.ndarray, n_prev: np.ndarray, extra_feats: np.ndarray | None) -> np.ndarray:
        m = np.maximum(0.0, np.asarray(mu_pred, dtype=np.float64))
        n = np.maximum(0.0, np.asarray(n_prev, dtype=np.float64))
        cols = [np.log1p(m), np.sqrt(m), 1.0 / np.sqrt(n + 2.0)]
        if extra_feats is not None and extra_feats.size > 0:
            ex = np.asarray(extra_feats, dtype=np.float64)
            if ex.ndim == 1:
                ex = ex[:, None]
            return np.column_stack([*cols, ex])
        return np.column_stack(cols)

    def predict(
        self,
        mu_pred: np.ndarray,
        n_prev: np.ndarray,
        extra_feats: np.ndarray | None = None,
    ) -> np.ndarray:
        X = self._design(mu_pred, n_prev, extra_feats)
        Xs = np.nan_to_num((X - self.feat_mu) / self.feat_sd, nan=0.0)
        s = self.scale_mult * np.exp(np.clip(self.intercept + Xs @ self.coef, -3.0, 6.0))
        return np.maximum(self.scale_floor, s)


def alt_line_ladder(
    prop: str,
    mu: float,
    sigma: float,
    *,
    nb_r: float = 10.0,
    p_zero: float = 0.0,
    lines: Sequence[float] | None = None,
) -> dict[str, float]:
    """Emit calibrated P(stat > line) across standard Sportsbet / AU bookie alt-line ladders."""
    default_ladders: dict[str, tuple[float, ...]] = {
        "passing_yards": (174.5, 199.5, 224.5, 249.5, 274.5, 299.5),
        "rushing_yards": (24.5, 39.5, 49.5, 59.5, 74.5, 99.5),
        "receiving_yards": (24.5, 39.5, 49.5, 59.5, 74.5, 99.5),
        "receptions": (1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5),
        "passing_tds": (0.5, 1.5, 2.5),
    }
    grid = lines if lines is not None else default_ladders.get(prop, ())
    out: dict[str, float] = {}
    for ln in grid:
        if prop in ("receptions", "passing_tds"):
            p = float(negbin_over_prob(mu, nb_r, ln))
        elif prop == "rushing_yards":
            p = float(weibull_over_prob(mu, sigma, ln, p_zero=p_zero))
        elif prop == "receiving_yards":
            p = float(gamma_over_prob(mu, sigma, ln, p_zero=p_zero))
        elif prop == "passing_yards":
            p = float(normal_over_prob(mu, sigma, ln))
        else:
            p = float(student_t_over_prob(mu, sigma, ln, df=10.0))
        out[f"{ln:.1f}+"] = round(p, 4)
    return out
