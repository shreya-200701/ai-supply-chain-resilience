"""Gaussian copula correlated disruption sampler & two-regime mixture lead times."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def sample_correlated_disruptions(
    p_primary: float,
    p_backup: float,
    rho_latent: float,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample binary (D_P, D_B) via a Gaussian copula with strictly invariant marginals.

    Note: A Gaussian copula has ZERO asymptotic tail dependence, so it can understate
    extreme joint failures; always report both rho_latent and realized P(D_B=1 | D_P=1).
    """
    pp = float(np.clip(p_primary, 0.0, 1.0))
    pb = float(np.clip(p_backup, 0.0, 1.0))
    rho = float(np.clip(rho_latent, -0.999, 0.999))

    cov = np.array([[1.0, rho], [rho, 1.0]], dtype=float)
    z = rng.multivariate_normal([0.0, 0.0], cov, size=n_samples)
    u_p = norm.cdf(z[:, 0])
    u_b = norm.cdf(z[:, 1])
    return (u_p < pp).astype(int), (u_b < pb).astype(int)


def sample_gamma_lead_time_weeks(
    mean_weeks: float,
    cv: float,
    size: int,
    rng: np.random.Generator,
    min_weeks: int = 1,
) -> np.ndarray:
    """Sample integer weekly lead times >= min_weeks with matched mean & CV."""
    if mean_weeks <= 0:
        return np.full(size, min_weeks, dtype=int)
    var = (mean_weeks * cv) ** 2
    if var < 1e-9:
        return np.maximum(min_weeks, np.rint(np.full(size, mean_weeks)).astype(int))
    shape = (mean_weeks ** 2) / var
    scale = var / mean_weeks
    raw = rng.gamma(shape=shape, scale=scale, size=size)
    return np.maximum(min_weeks, np.rint(raw).astype(int))


def sample_mixture_lead_times(
    d_flag: np.ndarray,
    normal_mean: float,
    normal_cv: float,
    reroute_adder: float,
    rng: np.random.Generator,
    disrupted_cv: float = 0.22,
) -> np.ndarray:
    """Two-regime mixture: L | D ~ F_normal if D==0 else F_disrupted(mean + reroute_adder)."""
    n = len(d_flag)
    l_norm = sample_gamma_lead_time_weeks(normal_mean, normal_cv, n, rng, min_weeks=1)
    l_disr = sample_gamma_lead_time_weeks(
        normal_mean + max(0.0, reroute_adder), disrupted_cv, n, rng, min_weeks=1
    )
    return np.where(d_flag == 1, l_disr, l_norm).astype(int)


def realized_joint_stats(d_p: np.ndarray, d_b: np.ndarray) -> dict[str, float]:
    mp = float(np.mean(d_p))
    mb = float(np.mean(d_b))
    cond = float(np.mean(d_b[d_p == 1])) if np.any(d_p == 1) else 0.0
    corr = (
        float(np.corrcoef(d_p, d_b)[0, 1])
        if (np.std(d_p) > 0 and np.std(d_b) > 0)
        else 0.0
    )
    return {
        "p_primary_realized": mp,
        "p_backup_realized": mb,
        "p_backup_given_primary": cond,
        "binary_pearson_corr": corr,
    }
