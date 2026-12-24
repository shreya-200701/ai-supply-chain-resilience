"""Fast sparse Rockafellar-Uryasev CVaR95 LP & exact Oracle LP (SciPy HiGHS).

Formulation (strictly non-anticipative order plan across lookahead H = 12 weeks):
  Decision vars:
    - Order plan: qP[h] >= 0, 0 <= qB[h] <= CapB, 0 <= qE[h] <= CapE  for h = 0..H-1
    - Scenario recourse: I[s,h] >= 0 (on-hand), B[s,h] >= 0 (backlog)  for s = 0..S-1, h = 0..H-1
    - CVaR auxiliaries: zeta (free scalar), u[s] >= 0                  for s = 0..S-1
  Objective:
    min  (1 - lambda) * (1/S) * sum_s Cost_s  +  lambda * (zeta + 1/(S*(1-alpha)) * sum_s u[s])
  where u[s] >= Cost_s - zeta.

  Only week h=0 (qP[0], qB[0], qE[0]) is executed in the rolling-horizon simulator!
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from src.sim.copula import sample_correlated_disruptions, sample_mixture_lead_times
from src.sim.plant_sim import DAYS_PER_WEEK, QUANTILE_PROBS, SkuConfig, WorldTrace


def sample_demand_scenarios(
    obs_quantiles_w: np.ndarray,
    horizon_weeks: int,
    n_scenarios: int,
    rng: np.random.Generator,
    use_point_only: bool = False,
    obs_point_w: np.ndarray | None = None,
) -> np.ndarray:
    """Sample weekly fleet demand scenarios (S, H) from causal CQR quantile ladders.

    Zero Newsvendor double-counting: P3 draws from the FULL calibrated predictive
    distribution so CVaR95 applies risk aversion ONCE in the objective.
    """
    n_m = obs_quantiles_w.shape[0]
    dem = np.zeros((n_scenarios, horizon_weeks), dtype=float)
    exp_life_days = 206.0  # Mean FD001 lifetime for post-renewal cycles

    # Stratified uniforms across scenarios to reduce Monte Carlo variance
    base_u = (np.arange(n_scenarios) + rng.random(n_scenarios)) / n_scenarios

    for i in range(n_m):
        if use_point_only and obs_point_w is not None:
            ruls = np.full(n_scenarios, max(0.0, float(obs_point_w[i])))
        else:
            u = rng.permutation(base_u)
            ruls = np.interp(u, QUANTILE_PROBS, obs_quantiles_w[i])
            ruls = np.maximum(0.0, ruls)

        # First failure week (0-indexed within lookahead H)
        wk1 = np.floor(ruls / DAYS_PER_WEEK).astype(int)
        valid1 = wk1 < horizon_weeks
        np.add.at(dem, (np.where(valid1)[0], wk1[valid1]), 1.0)

        # Possible renewal failure inside horizon (approx geometric/mean life)
        wk2 = wk1 + int(round(exp_life_days / DAYS_PER_WEEK))
        valid2 = wk2 < horizon_weeks
        np.add.at(dem, (np.where(valid2)[0], wk2[valid2]), 1.0)

    return dem


def solve_cvar_lp(
    init_inv: float,
    init_backlog: float,
    in_transit: dict[int, float],
    demand_scen: np.ndarray,       # (S, H)
    l_p_scen: np.ndarray,          # (S,)
    l_b_scen: np.ndarray,          # (S,)
    sku: SkuConfig,
    cvar_alpha: float = 0.95,
    risk_lambda: float = 0.5,
    fixed_primary_share: float | None = None,
    allow_backup: bool = True,
) -> tuple[float, float, float]:
    """Solve sparse Rockafellar-Uryasev CVaR LP via HiGHS. Returns (qP0, qB0, qE0)."""
    S, H = demand_scen.shape
    l_e = int(sku.l_e_weeks)

    # Variable layout:
    #   [0 : H]           -> qP[h]
    #   [H : 2H]          -> qB[h]
    #   [2H : 3H]         -> qE[h]
    #   [3H : 3H+SH]      -> I[s, h]
    #   [3H+SH : 3H+2SH]  -> B[s, h]
    #   [3H+2SH]          -> zeta
    #   [3H+2SH+1 : +S]   -> u[s]
    idx_qp = 0
    idx_qb = H
    idx_qe = 2 * H
    idx_I = 3 * H
    idx_B = 3 * H + S * H
    idx_zeta = 3 * H + 2 * S * H
    idx_u = idx_zeta + 1
    n_vars = idx_u + S

    # Purchase costs counted only for orders arriving inside horizon [0, H-1] (avoids horizon truncation bias)
    mean_lp = float(np.mean(l_p_scen))
    mean_lb = float(np.mean(l_b_scen))
    c_qp_arr = np.array([sku.unit_cost_p if (h + mean_lp < H + 0.5) else 0.0 for h in range(H)])
    c_qb_arr = np.array([sku.unit_cost_b if (h + mean_lb < H + 0.5) else 0.0 for h in range(H)])
    c_qe_arr = np.array([sku.unit_cost_e if (h + l_e < H) else 0.0 for h in range(H)])

    # Direct objective terms (non-scenario purchase cost is identical across scenarios -> enters both E and CVaR!)
    c = np.zeros(n_vars, dtype=float)
    c[idx_qp : idx_qp + H] = c_qp_arr
    c[idx_qb : idx_qb + H] = c_qb_arr
    c[idx_qe : idx_qe + H] = c_qe_arr

    # Scenario holding + downtime cost enters E[Cost_s] with weight (1 - lam)/S
    w_exp = (1.0 - risk_lambda) / S
    c[idx_I : idx_I + S * H] = w_exp * sku.holding_cost
    c[idx_B : idx_B + S * H] = w_exp * sku.downtime_cost

    # CVaR term: lambda * (zeta + 1/(S*(1-alpha)) * sum_s u[s])
    c[idx_zeta] = risk_lambda
    c[idx_u : idx_u + S] = risk_lambda / (S * max(1e-6, 1.0 - cvar_alpha))

    # Build sparse equality constraints (inventory/backlog balance: S * H rows)
    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    b_eq = np.zeros(S * H, dtype=float)

    for s in range(S):
        lp_s = int(l_p_scen[s])
        lb_s = int(l_b_scen[s])
        for h in range(H):
            r = s * H + h
            cur_i = idx_I + r
            cur_b = idx_B + r
            eq_rows.extend([r, r])
            eq_cols.extend([cur_i, cur_b])
            eq_vals.extend([1.0, -1.0])

            rhs = float(in_transit.get(h, 0.0)) - float(demand_scen[s, h])
            if h == 0:
                rhs += float(init_inv) - float(init_backlog)
            else:
                eq_rows.extend([r, r])
                eq_cols.extend([idx_I + r - 1, idx_B + r - 1])
                eq_vals.extend([-1.0, 1.0])

            # Arrivals from orders placed at k = h - L >= 0
            kp = h - lp_s
            if kp >= 0:
                eq_rows.append(r)
                eq_cols.append(idx_qp + kp)
                eq_vals.append(-1.0)
            kb = h - lb_s
            if kb >= 0:
                eq_rows.append(r)
                eq_cols.append(idx_qb + kb)
                eq_vals.append(-1.0)
            ke = h - l_e
            if ke >= 0:
                eq_rows.append(r)
                eq_cols.append(idx_qe + ke)
                eq_vals.append(-1.0)

            b_eq[r] = rhs

    # Optional fixed-split constraint for P3-fixed ablation: (1-s)*qP[h] - s*qB[h] == 0
    if fixed_primary_share is not None and allow_backup:
        sp = float(fixed_primary_share)
        sb = 1.0 - sp
        b_eq_extra = np.zeros(H, dtype=float)
        base_r = S * H
        for h in range(H):
            eq_rows.extend([base_r + h, base_r + h])
            eq_cols.extend([idx_qp + h, idx_qb + h])
            eq_vals.extend([sb, -sp])
        b_eq = np.concatenate([b_eq, b_eq_extra])
        n_eq = S * H + H
    else:
        n_eq = S * H

    A_eq = csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(n_eq, n_vars))

    # Build sparse inequality constraints for CVaR: Cost_s - zeta - u[s] <= 0  (S rows)
    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    for s in range(S):
        for h in range(H):
            r = s * H + h
            ub_rows.extend([s, s])
            ub_cols.extend([idx_I + r, idx_B + r])
            ub_vals.extend([sku.holding_cost, sku.downtime_cost])
        ub_rows.extend([s, s])
        ub_cols.extend([idx_zeta, idx_u + s])
        ub_vals.extend([-1.0, -1.0])
    A_ub = csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(S, n_vars))
    b_ub = np.zeros(S, dtype=float)

    # Bounds
    cap_b = float(sku.cap_b) if allow_backup else 0.0
    bounds = (
        [(0.0, None)] * H
        + [(0.0, cap_b)] * H
        + [(0.0, float(sku.cap_e))] * H
        + [(0.0, None)] * (2 * S * H)
        + [(None, None)]
        + [(0.0, None)] * S
    )

    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        method="highs-ds", options={"presolve": False},
    )
    if not res.success or res.x is None:
        return 0.0, 0.0, 0.0
    return float(max(0.0, res.x[idx_qp])), float(np.clip(res.x[idx_qb], 0.0, cap_b)), float(np.clip(res.x[idx_qe], 0.0, sku.cap_e))


def solve_oracle_full_horizon(
    world: WorldTrace,
    sku: SkuConfig,
    init_inventory: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact deterministic LP over full horizon [0, T) knowing ALL future demand & lead times.

    Guarantees Cost(Oracle) <= Cost(P) on every CRN replication (Invariant #4).
    """
    T = world.total_weeks
    wu = world.warmup_weeks
    l_e = int(sku.l_e_weeks)

    idx_qp = 0
    idx_qb = T
    idx_qe = 2 * T
    idx_I = 3 * T
    idx_B = 4 * T
    n_vars = 5 * T

    c = np.zeros(n_vars, dtype=float)
    # Match simulator scoring strictly: post-warmup weeks [wu, T) ONLY
    for w in range(wu, T):
        c[idx_qp + w] = sku.unit_cost_p
        c[idx_qb + w] = sku.unit_cost_b
        c[idx_qe + w] = sku.unit_cost_e
        c[idx_I + w] = sku.holding_cost
        c[idx_B + w] = sku.downtime_cost

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_eq = np.zeros(T, dtype=float)

    # Map realized order arrivals: order placed at w arrives at w + L(w)
    arr_p: dict[int, list[int]] = {}
    arr_b: dict[int, list[int]] = {}
    arr_e: dict[int, list[int]] = {}
    for w in range(T):
        ap = w + int(world.l_primary[w])
        if ap < T:
            arr_p.setdefault(ap, []).append(w)
        ab = w + int(world.l_backup[w])
        if ab < T:
            arr_b.setdefault(ab, []).append(w)
        ae = w + l_e
        if ae < T:
            arr_e.setdefault(ae, []).append(w)

    for w in range(T):
        rows.extend([w, w])
        cols.extend([idx_I + w, idx_B + w])
        vals.extend([1.0, -1.0])
        rhs = -float(world.realized_demand[w])
        if w == 0:
            rhs += float(init_inventory)
        else:
            rows.extend([w, w])
            cols.extend([idx_I + w - 1, idx_B + w - 1])
            vals.extend([-1.0, 1.0])
        for kp in arr_p.get(w, ()):
            rows.append(w); cols.append(idx_qp + kp); vals.append(-1.0)
        for kb in arr_b.get(w, ()):
            rows.append(w); cols.append(idx_qb + kb); vals.append(-1.0)
        for ke in arr_e.get(w, ()):
            rows.append(w); cols.append(idx_qe + ke); vals.append(-1.0)
        b_eq[w] = rhs

    A_eq = csc_matrix((vals, (rows, cols)), shape=(T, n_vars))
    bounds = (
        [(0.0, None)] * T
        + [(0.0, float(sku.cap_b))] * T
        + [(0.0, float(sku.cap_e))] * T
        + [(0.0, None)] * (2 * T)
    )
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        raise RuntimeError(f"Oracle LP failed: {res.message}")
    return (
        np.maximum(0.0, res.x[idx_qp : idx_qp + T]),
        np.clip(res.x[idx_qb : idx_qb + T], 0.0, sku.cap_b),
        np.clip(res.x[idx_qe : idx_qe + T], 0.0, sku.cap_e),
    )


def make_p3_scenarios(
    w: int,
    world: WorldTrace,
    sku: SkuConfig,
    horizon_weeks: int,
    n_scenarios: int,
    rng: np.random.Generator,
    use_risk_signal: bool = True,
    p_override: float | None = None,
    use_point_rul: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dem_scen = sample_demand_scenarios(
        world.obs_quantiles[w],
        horizon_weeks=horizon_weeks,
        n_scenarios=n_scenarios,
        rng=rng,
        use_point_only=use_point_rul,
        obs_point_w=world.obs_point_rul[w],
    )
    if p_override is not None:
        p_p = p_override
        p_b = p_override * 0.25
    elif use_risk_signal:
        p_p = float(world.p_risk_primary[w])
        p_b = float(world.p_risk_backup[w])
    else:
        # Unconditional static base rate (isolates Value of Risk Signal!)
        p_p = 0.12
        p_b = 0.03

    dp, db = sample_correlated_disruptions(p_p, p_b, world.rho_latent, n_scenarios, rng)
    lp_s = sample_mixture_lead_times(dp, sku.l_p_mean, sku.l_p_cv, sku.reroute_adder_weeks, rng)
    lb_s = sample_mixture_lead_times(db, sku.l_b_mean, sku.l_b_cv, sku.reroute_adder_weeks * 0.5, rng)
    return dem_scen, lp_s, lb_s
